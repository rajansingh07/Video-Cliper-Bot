"""Common provider interface supporting local SLM and hosted OpenAI-compatible backends."""
from abc import ABC, abstractmethod
import json
import os
from typing import Any, Dict, List, Optional
import httpx

from backend.config_loader import app_config
from backend.logger import logger
from llm.slm import SLMScorer
from llm.slm_prompts import SLM_JSON_SCHEMA, SLM_SYSTEM_PROMPT, build_user_prompt


class BaseLLMProvider(ABC):
    """Abstract base class for candidate scoring backends."""

    @abstractmethod
    def score_one(self, text: str) -> Dict[str, Any]:
        """Scores a single candidate transcript pointwise. Returns dict with 'ok': bool."""
        pass

    @abstractmethod
    def score_many(self, candidates: List[Any]) -> List[Dict[str, Any]]:
        """Scores a list of candidates, returning a list of result dicts."""
        pass


class LocalSLMProvider(BaseLLMProvider):
    """Local quantized SLM backend using llama-cpp-python."""

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        model_path = cfg.get("slm_path", "models/qwen2.5-0.5b-instruct-q4_k_m.gguf")
        min_free_mb = int(cfg.get("slm_min_free_mb", 700))
        max_words = int(cfg.get("slm_max_words", 140))
        self.scorer = SLMScorer(
            model_path=model_path,
            min_free_mb=min_free_mb,
            max_words=max_words,
        )

    def score_one(self, text: str) -> Dict[str, Any]:
        return self.scorer.score_one(text)

    def score_many(self, candidates: List[Any]) -> List[Dict[str, Any]]:
        return self.scorer.score_many(candidates)


class HostedAPIProvider(BaseLLMProvider):
    """
    Hosted OpenAI-compatible endpoint backend (e.g. vLLM, Ollama, OpenRouter, Together).
    Shares the exact same prompts and schema. Retries once on failure.
    """

    def __init__(self, cfg: Optional[Dict[str, Any]] = None):
        cfg = cfg or {}
        hosted_cfg = cfg.get("hosted_api", {})
        self.base_url = (hosted_cfg.get("base_url") or "http://localhost:11434/v1").rstrip("/")
        self.model = hosted_cfg.get("model") or "qwen2.5-0.5b-instruct"
        api_key_env = hosted_cfg.get("api_key_env", "LLM_API_KEY")
        self.api_key = os.environ.get(api_key_env, "")
        self.max_words = int(cfg.get("slm_max_words", 140))
        self.timeout = float(cfg.get("slm_api_timeout", 15.0))

    def trim_transcript(self, text: str) -> str:
        words = text.split()
        if len(words) <= self.max_words:
            return text.strip()
        half = self.max_words // 2
        return f"{' '.join(words[:half])} ... {' '.join(words[-half:])}"

    def score_one(self, text: str) -> Dict[str, Any]:
        """Calls hosted endpoint with 1 retry on network or parse failure."""
        trimmed = self.trim_transcript(text)
        user_msg = build_user_prompt(trimmed)

        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": SLM_SYSTEM_PROMPT},
                {"role": "user", "content": user_msg},
            ],
            "temperature": 0.0,
            "max_tokens": 48,
            "response_format": {"type": "json_object"},
        }
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        url = f"{self.base_url}/chat/completions"

        for attempt in range(2):
            try:
                with httpx.Client(timeout=self.timeout) as client:
                    resp = client.post(url, json=payload, headers=headers)
                    if resp.status_code != 200:
                        logger.warning(f"Hosted API error (attempt {attempt+1}): {resp.status_code} {resp.text}")
                        continue

                    data = resp.json()
                    content = data["choices"][0]["message"]["content"]
                    parsed = json.loads(content)

                    hook = int(parsed["hook"])
                    standalone = int(parsed["standalone"])
                    payoff = int(parsed["payoff"])
                    reject = bool(parsed["reject"])

                    raw_score = (0.4 * hook + 0.3 * standalone + 0.3 * payoff - 1.0) / 4.0
                    raw_score = max(0.0, min(1.0, float(raw_score)))
                    if reject:
                        raw_score = 0.0

                    return {
                        "ok": True,
                        "hook": hook,
                        "standalone": standalone,
                        "payoff": payoff,
                        "reject": reject,
                        "raw_score": round(raw_score, 4),
                    }
            except Exception as e:
                logger.warning(f"Hosted API exception on attempt {attempt+1}: {e}")

        return {"ok": False, "error": "hosted_api_failed"}

    def score_many(self, candidates: List[Any]) -> List[Dict[str, Any]]:
        results = []
        for cand in candidates:
            text = getattr(cand, "text", None) or (cand if isinstance(cand, str) else str(cand))
            results.append(self.score_one(text))
        return results


def get_slm_provider(cfg: Optional[Dict[str, Any]] = None) -> BaseLLMProvider:
    """Factory selecting provider based on config ('local_slm' or 'hosted_api')."""
    if cfg is None:
        cfg = app_config

    provider_name = cfg.get("provider", "local_slm").lower()
    if provider_name == "hosted_api":
        logger.info("Using Hosted API provider for candidate scoring.")
        return HostedAPIProvider(cfg)

    logger.info("Using Local SLM provider (llama-cpp-python) for candidate scoring.")
    return LocalSLMProvider(cfg)
