"""Local Small Language Model (SLM) scorer powered by llama-cpp-python and GGUF."""
import gc
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import psutil

from backend.logger import logger
from llm.slm_prompts import SLM_JSON_SCHEMA, SLM_SYSTEM_PROMPT, build_user_prompt

DEFAULT_MODEL_REPO = "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
DEFAULT_MODEL_FILENAME = "qwen2.5-0.5b-instruct-q4_k_m.gguf"


class SLMScorer:
    """
    Local SLM scoring candidate video clips point-wise using quantized GGUF models.
    Operates strictly sequentially with load() and unload() lifecycles to stay
    within memory constraints (512MB-1GB target on Railway).
    """

    def __init__(
        self,
        model_path: Optional[str] = None,
        min_free_mb: int = 700,
        max_words: int = 140,
    ):
        self.model_path = Path(model_path or f"models/{DEFAULT_MODEL_FILENAME}").resolve()
        self.min_free_mb = min_free_mb
        self.max_words = max_words
        self.model = None

    def get_free_memory_mb(self) -> float:
        """Returns currently available system memory in megabytes."""
        try:
            return psutil.virtual_memory().available / (1024 * 1024)
        except Exception:
            return 1024.0

    def ensure_model_file(self) -> bool:
        """Downloads model file on first run via huggingface_hub and reuses if already cached."""
        if self.model_path.exists():
            return True

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        logger.info(f"SLM model not found locally. Downloading {DEFAULT_MODEL_FILENAME} to {self.model_path.parent}...")

        try:
            from huggingface_hub import hf_hub_download

            downloaded = hf_hub_download(
                repo_id=DEFAULT_MODEL_REPO,
                filename=DEFAULT_MODEL_FILENAME,
                local_dir=str(self.model_path.parent),
            )
            logger.info(f"Downloaded SLM model successfully to: {downloaded}")
            return self.model_path.exists()
        except Exception as e:
            logger.error(f"Failed to download SLM model: {e}")
            return False

    def load(self) -> bool:
        """Loads llama_cpp.Llama if memory permits and model is present."""
        if self.model is not None:
            return True

        free_mb = self.get_free_memory_mb()
        if free_mb < self.min_free_mb:
            logger.warning(
                f"Available memory ({free_mb:.1f} MB) is below threshold "
                f"slm_min_free_mb ({self.min_free_mb} MB). Skipping SLM model load."
            )
            return False

        if not self.ensure_model_file():
            logger.warning("SLM model file is unavailable. Skipping model load.")
            return False

        try:
            from llama_cpp import Llama

            logger.info(f"Loading local SLM ({self.model_path.name}) into memory...")
            self.model = Llama(
                model_path=str(self.model_path),
                use_mmap=True,
                n_ctx=1024,
                n_threads=2,
                n_batch=128,
                verbose=False,
            )
            return True
        except Exception as e:
            logger.error(f"Error loading llama_cpp model: {e}")
            self.model = None
            return False

    def unload(self) -> None:
        """Releases model from memory and explicitly runs garbage collection."""
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()
            logger.info("Unloaded local SLM from memory and ran garbage collection.")

    def trim_transcript(self, text: str) -> str:
        """
        Trims transcript to max_words keeping the first half and last half
        joined by ' ... ' so the opening hook and ending payoff are preserved.
        """
        if not text:
            return ""

        words = text.split()
        if len(words) <= self.max_words:
            return text.strip()

        half = self.max_words // 2
        first_half = " ".join(words[:half])
        last_half = " ".join(words[-half:])
        return f"{first_half} ... {last_half}"

    def score_one(self, text: str) -> Dict[str, Any]:
        """
        Scores a single candidate transcript pointwise.
        Temperature: 0.0, max_tokens: 48, response_format enforced with JSON schema.
        Never crashes; returns {'ok': False} on any error.
        """
        if self.model is None:
            if not self.load():
                return {"ok": False, "error": "model_not_loaded"}

        try:
            trimmed = self.trim_transcript(text)
            user_msg = build_user_prompt(trimmed)

            # Chat completion enforcing valid JSON schema
            response = self.model.create_chat_completion(
                messages=[
                    {"role": "system", "content": SLM_SYSTEM_PROMPT},
                    {"role": "user", "content": user_msg},
                ],
                temperature=0.0,
                max_tokens=48,
                response_format={
                    "type": "json_object",
                    "schema": SLM_JSON_SCHEMA,
                },
            )

            raw_text = response["choices"][0]["message"]["content"]
            parsed = json.loads(raw_text)

            hook = int(parsed["hook"])
            standalone = int(parsed["standalone"])
            payoff = int(parsed["payoff"])
            reject = bool(parsed["reject"])

            # Raw score = (0.4*hook + 0.3*standalone + 0.3*payoff - 1) / 4 (range 0 to 1)
            raw_score = (0.4 * hook + 0.3 * standalone + 0.3 * payoff - 1.0) / 4.0
            raw_score = max(0.0, min(1.0, float(raw_score)))

            # If rejected (intro, outro, sponsor, filler, cut-off), score is 0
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
            logger.warning(f"SLM scoring failed for candidate text: {e}")
            return {"ok": False, "error": str(e)}

    def score_many(self, candidates: List[Any]) -> List[Dict[str, Any]]:
        """
        Scores multiple candidate items.
        Must load, score each, and ALWAYS unload in a finally block.
        """
        results: List[Dict[str, Any]] = []
        try:
            self.load()
            for cand in candidates:
                text = getattr(cand, "text", None) or (cand if isinstance(cand, str) else str(cand))
                res = self.score_one(text)
                results.append(res)
        finally:
            self.unload()

        return results
