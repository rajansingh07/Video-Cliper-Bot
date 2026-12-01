"""
Configurable LLM client supporting OpenAI-compatible, Anthropic, and local endpoints.
Strictly returns JSON output with temperature 0.0 - 0.2 and 1 retry on parse failure.
"""
import json
import os
from typing import Any, Dict, List, Optional
import httpx

from backend.config_loader import app_config
from backend.logger import logger

class LLMClient:
    """Dispatches rerank requests to configured LLM provider."""

    def __init__(self):
        llm_cfg = app_config.get("llm_rerank", {})
        self.enabled = bool(llm_cfg.get("enabled", True))
        self.provider = llm_cfg.get("provider", "openai_compatible")
        self.model = llm_cfg.get("model", "gpt-4o-mini")
        self.temperature = float(llm_cfg.get("temperature", 0.1))
        self.base_url = llm_cfg.get("base_url", "https://api.openai.com/v1").rstrip("/")
        api_env = llm_cfg.get("api_key_env", "OPENAI_API_KEY")
        self.api_key = os.getenv(api_env, "")

    async def evaluate_candidates(
        self, prompt_text: str, keyframes_b64: Optional[List[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """Sends request to LLM, enforcing JSON format. Retries once on failure."""
        if not self.enabled or not self.api_key:
            return None

        # Attempt up to 2 times (initial + 1 retry)
        for attempt in range(2):
            try:
                if self.provider == "anthropic":
                    result = await self._call_anthropic(prompt_text)
                else:
                    result = await self._call_openai_compatible(prompt_text, keyframes_b64)

                if result and "evaluations" in result:
                    return result

            except Exception as e:
                logger.warning(f"LLM call attempt {attempt + 1} failed: {e}")

        return None

    async def _call_openai_compatible(
        self, prompt: str, keyframes: Optional[List[str]] = None
    ) -> Optional[Dict[str, Any]]:
        """Calls OpenAI or compatible endpoint with response_format=json_object."""
        url = f"{self.base_url}/chat/completions"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        user_content: List[Dict[str, Any]] = [{"type": "text", "text": prompt}]

        # Attach keyframes if provided for visual / gaming candidates
        if keyframes:
            for b64_img in keyframes[:3]:
                user_content.append({
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64_img}"},
                })

        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are an expert video editor and virality analyst. "
                        "Evaluate the provided video candidates referenced by ID ONLY. "
                        "NEVER output timestamps. Return ONLY a valid JSON object matching the requested schema."
                    ),
                },
                {"role": "user", "content": user_content if keyframes else prompt},
            ],
            "response_format": {"type": "json_object"},
            "temperature": self.temperature,
            "max_tokens": 1500,
        }

        async with httpx.AsyncClient(timeout=35.0) as client:
            res = await client.post(url, headers=headers, json=payload)
            res.raise_for_status()
            data = res.json()
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)

    async def _call_anthropic(self, prompt: str) -> Optional[Dict[str, Any]]:
        """Calls Anthropic Claude Messages API."""
        url = "https://api.anthropic.com/v1/messages"
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "Content-Type": "application/json",
        }
        payload = {
            "model": self.model,
            "max_tokens": 1500,
            "temperature": self.temperature,
            "system": "You are a short-form video editor. Return JSON only.",
            "messages": [{"role": "user", "content": prompt}],
        }
        async with httpx.AsyncClient(timeout=35.0) as client:
            res = await client.post(url, headers=headers, json=payload)
            res.raise_for_status()
            data = res.json()
            content = data["content"][0]["text"]
            return json.loads(content)
