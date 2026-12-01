"""Factory for instantiating the appropriate AI highlight detector."""
from typing import Optional
from ai.base import BaseHighlightDetector
from ai.gemini_provider import GeminiHighlightDetector
from ai.heuristic_provider import HeuristicHighlightDetector
from ai.ollama_provider import OllamaHighlightDetector
from ai.openai_provider import OpenAIHighlightDetector
from backend.config import settings
from backend.logger import logger

def get_highlight_detector(provider_name: Optional[str] = None) -> BaseHighlightDetector:
    """
    Returns configured highlight detection engine.
    Defaults to HeuristicHighlightDetector on resource-constrained environments (e.g. Railway free tier).
    """
    provider = (provider_name or settings.HIGHLIGHT_PROVIDER).lower()

    if provider == "gemini":
        if settings.GEMINI_API_KEY:
            logger.info("Using Gemini AI highlight detector.")
            return GeminiHighlightDetector()
        logger.info("Gemini API key not configured; using heuristic detector fallback.")
        return HeuristicHighlightDetector()

    elif provider == "openai":
        if settings.OPENAI_API_KEY:
            logger.info("Using OpenAI highlight detector.")
            return OpenAIHighlightDetector()
        logger.info("OpenAI API key not configured; using heuristic detector fallback.")
        return HeuristicHighlightDetector()

    elif provider == "ollama":
        logger.info("Using Ollama local LLM highlight detector.")
        return OllamaHighlightDetector()

    logger.info("Using Heuristic highlight detector (zero API cost, instant speed).")
    return HeuristicHighlightDetector()

