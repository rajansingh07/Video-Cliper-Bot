"""
LLM Reranker evaluating candidates by ID only, applying word trims to timestamps,
and fusing signal score with LLM judgment.
"""
import base64
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import cv2

from backend.config_loader import app_config
from backend.logger import logger
from candidates.models import CandidateClip
from llm.client import LLMClient
from pipeline.highlight_rules import HighlightRuleEngine

class LLMReranker:
    """
    Reranks candidate clips using LLM:
    - Never passes or receives timestamps. Candidates are referenced strictly by ID.
    - Converts trim_start_words and trim_end_words to accurate start/end timestamps.
    - Blends scores: final = (1 - 0.5*conf) * signal_score + 0.5*conf * llm_score.
    - Falls back to signal score alone if LLM is unavailable or fails.
    """

    def __init__(self, client: Optional[LLMClient] = None):
        self.client = client or LLMClient()
        llm_cfg = app_config.get("llm_rerank", {})
        self.batch_size = int(llm_cfg.get("batch_size", 8))
        self.speech_ratio_threshold = float(llm_cfg.get("attach_keyframes_threshold_speech", 0.35))
        self.num_keyframes = int(llm_cfg.get("num_keyframes", 3))

    async def rerank_candidates(
        self,
        candidates: List[CandidateClip],
        video_path: Optional[Path] = None,
        speech_ratio: float = 0.8,
    ) -> List[CandidateClip]:
        """Runs batch evaluation over candidates, updates timestamps via word trims, and computes final scores."""
        if not candidates:
            return []

        # If LLM is disabled or no API key, execute fallback directly
        if not self.client.enabled or not self.client.api_key:
            logger.info("LLM reranker disabled or no API key configured. Using signal scores.")
            return self._fallback_scoring(candidates)

        # Batch into 8-10 candidates per call
        batches = [
            candidates[i : i + self.batch_size]
            for i in range(0, len(candidates), self.batch_size)
        ]

        # Extract keyframes if gaming / low-speech content
        keyframes_b64: Optional[List[str]] = None
        if speech_ratio < self.speech_ratio_threshold and video_path and video_path.exists():
            keyframes_b64 = self._extract_keyframes_b64(video_path, candidates[0])

        for batch in batches:
            prompt = self._build_prompt(batch)
            res = await self.client.evaluate_candidates(prompt, keyframes_b64)

            if res and "evaluations" in res:
                self._apply_evaluations(batch, res["evaluations"])
            else:
                logger.warning("LLM evaluation failed or timed out. Falling back to signal score alone.")
                self._fallback_scoring(batch)

        # Filter out rejected clips unless too few remain
        non_rejected = [c for c in candidates if not c.rejection]
        final_list = non_rejected if len(non_rejected) >= 3 else candidates

        # Sort by final score descending
        final_list.sort(key=lambda c: (c.final_score or c.signal_score), reverse=True)
        return final_list

    def _build_prompt(self, candidates: List[CandidateClip]) -> str:
        """Constructs prompt passing candidate texts referenced by ID ONLY (no timestamps!)."""
        items = []
        for c in candidates:
            items.append({
                "candidate_id": c.candidate_id,
                "text": c.text,
                "word_count": len(c.words),
                "approx_duration_seconds": round(c.duration, 1),
            })

        return (
            "Analyze these short-form video clip candidates for TikTok, Reels, and Shorts.\n"
            "Candidates are referenced by candidate_id only. DO NOT output any timestamps.\n\n"
            f"Candidates:\n{json.dumps(items, indent=2)}\n\n"
            "Return JSON matching this exact structure:\n"
            "{\n"
            '  "evaluations": [\n'
            "    {\n"
            '      "candidate_id": "candidate_1",\n'
            '      "hook_score": 0.0 to 1.0 (opening curiosity and immediate retention),\n'
            '      "standalone_score": 0.0 to 1.0 (makes complete sense without context),\n'
            '      "payoff_score": 0.0 to 1.0 (delivers on the promise/punchline),\n'
            '      "value_score": 0.0 to 1.0 (educational, entertaining or emotional value),\n'
            '      "ending_score": 0.0 to 1.0 (natural finish, not cut mid-sentence),\n'
            '      "reject": true or false (true if dull, rambling, or fragmented),\n'
            '      "confidence": 0.0 to 1.0,\n'
            '      "reason": "One-sentence explanation of why this works or fails",\n'
            '      "title": "Punchy 3-6 word short-form title",\n'
            '      "trim_start_words": integer (number of filler words to skip from start),\n'
            '      "trim_end_words": integer (number of trailing words to trim from end)\n'
            "    }\n"
            "  ]\n"
            "}"
        )

    def _apply_evaluations(self, batch: List[CandidateClip], evals: List[Dict[str, Any]]):
        """Maps LLM results, applies word trims to update timestamps, and computes blended score."""
        eval_map = {e.get("candidate_id"): e for e in evals}

        for c in batch:
            e = eval_map.get(c.candidate_id)
            if not e:
                self._fallback_single(c)
                continue

            hook = float(e.get("hook_score", 0.5))
            standalone = float(e.get("standalone_score", 0.5))
            payoff = float(e.get("payoff_score", 0.5))
            val = float(e.get("value_score", 0.5))
            ending = float(e.get("ending_score", 0.5))
            conf = float(e.get("confidence", 0.8))

            llm_score = (0.25 * hook) + (0.25 * standalone) + (0.20 * payoff) + (0.15 * val) + (0.15 * ending)
            # Final blended formula: final = (1 - 0.5*conf) * signal_score + 0.5*conf * llm_score
            final = ((1.0 - 0.5 * conf) * c.signal_score) + ((0.5 * conf) * llm_score)

            c.llm_score = round(llm_score, 3)
            c.llm_confidence = round(conf, 2)
            c.final_score = round(final, 3)
            c.rejection = bool(e.get("reject", False))
            c.reason = e.get("reason", "LLM evaluated clip")
            c.title = e.get("title") or HighlightRuleEngine.generate_deterministic_title(c.text)

            # Apply word trims to exact timestamps
            trim_start = int(e.get("trim_start_words", 0))
            trim_end = int(e.get("trim_end_words", 0))
            self._apply_word_trims(c, trim_start, trim_end)

    def _apply_word_trims(self, candidate: CandidateClip, trim_start: int, trim_end: int):
        """Converts word trims from LLM into exact start and end timestamps."""
        words = candidate.words
        n_words = len(words)
        if n_words <= 5:
            return  # Too short to trim safely

        new_start = candidate.start_time
        new_end = candidate.end_time

        if 0 < trim_start < n_words - 4:
            new_start = words[trim_start].start
            words = words[trim_start:]

        if 0 < trim_end < len(words) - 4:
            new_end = words[-trim_end - 1].end
            words = words[:-trim_end]

        if new_end - new_start >= 10.0:
            candidate.start_time = round(new_start, 2)
            candidate.end_time = round(new_end, 2)
            candidate.duration = round(new_end - new_start, 2)
            candidate.words = words
            candidate.text = " ".join(w.word for w in words).strip()

    def _fallback_scoring(self, candidates: List[CandidateClip]) -> List[CandidateClip]:
        """Fallback: uses signal score as final score and generates rule-based titles."""
        for c in candidates:
            self._fallback_single(c)
        return candidates

    def _fallback_single(self, c: CandidateClip):
        c.final_score = c.signal_score
        c.llm_score = None
        c.rejection = False
        c.reason = "Ranked via multi-modal signal score"
        c.title = HighlightRuleEngine.generate_deterministic_title(c.text)

    def _extract_keyframes_b64(self, video_path: Path, candidate: CandidateClip) -> List[str]:
        """Extracts 3 keyframes for visual content."""
        images = []
        try:
            cap = cv2.VideoCapture(str(video_path))
            for t in candidate.keyframe_timestamps[:3]:
                cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000.0)
                ret, frame = cap.read()
                if ret:
                    small = cv2.resize(frame, (320, 180))
                    _, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
                    b64 = base64.b64encode(buf).decode("utf-8")
                    images.append(b64)
            cap.release()
        except Exception as e:
            logger.warning(f"Could not extract keyframes: {e}")
        return images
