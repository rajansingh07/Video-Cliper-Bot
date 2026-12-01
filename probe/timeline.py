"""Unified 1-second multi-modal timeline data structures."""
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

@dataclass
class WordToken:
    word: str
    start: float
    end: float
    probability: float

@dataclass
class SecondFeatures:
    second: int
    words: List[WordToken] = field(default_factory=list)
    speech_ratio: float = 0.0      # 0.0 to 1.0 (VAD speech activity)
    rms: float = 0.0               # 0.0 to 1.0 (Root-Mean-Square volume)
    spectral_flux: float = 0.0     # 0.0 to 1.0 (Spectral energy change / beat detection)
    zcr: float = 0.0               # 0.0 to 1.0 (Zero-crossing rate)
    motion: float = 0.0            # 0.0 to 1.0 (Visual motion / optical flow)
    scene_cut: bool = False        # Scene cut detected in this second
    retention: Optional[float] = None  # Audience retention score (0.0 to 1.0), None if missing

@dataclass
class TimelineFeatures:
    duration_seconds: int
    seconds: List[SecondFeatures] = field(default_factory=list)
    video_path: Optional[str] = None
    audio_path: Optional[str] = None

    def get_array(self, feature_name: str) -> np.ndarray:
        """Returns 1D numpy array for the requested feature across all seconds."""
        arr = np.zeros(self.duration_seconds, dtype=np.float32)
        for i, s in enumerate(self.seconds[:self.duration_seconds]):
            val = getattr(s, feature_name, 0.0)
            if val is not None:
                arr[i] = float(val)
        return arr

    def get_window_text(self, start_sec: float, end_sec: float) -> str:
        """Extracts text spoken within the given timestamp interval."""
        tokens = self.get_words_in_window(start_sec, end_sec)
        return " ".join(t.word for t in tokens).strip()

    def get_words_in_window(self, start_sec: float, end_sec: float) -> List[WordToken]:
        """Returns all word tokens whose timestamps intersect the window."""
        result = []
        start_idx = max(0, int(start_sec))
        end_idx = min(self.duration_seconds, int(end_sec) + 1)
        for sec in range(start_idx, end_idx):
            if sec < len(self.seconds):
                for w in self.seconds[sec].words:
                    if w.end >= start_sec - 0.1 and w.start <= end_sec + 0.1:
                        result.append(w)
        # Deduplicate while preserving order
        seen = set()
        deduped = []
        for w in result:
            k = (round(w.start, 2), round(w.end, 2), w.word)
            if k not in seen:
                seen.add(k)
                deduped.append(w)
        return deduped
