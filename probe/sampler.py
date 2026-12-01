"""Probe sampler extracting high-level profile across 4 sampled 30s chunks."""
from dataclasses import dataclass
from typing import Any, Dict, List, Optional
import numpy as np

from backend.config_loader import app_config
from probe.timeline import TimelineFeatures

@dataclass
class ProbeSummary:
    speech_ratio: float
    words_per_min: float
    motion_mean: float
    scene_cut_rate: float        # Scene cuts per minute
    audio_peak_density: float    # Audio RMS peaks per minute
    music_ratio: float           # Estimated music presence ratio
    speakers: int                # Estimated speakers / vocal changes
    duration_seconds: int

    def to_dict(self) -> Dict[str, Any]:
        return {
            "speech_ratio": round(self.speech_ratio, 3),
            "words_per_min": round(self.words_per_min, 1),
            "motion_mean": round(self.motion_mean, 3),
            "scene_cut_rate": round(self.scene_cut_rate, 2),
            "audio_peak_density": round(self.audio_peak_density, 2),
            "music_ratio": round(self.music_ratio, 3),
            "speakers": self.speakers,
            "duration_seconds": self.duration_seconds,
        }

class ProbeSampler:
    """Samples video at 10%, 35%, 60%, 85% to rapidly classify content dynamics."""

    @classmethod
    def compute_probe(cls, timeline: TimelineFeatures) -> ProbeSummary:
        total_dur = timeline.duration_seconds
        probe_cfg = app_config.get("probe", {})
        positions = probe_cfg.get("sample_positions", [0.10, 0.35, 0.60, 0.85])
        chunk_dur = probe_cfg.get("sample_duration_seconds", 30)

        sampled_seconds_indices = set()
        for pos in positions:
            center_sec = int(pos * total_dur)
            start_sec = max(0, center_sec - chunk_dur // 2)
            end_sec = min(total_dur, start_sec + chunk_dur)
            for s in range(start_sec, end_sec):
                sampled_seconds_indices.add(s)

        if not sampled_seconds_indices:
            sampled_seconds_indices = set(range(min(total_dur, 30)))

        sampled_count = len(sampled_seconds_indices)

        # Aggregate metrics over sampled chunks
        speech_vals = []
        motion_vals = []
        flux_vals = []
        rms_vals = []
        cut_count = 0
        word_count = 0

        for sec_idx in sorted(sampled_seconds_indices):
            sec_feat = timeline.seconds[sec_idx]
            speech_vals.append(sec_feat.speech_ratio)
            motion_vals.append(sec_feat.motion)
            flux_vals.append(sec_feat.spectral_flux)
            rms_vals.append(sec_feat.rms)
            if sec_feat.scene_cut:
                cut_count += 1
            word_count += len(sec_feat.words)

        sample_minutes = max(0.1, sampled_count / 60.0)

        mean_speech = float(np.mean(speech_vals)) if speech_vals else 0.0
        mean_motion = float(np.mean(motion_vals)) if motion_vals else 0.0
        mean_flux = float(np.mean(flux_vals)) if flux_vals else 0.0
        wpm = float(word_count / sample_minutes)
        cut_rate = float(cut_count / sample_minutes)

        # Audio RMS peak density (> 1.2 std above local mean)
        if len(rms_vals) > 5:
            rms_arr = np.array(rms_vals)
            peak_thresh = float(np.mean(rms_arr) + 1.2 * np.std(rms_arr))
            peaks = int(np.sum(rms_arr > peak_thresh))
            audio_peak_density = float(peaks / sample_minutes)
        else:
            audio_peak_density = 0.0

        # Music ratio: estimated from high spectral flux / rhythmic energy accompanied by low speech ratio
        music_candidates = sum(
            1 for s, f, r in zip(speech_vals, flux_vals, rms_vals)
            if (f > 0.40 and s < 0.35 and r > 0.15)
        )
        music_ratio = float(music_candidates / sampled_count) if sampled_count > 0 else 0.0

        return ProbeSummary(
            speech_ratio=round(mean_speech, 3),
            words_per_min=round(wpm, 1),
            motion_mean=round(mean_motion, 3),
            scene_cut_rate=round(cut_rate, 2),
            audio_peak_density=round(audio_peak_density, 2),
            music_ratio=round(music_ratio, 3),
            speakers=1 if mean_speech > 0.2 else 0,
            duration_seconds=total_dur,
        )
