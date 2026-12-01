"""Algorithm registry managing all algorithm profile implementations."""
from typing import Dict, List, Optional
from algos.action_audio import ActionAudioAlgorithm
from algos.base import BaseAlgorithm
from algos.ensemble_algo import EnsembleAlgorithm
from algos.speech_story import SpeechStoryAlgorithm
from algos.tutorial_steps import TutorialStepsAlgorithm
from algos.visual_music import VisualMusicAlgorithm

class AlgorithmRegistry:
    """Central registry of clipping algorithms."""

    def __init__(self):
        self._algorithms: Dict[str, BaseAlgorithm] = {
            "speech_story": SpeechStoryAlgorithm(),
            "action_audio": ActionAudioAlgorithm(),
            "tutorial_steps": TutorialStepsAlgorithm(),
            "visual_music": VisualMusicAlgorithm(),
            "ensemble": EnsembleAlgorithm(),
        }

    def get(self, name: str) -> Optional[BaseAlgorithm]:
        return self._algorithms.get(name)

    def get_all(self) -> List[BaseAlgorithm]:
        return list(self._algorithms.values())

    def get_specialized(self) -> List[BaseAlgorithm]:
        """Returns non-ensemble specialized algorithms."""
        return [algo for name, algo in self._algorithms.items() if name != "ensemble"]

algorithm_registry = AlgorithmRegistry()
