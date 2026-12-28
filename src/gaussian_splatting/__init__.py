"""3D Gaussian Splatting on Apple Silicon: training with interchangeable engines, and rendering of the result."""

from .backends import GaussianTrainer, TrainingBackend
from .gaussian_cloud import GaussianCloud
from .presets import TRAINING_PRESETS
from .renderer import GaussianRenderer
from .scene import ColmapFolder, InitialPoints, SplattingScene, SplattingView
from .training_settings import TrainingSettings

__all__ = [
    "TRAINING_PRESETS",
    "ColmapFolder",
    "GaussianCloud",
    "GaussianRenderer",
    "GaussianTrainer",
    "InitialPoints",
    "SplattingScene",
    "SplattingView",
    "TrainingBackend",
    "TrainingSettings",
]
