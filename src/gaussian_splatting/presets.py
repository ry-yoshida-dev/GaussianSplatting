"""The packaged presets, each naming an engine with its parameters."""

from dictconfig_handler import PresetCatalog

from .training_settings import TrainingSettings

TRAINING_PRESETS: PresetCatalog[TrainingSettings] = PresetCatalog(
    TrainingSettings, package="gaussian_splatting", section="training"
)
"""
The YAML presets under ``config``, by ``<backend>/<name>``.

``GaussianTrainer.load(TRAINING_PRESETS.load("msplat/fast"))`` is the shortest way to a trainer, and ``load_file``
reads an edited copy of a preset.
"""
