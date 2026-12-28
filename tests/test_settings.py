from dataclasses import fields
from pathlib import Path
from typing import cast

import pytest
from dictconfig_handler import DictConfigHandler
from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

import gaussian_splatting
from gaussian_splatting import TRAINING_PRESETS, GaussianTrainer, TrainingBackend, TrainingSettings
from gaussian_splatting.backends.metal_gauss import MetalGaussParameters, MetalGaussTrainer
from gaussian_splatting.backends.msplat import MsplatParameters, MsplatTrainer


@pytest.mark.parametrize("name", TRAINING_PRESETS.names())
def test_presets_name_every_parameter_and_load(name: str) -> None:
    settings: TrainingSettings = TRAINING_PRESETS.load(name)
    assert name.startswith(f"{settings.backend}/")
    trainer: GaussianTrainer = GaussianTrainer.load(settings)
    assert isinstance(trainer, MsplatTrainer | MetalGaussTrainer)
    document: DictConfig = cast(
        DictConfig, OmegaConf.load(Path(gaussian_splatting.__file__).parent / "config" / f"{name}.yaml")
    )
    assert set(document["training"]["parameters"]) == {field.name for field in fields(trainer.parameters)}


@pytest.mark.parametrize("backend", list(TrainingBackend))
def test_standard_preset_holds_the_defaults(backend: TrainingBackend) -> None:
    trainer: GaussianTrainer = GaussianTrainer.load(TRAINING_PRESETS.load(f"{backend}/standard"))
    assert isinstance(trainer, MsplatTrainer | MetalGaussTrainer)
    assert trainer.parameters == type(trainer.parameters)()


def test_unknown_and_invalid_parameters_are_refused() -> None:
    with pytest.raises(ValueError, match="seed"):
        GaussianTrainer.load(TrainingSettings(backend=TrainingBackend.MSPLAT, parameters={"seed": 1}))
    with pytest.raises(ValueError, match="before the resolution is full"):
        MsplatParameters(step_count=3000)
    with pytest.raises(ValueError, match="maximum_gaussian_count"):
        MetalGaussParameters(maximum_gaussian_count=10)


def test_hydra_composes_a_preset(tmp_path: Path) -> None:
    (tmp_path / "config.yaml").write_text(
        "defaults:\n  - config@_global_: metal_gauss/fast\n  - _self_\n"
        + "hydra:\n  searchpath:\n    - pkg://gaussian_splatting\ntraining:\n  parameters:\n    seed: 4\n",
        encoding="utf-8",
    )
    with initialize_config_dir(config_dir=str(tmp_path), version_base=None):
        config: DictConfig = compose(config_name="config")
    settings: TrainingSettings = DictConfigHandler(cfg=config).build_dataclass(TrainingSettings, key="training")
    assert settings.backend is TrainingBackend.METAL_GAUSS
    assert settings.parameters["seed"] == 4
