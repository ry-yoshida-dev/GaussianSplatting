"""Training and rendering on the Apple GPU, scored on views that were not trained on."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from camera_parameter import PinholeCameraModel
from rotation import RotationMatrix
from textured_scene import TexturedScene

from gaussian_splatting import (
    ColmapFolder,
    GaussianCloud,
    GaussianRenderer,
    GaussianTrainer,
    SplattingScene,
    SplattingView,
    TrainingBackend,
    TrainingSettings,
)
from gaussian_splatting.cli import RenderCommand, TrainCommand

pytestmark = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")

SHORT_TRAININGS: dict[TrainingBackend, dict[str, object | None]] = {
    TrainingBackend.MSPLAT: {"step_count": 1000, "halving_count": 0},
    TrainingBackend.METAL_GAUSS: {"step_count": 1000, "halving_count": 0, "maximum_gaussian_count": 20_000},
}


def peak_signal_to_noise_ratio(
    renderer: GaussianRenderer, view: SplattingView[PinholeCameraModel, RotationMatrix]
) -> float:
    return float(-10.0 * np.log10(np.mean((renderer.render(view.camera) - view.image / 255.0) ** 2)))


@pytest.mark.parametrize("backend", list(TrainingBackend))
@pytest.mark.parametrize(
    ("offset", "scale"), [((0.0, 0.0, 0.0), 1.0), ((4e5, 3.9e6, 80.0), 200.0)], ids=["small", "map_coordinates"]
)
def test_training_reproduces_views_it_has_not_seen(
    backend: TrainingBackend, offset: tuple[float, float, float], scale: float
) -> None:
    scene: SplattingScene[PinholeCameraModel, RotationMatrix] = TexturedScene(offset=offset, scale=scale).build()
    held_out: tuple[SplattingView[PinholeCameraModel, RotationMatrix], ...] = scene.views[4::8]
    trained: SplattingScene[PinholeCameraModel, RotationMatrix] = replace(
        scene, views=tuple(view for view in scene.views if view not in held_out)
    )
    settings: TrainingSettings = TrainingSettings(backend=backend, parameters=SHORT_TRAININGS[backend])
    cloud: GaussianCloud = GaussianTrainer.load(settings).train(trained)
    renderer: GaussianRenderer = GaussianRenderer(cloud, near_distance=0.01 * scale)
    scores: list[float] = [peak_signal_to_noise_ratio(renderer, view) for view in held_out]
    print(backend, offset, len(cloud), scores)
    assert min(scores) > 25.0


def test_commands_train_and_render(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix], tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    ColmapFolder(tmp_path / "scene").write(scene)
    (tmp_path / "short.yaml").write_text(
        "training:\n  backend: msplat\n  parameters:\n    step_count: 200\n    halving_count: 0\n", encoding="utf-8"
    )
    cloud_path: Path = tmp_path / "cloud.ply"
    TrainCommand.main([str(tmp_path / "scene"), "--config", str(tmp_path / "short.yaml"), "--output", str(cloud_path)])
    RenderCommand.main([str(cloud_path), str(tmp_path / "scene"), "--output-directory", str(tmp_path / "renders")])
    assert len(list((tmp_path / "renders").glob("*.png"))) == len(scene.views)
    assert "Gaussians from 16 views" in capsys.readouterr().out


def test_command_reports_a_missing_scene(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit):
        TrainCommand.main([str(tmp_path / "nowhere"), "--output", str(tmp_path / "cloud.ply")])
    assert "nowhere" in capsys.readouterr().err
