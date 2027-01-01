"""What the commands and the engine of a process do without training anything."""

import subprocess
from pathlib import Path

import pytest
from camera_parameter import PinholeCameraModel
from rotation import RotationMatrix

from gaussian_splatting import TRAINING_PRESETS, GaussianTrainer, SplattingScene, TrainingBackend, TrainingSettings
from gaussian_splatting.cli import RenderCommand, TrainCommand


def test_presets_are_listed(capsys: pytest.CaptureFixture[str]) -> None:
    TrainCommand.main(["--list-presets"])
    assert capsys.readouterr().out.splitlines() == list(TRAINING_PRESETS.names())


@pytest.mark.parametrize("arguments", [[], ["scene"], ["--output", "cloud.ply"]])
def test_training_needs_a_scene_and_an_output(arguments: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        TrainCommand.main(arguments)
    assert raised.value.code == 2
    assert "--output are required" in capsys.readouterr().err


def test_unknown_preset(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        TrainCommand.main([str(tmp_path), "--output", str(tmp_path / "cloud.ply"), "--preset", "metal_gauss/none"])
    assert raised.value.code == 2
    assert "metal_gauss/none" in capsys.readouterr().err


def run_with_a_failing_engine(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
    parameters: dict[str, object | None],
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[list[str], list[str]]:
    """Return the command metal-gauss was to be run with, and the names of the images it found."""
    commands: list[list[str]] = []
    images: list[str] = []

    def run(command: list[str], *, cwd: Path, check: bool) -> subprocess.CompletedProcess[bytes]:
        assert not check
        commands.append(command)
        images.extend(sorted(path.name for path in (cwd / "images").iterdir()))
        return subprocess.CompletedProcess(command, 3)

    monkeypatch.setattr(subprocess, "run", run)
    settings: TrainingSettings = TrainingSettings(backend=TrainingBackend.METAL_GAUSS, parameters=parameters)
    with pytest.raises(RuntimeError, match="exit code 3"):
        GaussianTrainer.load(settings).train(scene)
    (command,) = commands
    return command, images


def test_metal_gauss_gets_the_parameters(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix], monkeypatch: pytest.MonkeyPatch
) -> None:
    command, images = run_with_a_failing_engine(
        scene,
        {
            "step_count": 12,
            "maximum_gaussian_count": 3456,
            "halving_count": 1,
            "seed": 78,
            "is_smoothing_filtered": True,
        },
        monkeypatch,
    )
    for option, value in (("--steps", "12"), ("--budget", "3456"), ("--num-downscales", "1"), ("--seed", "78")):
        assert command[command.index(option) + 1] == value
    assert "--filter-3d" in command
    # It holds out the first image, which is there twice.
    assert len(images) == len(scene.views) + 1


def test_metal_gauss_chooses_what_is_not_set(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix], monkeypatch: pytest.MonkeyPatch
) -> None:
    command, _ = run_with_a_failing_engine(scene, {}, monkeypatch)
    assert "--budget" not in command
    assert "--filter-3d" not in command


def test_rendering_needs_gaussians(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as raised:
        RenderCommand.main([str(tmp_path / "none.ply"), str(tmp_path), "--output-directory", str(tmp_path)])
    assert raised.value.code == 2
    assert "none.ply" in capsys.readouterr().err
