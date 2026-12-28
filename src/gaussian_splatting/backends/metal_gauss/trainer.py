import subprocess
import sys
from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import ClassVar, Self, override

from camera_parameter import CameraModel
from dataclass_initializer import DataclassInitializer
from rotation import SingleRotation

from ...scene import ColmapFolder, SplattingScene
from ..trainer import GaussianTrainer
from .parameters import MetalGaussParameters


class MetalGaussTrainer(GaussianTrainer):
    """
    Trains with the command of metal-gauss, in a process of its own, which prints its progress.

    Parameters
    ----------
    parameters : MetalGaussParameters
        Parameters of the training.
    """

    # Larger than any image: ``ColmapFolder.read`` is what reduces images.
    _RESOLUTION_LIMIT: ClassVar[int] = 1_000_000

    def __init__(self, parameters: MetalGaussParameters) -> None:
        self.parameters: MetalGaussParameters = parameters

    @classmethod
    @override
    def from_parameters(cls, parameters: Mapping[str, object | None]) -> Self:
        return cls(DataclassInitializer.build(MetalGaussParameters, dict(parameters)))

    @override
    def _prepare[M: CameraModel, R: SingleRotation](self, scene: SplattingScene[M, R]) -> SplattingScene[M, R]:
        # metal-gauss always holds out the first view by name. A copy takes that place, so that it trains on them all.
        return replace(
            scene,
            views=tuple(
                replace(view, name=f"{index:06d}.png") for index, view in enumerate((scene.views[0], *scene.views))
            ),
        )

    @override
    def _run(self, folder: ColmapFolder, output_path: Path) -> None:
        steps: str = str(self.parameters.step_count)
        command: list[str] = [
            *(sys.executable, "-m", "metal_gauss.train"),
            *("--colmap", str(folder.model_directory)),
            *("--images", str(folder.image_directory)),
            *("--export", str(output_path)),
            *("--steps", steps),
            *("--eval-every", steps),
            *("--eval-split-every", str(sys.maxsize)),
            *("--max-resolution", str(self._RESOLUTION_LIMIT)),
            *("--num-downscales", str(self.parameters.halving_count)),
            *("--seed", str(self.parameters.seed)),
        ]
        if self.parameters.maximum_gaussian_count is not None:
            command += ["--budget", str(self.parameters.maximum_gaussian_count)]
        if self.parameters.is_smoothing_filtered:
            command.append("--filter-3d")
        completed: subprocess.CompletedProcess[bytes] = subprocess.run(command, cwd=folder.path, check=False)
        if completed.returncode != 0:
            raise RuntimeError(f"metal-gauss ended with exit code {completed.returncode}; its output says why.")
