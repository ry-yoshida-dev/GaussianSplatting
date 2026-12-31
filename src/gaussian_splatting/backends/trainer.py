from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Self

from camera_parameter import CameraModel
from rotation import SingleRotation

from ..gaussian_cloud import GaussianCloud
from ..scene import ColmapFolder, SplattingScene
from ..training_settings import TrainingSettings
from .scene_normalization import SceneNormalization


class GaussianTrainer(ABC):
    """
    Trains 3D Gaussians on a scene with one engine.

    The engines read a COLMAP folder and write a PLY file, so a trainer only has to run its engine between the two. The
    scene is centered and scaled for the engine and the result put back, because the engines compute in single
    precision and some leave out what is deeper than a fixed distance.
    """

    @staticmethod
    def load(settings: TrainingSettings) -> "GaussianTrainer":
        """
        Build the trainer of the settings.

        Parameters
        ----------
        settings : TrainingSettings
            Engine and its parameters.

        Raises
        ------
        TypeError
            If a parameter has a value of another type.
        ValueError
            If a parameter is unknown or invalid.
        """
        return settings.backend.trainer_type.from_parameters(settings.parameters)

    def train[M: CameraModel, R: SingleRotation](self, scene: SplattingScene[M, R]) -> GaussianCloud:
        """
        Train Gaussians that reproduce the views.

        Parameters
        ----------
        scene : SplattingScene
            Views and points.

        Returns
        -------
        GaussianCloud
            Gaussians in the world frame of the scene.

        Raises
        ------
        RuntimeError
            If the engine fails.
        """
        normalization: SceneNormalization = SceneNormalization.from_scene(scene)
        with TemporaryDirectory(prefix="gaussian_splatting_") as directory:
            folder: ColmapFolder = ColmapFolder(Path(directory))
            folder.write(self._prepare(normalization.normalize(scene)))
            output_path: Path = folder.path / "gaussians.ply"
            self._run(folder, output_path)
            return normalization.restore(GaussianCloud.read_ply(output_path))

    @classmethod
    @abstractmethod
    def from_parameters(cls, parameters: Mapping[str, object | None]) -> Self:
        """
        Build the trainer from the fields of its parameter dataclass, as a configuration writes them.

        Parameters
        ----------
        parameters : Mapping[str, object | None]
            Fields by name; missing ones take their defaults.
        """

    def _prepare[M: CameraModel, R: SingleRotation](self, scene: SplattingScene[M, R]) -> SplattingScene[M, R]:
        """Adapt the normalized scene to what the engine does with the folder."""
        return scene

    @abstractmethod
    def _run(self, folder: ColmapFolder, output_path: Path) -> None:
        """Train on the folder and write the Gaussians, in its frame, as a PLY file."""
