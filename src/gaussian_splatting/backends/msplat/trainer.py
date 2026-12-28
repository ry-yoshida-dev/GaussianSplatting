from collections.abc import Mapping
from dataclasses import replace
from pathlib import Path
from typing import Self, override

import msplat
from camera_parameter import CameraModel
from dataclass_initializer import DataclassInitializer
from rotation import SingleRotation

from ...scene import ColmapFolder, SplattingScene
from ..trainer import GaussianTrainer
from .image_size import trainable_image_size
from .parameters import MsplatParameters


class MsplatTrainer(GaussianTrainer):
    """
    Trains with msplat, inside this process.

    Parameters
    ----------
    parameters : MsplatParameters
        Parameters of the training.
    """

    def __init__(self, parameters: MsplatParameters) -> None:
        self.parameters: MsplatParameters = parameters

    @classmethod
    @override
    def from_parameters(cls, parameters: Mapping[str, object | None]) -> Self:
        return cls(DataclassInitializer.build(MsplatParameters, dict(parameters)))

    @override
    def _prepare[M: CameraModel, R: SingleRotation](self, scene: SplattingScene[M, R]) -> SplattingScene[M, R]:
        return replace(
            scene,
            views=tuple(
                view.resize(
                    trainable_image_size(view.image.shape[1], view.image.shape[0], self.parameters.halving_count)
                )
                for view in scene.views
            ),
        )

    @override
    def _run(self, folder: ColmapFolder, output_path: Path) -> None:
        trainer: msplat.GaussianTrainer = msplat.GaussianTrainer(
            msplat.Dataset(str(folder.path)),
            msplat.TrainingConfig(
                iterations=self.parameters.step_count,
                sh_degree=self.parameters.spherical_harmonics_degree,
                num_downscales=self.parameters.halving_count,
                resolution_schedule=self.parameters.resolution_step_count,
                ssim_weight=self.parameters.ssim_weight,
                refine_every=self.parameters.densification_step_count,
                densify_grad_thresh=self.parameters.densification_gradient,
                bg_color=list(self.parameters.background_color),
                # Without it, the file would be in a frame of msplat's own.
                keep_crs=True,
            ),
        )
        for _ in range(self.parameters.step_count):
            trainer.step()
        msplat.sync()
        trainer.export_ply(str(output_path))
