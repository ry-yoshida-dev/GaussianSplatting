from enum import StrEnum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .trainer import GaussianTrainer


class TrainingBackend(StrEnum):
    """
    Engines ``TrainingSettings`` chooses from, one per folder under ``backends``.

    Attributes
    ----------
    MSPLAT : str
        msplat, whose whole training runs in Metal; the faster one per step. It adds and removes Gaussians by the
        gradient thresholds of the original 3D Gaussian Splatting (Kerbl et al., 2023).
    METAL_GAUSS : str
        metal-gauss, PyTorch with Metal kernels. It moves a limited number of Gaussians to where they are needed, as
        3DGS-MCMC does (Kheradmand et al., 2024), so its memory is known beforehand.
    """

    MSPLAT = "msplat"
    METAL_GAUSS = "metal_gauss"

    @property
    def trainer_type(self) -> "type[GaussianTrainer]":
        """
        Trainer of the engine, importing that engine only.

        Returns
        -------
        type[GaussianTrainer]
            The class in the folder of the engine.
        """
        match self:
            case TrainingBackend.MSPLAT:
                from .msplat import MsplatTrainer

                return MsplatTrainer
            case TrainingBackend.METAL_GAUSS:
                from .metal_gauss import MetalGaussTrainer

                return MetalGaussTrainer
