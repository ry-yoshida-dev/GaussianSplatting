from functools import cached_property

import numpy as np
import torch
from array_type import Float32Array, Float64Array
from camera_parameter import CameraModel, SingleCameraParameter
from metal_gauss import metal_backend
from rotation import SingleRotation

from .gaussian_cloud import GaussianCloud
from .scene import pinhole_parameters


class GaussianRenderer:
    """
    Renders Gaussians from any pinhole camera on the Apple GPU, whichever engine trained them.

    It uses the Metal rasterizer of metal-gauss, whose kernels are compiled the first time it runs on a machine; this
    needs the Command Line Tools of Xcode.

    Parameters
    ----------
    cloud : GaussianCloud
        Gaussians to render.
    background_color : tuple[float, float, float]
        RGB in [0, 1] behind the Gaussians.
    near_distance : float
        Depth in scene units before which Gaussians are left out.

    Raises
    ------
    ValueError
        If the color or the distance is out of range.
    RuntimeError
        If the machine has no Apple GPU.
    """

    def __init__(
        self,
        cloud: GaussianCloud,
        *,
        background_color: tuple[float, float, float] = (0.0, 0.0, 0.0),
        near_distance: float = 0.01,
    ) -> None:
        if not all(0.0 <= channel <= 1.0 for channel in background_color):
            raise ValueError(f"background_color must be within [0, 1]. got {background_color}")
        if not near_distance > 0.0:
            raise ValueError(f"near_distance must be positive. got {near_distance}")
        if not torch.backends.mps.is_available():
            raise RuntimeError("rendering needs the GPU of an Apple Silicon Mac.")
        self.cloud: GaussianCloud = cloud
        self.background_color: tuple[float, float, float] = background_color
        self.near_distance: float = near_distance

    def render[M: CameraModel, R: SingleRotation](self, camera: SingleCameraParameter[M, R]) -> Float32Array:
        """
        Render one image.

        Parameters
        ----------
        camera : SingleCameraParameter
            Pinhole camera in the world frame of the Gaussians.

        Returns
        -------
        Float32Array
            RGB image in [0, 1], (H, W, 3).

        Raises
        ------
        ValueError
            If the camera is not a pinhole camera without skew.
        """
        fx, fy, cx, cy = pinhole_parameters(camera)
        width, height = camera.intrinsic.image_size.tolist()
        rotation: Float64Array = np.asarray(camera.extrinsic.rotation_matrix, dtype=np.float64)
        world_to_camera: Float64Array = np.eye(4)
        world_to_camera[:3, :3] = rotation
        # The GPU holds the Gaussians around their center, so that map coordinates keep their precision.
        world_to_camera[:3, 3] = rotation @ self._center + camera.extrinsic.translation
        positions, rotations, scales, opacities, spherical_harmonics = self._tensors
        with torch.no_grad():
            image: torch.Tensor = metal_backend.render(
                positions,
                rotations,
                scales,
                opacities,
                spherical_harmonics,
                torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float32),
                torch.tensor(world_to_camera, dtype=torch.float32),
                width,
                height,
                sh_degree=self.cloud.spherical_harmonics_degree,
                near=self.near_distance,
                # The default leaves out everything deeper than 100.
                far=1e30,
                background=self.background_color,
            )[0]
        result: Float32Array = image.clamp(0.0, 1.0).cpu().numpy()
        return result

    @cached_property
    def _center(self) -> Float64Array:
        center: Float64Array = np.median(self.cloud.positions, axis=0) if len(self.cloud) else np.zeros(3)
        return center

    @cached_property
    def _tensors(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        def on_gpu(values: Float32Array | Float64Array) -> torch.Tensor:
            return torch.tensor(values, dtype=torch.float32, device="mps")

        return (
            on_gpu(self.cloud.positions - self._center),
            torch.nn.functional.normalize(on_gpu(self.cloud.rotations), dim=1),
            on_gpu(self.cloud.log_scales).exp(),
            on_gpu(self.cloud.opacity_logits).sigmoid(),
            on_gpu(self.cloud.spherical_harmonics),
        )
