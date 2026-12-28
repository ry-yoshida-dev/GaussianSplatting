from dataclasses import dataclass, replace
from typing import Self

import numpy as np
from array_type import UInt8Array
from camera_parameter import CameraModel, SingleCameraParameter
from PIL import Image
from rotation import SingleRotation

from .pinhole_parameters import pinhole_parameters


@dataclass(frozen=True, eq=False, kw_only=True)
class SplattingView[M: CameraModel, R: SingleRotation]:
    """
    One photograph to train on, with its camera.

    Attributes
    ----------
    name : str
        File name of the image, unique within a scene.
    image : UInt8Array
        RGB image without lens distortion, (H, W, 3).
    camera : SingleCameraParameter
        Pinhole intrinsics of an image of that size, and the world-to-camera pose.

    Raises
    ------
    ValueError
        If the image is not RGB of 8 bits, its size differs from that of the camera, or the camera is not a
        right-handed pinhole camera without skew.
    """

    name: str
    image: UInt8Array
    camera: SingleCameraParameter[M, R]

    def __post_init__(self) -> None:
        width, height = self.camera.intrinsic.image_size.tolist()
        if self.image.dtype != np.uint8 or self.image.shape != (height, width, 3):
            raise ValueError(
                f"{self.name}: the image must be uint8 of the size of the camera, ({height}, {width}, 3). "
                + f"got {self.image.dtype} {self.image.shape}"
            )
        pinhole_parameters(self.camera)

    def resize(self, size: tuple[int, int]) -> Self:
        """
        Resize the image together with its camera.

        Parameters
        ----------
        size : tuple[int, int]
            Width and height in pixels. Another aspect ratio stretches the image, which the focal lengths follow.

        Returns
        -------
        Self
            The same view at that size, or itself if it has it.
        """
        if size == (self.image.shape[1], self.image.shape[0]):
            return self
        resized: Image.Image = Image.fromarray(self.image).resize(size, Image.Resampling.LANCZOS)
        return replace(self, image=np.array(resized, dtype=np.uint8), camera=self.camera.resize(size))
