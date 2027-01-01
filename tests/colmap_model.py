"""A COLMAP model written by hand, with everything COLMAP itself writes that the package does not need."""

import struct
from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

import numpy as np
from array_type import Float64Array, UInt8Array
from PIL import Image


@dataclass(frozen=True)
class ColmapModel:
    """
    Two gray images of 8 x 6 pixels by one SIMPLE_PINHOLE camera, with keypoints, and points with tracks.

    The layout is that of https://colmap.github.io/format.html, binary files.
    """

    POSITIONS: ClassVar[Float64Array] = np.arange(15.0).reshape(5, 3)
    COLORS: ClassVar[UInt8Array] = np.arange(15, dtype=np.uint8).reshape(5, 3)

    model_directory: Path
    image_directory: Path

    def write(self) -> None:
        self.model_directory.mkdir(parents=True)
        self.image_directory.mkdir(parents=True)
        (self.model_directory / "cameras.bin").write_bytes(struct.pack("<QiiQQ3d", 1, 7, 0, 8, 6, 9.0, 4.0, 3.0))
        images: list[bytes] = [
            self._image(2, (1.0, 0.0, 0.0, 0.0), (4.0, 5.0, 6.0), "b.png", keypoint_count=3),
            self._image(5, (0.0, 0.0, 0.0, 2.0), (1.0, 2.0, 3.0), "a.png", keypoint_count=0),
        ]
        (self.model_directory / "images.bin").write_bytes(struct.pack("<Q", 2) + b"".join(images))
        points: list[bytes] = [
            struct.pack("<Q3d3BdQ", 10 + index, *position, *color, 0.5, index) + struct.pack("<ii", 2, index) * index
            for index, (position, color) in enumerate(zip(self.POSITIONS, self.COLORS, strict=True))
        ]
        (self.model_directory / "points3D.bin").write_bytes(struct.pack("<Q", len(points)) + b"".join(points))
        for name in ("a.png", "b.png"):
            Image.new("L", (8, 6), 100).save(self.image_directory / name)

    @staticmethod
    def _image(
        image_id: int,
        quaternion: tuple[float, float, float, float],
        translation: tuple[float, float, float],
        name: str,
        keypoint_count: int,
    ) -> bytes:
        return (
            struct.pack("<i7di", image_id, *quaternion, *translation, 7)
            + name.encode()
            + b"\0"
            + struct.pack("<Q", keypoint_count)
            + struct.pack("<ddq", 1.5, 2.5, -1) * keypoint_count
        )
