"""A small ray-traced scene with known cameras: a textured sphere on a textured ground."""

from dataclasses import dataclass

import numpy as np
from array_type import BoolArray, Float64Array, UInt8Array
from camera_parameter import (
    CoordinateHandedness,
    PinholeCameraModel,
    PixelOrigin,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from handedness_rotation import SingleHandedRotation
from rotation import RotationMatrix

from gaussian_splatting import InitialPoints, SplattingScene, SplattingView


@dataclass(frozen=True)
class TexturedScene:
    """
    Views on an arc around a sphere of radius 1 on a disc of ground before black, in a world shifted and scaled at will.
    """

    offset: tuple[float, float, float] = (0.0, 0.0, 0.0)
    scale: float = 1.0
    view_count: int = 16
    width: int = 160
    height: int = 120
    points_per_view: int = 800

    def build(self) -> SplattingScene[PinholeCameraModel, RotationMatrix]:
        views: list[SplattingView[PinholeCameraModel, RotationMatrix]] = []
        positions: list[Float64Array] = []
        colors: list[UInt8Array] = []
        generator: np.random.Generator = np.random.default_rng(0)
        for index, azimuth in enumerate(np.linspace(-0.9, 0.9, self.view_count)):
            # The focal lengths differ, so that an engine using one camera for every view fails.
            focal: float = 150.0 + 2.0 * (index % 3)
            intrinsic = SingleIntrinsic(
                camera_model=PinholeCameraModel.create(fx=focal, fy=focal, cx=self.width / 2 + 3.0, cy=self.height / 2),
                image_size=np.array([self.width, self.height]),
                pixel_origin=PixelOrigin.CENTER,
            )
            eye: Float64Array = np.array([5.0 * np.sin(azimuth), -5.0 * np.cos(azimuth), 3.0])
            rotation: Float64Array = self._look_at(eye, np.array([0.0, 0.0, 0.6]))
            image, points, is_surface = self._trace(eye, rotation, focal)
            chosen = generator.choice(np.flatnonzero(is_surface), self.points_per_view, replace=False)
            positions.append(points[chosen] * self.scale + self.offset)
            colors.append(image.reshape(-1, 3)[chosen])
            world_eye: Float64Array = eye * self.scale + self.offset
            camera = SingleCameraParameter(
                intrinsic=intrinsic,
                extrinsic=SingleExtrinsic(
                    rotation=SingleHandedRotation(
                        rotation=RotationMatrix(value=rotation), coordinate_handedness=CoordinateHandedness.RIGHT
                    ),
                    translation=-rotation @ world_eye,
                ),
            )
            views.append(SplattingView(name=f"{index:03d}.png", image=image, camera=camera))
        return SplattingScene(
            views=tuple(views),
            points=InitialPoints(positions=np.concatenate(positions), colors=np.concatenate(colors)),
        )

    @staticmethod
    def _look_at(eye: Float64Array, target: Float64Array) -> Float64Array:
        forward: Float64Array = (target - eye) / np.linalg.norm(target - eye)
        right: Float64Array = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        return np.stack([right, np.cross(forward, right), forward])

    def _trace(
        self, eye: Float64Array, rotation: Float64Array, focal: float
    ) -> tuple[UInt8Array, Float64Array, BoolArray]:
        rows, columns = np.divmod(np.arange(self.width * self.height, dtype=np.float64), self.width)
        rays: Float64Array = np.stack(
            [(columns - self.width / 2 - 3.0) / focal, (rows - self.height / 2) / focal, np.ones(len(rows))], axis=1
        )
        directions: Float64Array = rays @ rotation
        # No ray reaches the horizon.
        ground: Float64Array = -eye[2] / directions[:, 2]
        offset: Float64Array = eye - np.array([0.0, 0.0, 1.0])
        a: Float64Array = np.sum(directions**2, axis=1)
        b: Float64Array = directions @ offset
        discriminant: Float64Array = b**2 - a * (offset @ offset - 1.0)
        sphere: Float64Array = np.where(
            discriminant > 0.0, (-b - np.sqrt(np.maximum(discriminant, 0.0))) / a, np.float64(np.inf)
        )
        points: Float64Array = eye + np.minimum(ground, sphere)[:, np.newaxis] * directions
        waves: Float64Array = 0.5 + 0.5 * np.sin(
            points @ np.array([[2.0, 0.5, 1.0], [-1.0, 2.5, 0.5], [0.7, -1.2, 3.0]]).T
        )
        is_surface: BoolArray = np.linalg.norm(points, axis=1) < 4.0
        image: UInt8Array = (
            np.round(waves * is_surface[:, np.newaxis] * 255.0).astype(np.uint8).reshape(self.height, self.width, 3)
        )
        return image, points, is_surface
