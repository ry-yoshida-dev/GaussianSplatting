import math
from dataclasses import dataclass, replace
from typing import ClassVar, Self

import numpy as np
from array_type import Float64Array
from camera_parameter import CameraModel, SingleCameraParameter, SingleExtrinsic
from rotation import SingleRotation

from ..gaussian_cloud import GaussianCloud
from ..scene import InitialPoints, SplattingScene


@dataclass(frozen=True, eq=False, kw_only=True)
class SceneNormalization:
    """
    Shift and scale between the world frame of a scene and the frame an engine trains in.

    Attributes
    ----------
    center : Float64Array
        World position of the origin of the training frame, (3,): the mean of the camera centers.
    scale : float
        Length in the training frame of one unit of the world.
    CAMERA_RADIUS : float
        Largest distance of a camera from the origin of the training frame, that of the scenes the default parameters
        of the engines are tuned on.
    MAXIMUM_DEPTH : float
        Depth 99 percent of the points stay within. metal-gauss leaves out what is deeper than 100.
    """

    CAMERA_RADIUS: ClassVar[float] = 4.0
    MAXIMUM_DEPTH: ClassVar[float] = 50.0

    center: Float64Array
    scale: float

    @classmethod
    def from_scene[M: CameraModel, R: SingleRotation](cls, scene: SplattingScene[M, R]) -> Self:
        """
        Choose the frame for a scene.

        Parameters
        ----------
        scene : SplattingScene
            Scene to train on.
        """
        camera_centers: Float64Array = np.array(
            [view.camera.extrinsic.camera_center for view in scene.views], dtype=np.float64
        )
        center: Float64Array = camera_centers.mean(axis=0)
        camera_radius: float = float(np.linalg.norm(camera_centers - center, axis=1).max())
        point_distance: float = float(np.quantile(np.linalg.norm(scene.points.positions - center, axis=1), 0.99))
        # A point is at most this far from any camera.
        depth: float = camera_radius + point_distance
        limits: list[float] = [
            limit / length
            for limit, length in ((cls.CAMERA_RADIUS, camera_radius), (cls.MAXIMUM_DEPTH, depth))
            if length > 0.0
        ]
        return cls(center=center, scale=min(limits, default=1.0))

    def normalize[M: CameraModel, R: SingleRotation](self, scene: SplattingScene[M, R]) -> SplattingScene[M, R]:
        """
        Bring a scene into the training frame.

        Parameters
        ----------
        scene : SplattingScene
            Scene in the world frame.
        """
        return SplattingScene(
            views=tuple(
                replace(
                    view,
                    camera=SingleCameraParameter(
                        intrinsic=view.camera.intrinsic,
                        extrinsic=SingleExtrinsic(
                            rotation=view.camera.extrinsic.rotation,
                            translation=self.scale
                            * (view.camera.extrinsic.rotation_matrix @ self.center + view.camera.extrinsic.translation),
                        ),
                    ),
                )
                for view in scene.views
            ),
            points=InitialPoints(
                positions=(scene.points.positions - self.center) * self.scale, colors=scene.points.colors
            ),
        )

    def restore(self, cloud: GaussianCloud) -> GaussianCloud:
        """
        Bring trained Gaussians back into the world frame.

        Parameters
        ----------
        cloud : GaussianCloud
            Gaussians in the training frame.
        """
        return replace(
            cloud,
            positions=cloud.positions / self.scale + self.center,
            log_scales=cloud.log_scales - np.float32(math.log(self.scale)),
        )
