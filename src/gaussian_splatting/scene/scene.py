from collections import Counter
from dataclasses import dataclass

from camera_parameter import CameraModel
from rotation import SingleRotation

from .initial_points import InitialPoints
from .view import SplattingView


@dataclass(frozen=True, eq=False, kw_only=True)
class SplattingScene[M: CameraModel, R: SingleRotation]:
    """
    What a training starts from: photographs with their cameras, and points, in one world frame.

    Attributes
    ----------
    views : tuple[SplattingView, ...]
        Views to train on.
    points : InitialPoints
        Points the first Gaussians are placed on.

    Raises
    ------
    ValueError
        If there is no view, or two have the same name.
    """

    views: tuple[SplattingView[M, R], ...]
    points: InitialPoints

    def __post_init__(self) -> None:
        if not self.views:
            raise ValueError("a scene needs at least one view.")
        repeated: list[str] = [name for name, count in Counter(view.name for view in self.views).items() if count > 1]
        if repeated:
            raise ValueError(f"the names of views must be unique. got {repeated} more than once")
