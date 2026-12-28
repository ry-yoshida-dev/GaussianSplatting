from dataclasses import dataclass

import numpy as np
from array_type import Float64Array, UInt8Array


@dataclass(frozen=True, eq=False, kw_only=True)
class InitialPoints:
    """
    Colored points the first Gaussians are placed on, such as the points of structure from motion or a dense cloud.

    Attributes
    ----------
    positions : Float64Array
        World positions, (P, 3).
    colors : UInt8Array
        RGB colors, (P, 3).

    Raises
    ------
    ValueError
        If the arrays are not (P, 3), a position is not finite, or there are fewer than 4 points, from whose distances
        the engines take the first sizes.
    """

    positions: Float64Array
    colors: UInt8Array

    def __post_init__(self) -> None:
        if self.positions.ndim != 2 or self.positions.shape[1] != 3 or self.colors.shape != self.positions.shape:
            raise ValueError(
                f"positions and colors must both be (P, 3). got {self.positions.shape} and {self.colors.shape}"
            )
        if self.colors.dtype != np.uint8:
            raise ValueError(f"colors must be uint8. got {self.colors.dtype}")
        if len(self.positions) < 4 or not np.all(np.isfinite(self.positions)):
            raise ValueError("at least 4 points are needed, all of them finite.")

    def __len__(self) -> int:
        """Return the number of points P."""
        return len(self.positions)
