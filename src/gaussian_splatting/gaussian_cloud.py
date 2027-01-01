import math
from dataclasses import dataclass
from pathlib import Path
from typing import Self, cast

import numpy as np
import numpy.typing as npt
from array_type import Float32Array, Float64Array
from plyfile import PlyData, PlyElement


@dataclass(frozen=True, eq=False, kw_only=True)
class GaussianCloud:
    """
    The 3D Gaussians a training returns, in the parameterization of the common PLY format.

    Attributes
    ----------
    positions : Float64Array
        Centers in the world frame of the scene, (N, 3).
    rotations : Float32Array
        Quaternions (w, x, y, z) from the axes of each Gaussian to the world, (N, 4), of any length but zero.
    log_scales : Float32Array
        Natural logarithms of the standard deviations along those axes, (N, 3).
    opacity_logits : Float32Array
        Opacities before the sigmoid, (N,).
    spherical_harmonics : Float32Array
        RGB coefficients of the color by viewing direction, (N, B, 3), where B is 1, 4, 9 or 16 for degree 0 to 3. The
        first is the constant term.

    Raises
    ------
    ValueError
        If the shapes disagree or B is not the number of coefficients of a degree up to 3.
    """

    positions: Float64Array
    rotations: Float32Array
    log_scales: Float32Array
    opacity_logits: Float32Array
    spherical_harmonics: Float32Array

    def __post_init__(self) -> None:
        count: int = len(self.positions)
        shapes: tuple[tuple[int, ...], ...] = (
            self.positions.shape,
            self.rotations.shape,
            self.log_scales.shape,
            self.opacity_logits.shape,
        )
        if shapes != ((count, 3), (count, 4), (count, 3), (count,)):
            raise ValueError(f"the arrays must be (N, 3), (N, 4), (N, 3) and (N,). got {shapes}")
        coefficients: tuple[int, ...] = self.spherical_harmonics.shape
        if coefficients not in {(count, basis_count, 3) for basis_count in (1, 4, 9, 16)}:
            raise ValueError(f"spherical_harmonics must be ({count}, 1 | 4 | 9 | 16, 3). got {coefficients}")

    def __len__(self) -> int:
        """Return the number of Gaussians N."""
        return len(self.positions)

    @property
    def spherical_harmonics_degree(self) -> int:
        """Degree of the spherical harmonics, 0 to 3."""
        return math.isqrt(self.spherical_harmonics.shape[1]) - 1

    @classmethod
    def read_ply(cls, path: Path) -> Self:
        """
        Read a PLY file of 3D Gaussian Splatting, as written by most trainers and viewers.

        Parameters
        ----------
        path : Path
            File to read.

        Raises
        ------
        ValueError
            If the file lacks a property of a Gaussian, or has an incomplete set of coefficients.
        """
        vertices: npt.NDArray[np.void] = cast("npt.NDArray[np.void]", PlyData.read(str(path))["vertex"].data)
        available: set[str] = set(vertices.dtype.names or ())

        def columns(*names: str) -> Float64Array:
            missing: list[str] = [name for name in names if name not in available]
            if missing:
                raise ValueError(f"{path} is not a Gaussian Splatting PLY file; it lacks {missing}.")
            return np.stack([np.asarray(vertices[name], dtype=np.float64) for name in names], axis=1)

        higher_count: int = sum(name.startswith("f_rest_") for name in available)
        constant: Float64Array = columns("f_dc_0", "f_dc_1", "f_dc_2")[:, np.newaxis]
        # The file holds every coefficient of red, then of green, then of blue.
        higher: Float64Array = (
            columns(*(f"f_rest_{index}" for index in range(higher_count)))
            .reshape(len(constant), 3, higher_count // 3)
            .transpose(0, 2, 1)
            if higher_count and higher_count % 3 == 0
            else np.empty((len(constant), higher_count, 3))
        )
        return cls(
            positions=columns("x", "y", "z"),
            rotations=columns("rot_0", "rot_1", "rot_2", "rot_3").astype(np.float32),
            log_scales=columns("scale_0", "scale_1", "scale_2").astype(np.float32),
            opacity_logits=columns("opacity")[:, 0].astype(np.float32),
            spherical_harmonics=np.concatenate([constant, higher], axis=1).astype(np.float32),
        )

    def write_ply(self, path: Path) -> None:
        """
        Write the Gaussians as a binary PLY file most viewers open.

        The format holds positions in single precision, about seven digits. Subtract an offset from map coordinates
        before training if the file has to keep their precision.

        Parameters
        ----------
        path : Path
            File to write; its folder is created.
        """
        count: int = len(self)
        higher_count: int = 3 * (self.spherical_harmonics.shape[1] - 1)
        higher: Float32Array = self.spherical_harmonics[:, 1:].transpose(0, 2, 1).reshape(count, higher_count)
        columns: dict[str, Float64Array | Float32Array] = {
            **{name: self.positions[:, axis] for axis, name in enumerate("xyz")},
            **{f"f_dc_{channel}": self.spherical_harmonics[:, 0, channel] for channel in range(3)},
            **{f"f_rest_{index}": higher[:, index] for index in range(higher.shape[1])},
            "opacity": self.opacity_logits,
            **{f"scale_{axis}": self.log_scales[:, axis] for axis in range(3)},
            **{f"rot_{index}": self.rotations[:, index] for index in range(4)},
        }
        vertices = np.empty(count, dtype=[(name, "<f4") for name in columns])
        for name, values in columns.items():
            vertices[name] = values
        path.parent.mkdir(parents=True, exist_ok=True)
        PlyData([PlyElement.describe(vertices, "vertex")], byte_order="<").write(str(path))
