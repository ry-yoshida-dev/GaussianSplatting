from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MetalGaussParameters:
    """
    Parameters of metal-gauss, whose spherical harmonics are always of degree 3 and whose background is black.

    Attributes
    ----------
    step_count : int
        Training steps, each on one view.
    maximum_gaussian_count : int | None
        Number of Gaussians the training grows to; None lets metal-gauss choose it from ``step_count``.
    halving_count : int
        How many times the images are halved at the start of the training; the resolution is full after two thirds of
        the steps. 0 trains at full resolution throughout.
    is_smoothing_filtered : bool
        Whether no Gaussian gets smaller than the views resolve (Mip-Splatting, Yu et al., 2024), which avoids
        artifacts when the result is seen from closer or farther away than the photographs.
    seed : int
        Seed of the random numbers. Results of one seed are close, not identical.

    Raises
    ------
    ValueError
        If a value is out of range.
    """

    step_count: int = 7000
    maximum_gaussian_count: int | None = None
    halving_count: int = 2
    is_smoothing_filtered: bool = False
    seed: int = 0

    def __post_init__(self) -> None:
        if self.step_count <= 0:
            raise ValueError(f"step_count must be positive. got {self.step_count}")
        if self.maximum_gaussian_count is not None and self.maximum_gaussian_count < 1000:
            raise ValueError(f"maximum_gaussian_count must be at least 1000. got {self.maximum_gaussian_count}")
        if self.halving_count < 0:
            raise ValueError(f"halving_count must not be negative. got {self.halving_count}")
        if self.seed < 0:
            raise ValueError(f"seed must not be negative. got {self.seed}")
