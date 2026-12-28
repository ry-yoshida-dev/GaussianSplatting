from dataclasses import dataclass


@dataclass(frozen=True, kw_only=True)
class MsplatParameters:
    """
    Parameters of msplat.

    Attributes
    ----------
    step_count : int
        Training steps, each on one view.
    spherical_harmonics_degree : int
        Degree of the color by viewing direction, 0 to 3; 0 gives every Gaussian one color.
    halving_count : int
        How many times the images are halved at the start of the training; 0 trains at full resolution throughout.
    resolution_step_count : int
        Steps after which the resolution doubles, until it is full.
    ssim_weight : float
        Weight in [0, 1] of the structural similarity in the loss, against the absolute difference.
    densification_step_count : int
        Steps between two rounds of adding and removing Gaussians. msplat runs them from step 500 to half of the
        training, so one of up to 1000 steps keeps the number of initial points.
    densification_gradient : float
        Gradient of the position on the image above which a Gaussian is split or cloned; lower values give more
        Gaussians.
    background_color : tuple[float, float, float]
        RGB in [0, 1] behind the Gaussians.

    Raises
    ------
    ValueError
        If a value is out of range, or the steps end before the resolution is full.
    """

    step_count: int = 7000
    spherical_harmonics_degree: int = 3
    halving_count: int = 2
    resolution_step_count: int = 2000
    ssim_weight: float = 0.2
    densification_step_count: int = 100
    densification_gradient: float = 0.0002
    background_color: tuple[float, float, float] = (0.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        if min(self.step_count, self.resolution_step_count, self.densification_step_count) <= 0:
            raise ValueError("the step counts must be positive.")
        if not 0 <= self.spherical_harmonics_degree <= 3:
            raise ValueError(f"spherical_harmonics_degree must be 0 to 3. got {self.spherical_harmonics_degree}")
        if self.halving_count < 0:
            raise ValueError(f"halving_count must not be negative. got {self.halving_count}")
        if self.halving_count * self.resolution_step_count >= self.step_count:
            raise ValueError(
                f"{self.step_count} steps end before the resolution is full, after halving_count x "
                + f"resolution_step_count = {self.halving_count * self.resolution_step_count}."
            )
        if not 0.0 <= self.ssim_weight <= 1.0:
            raise ValueError(f"ssim_weight must be within [0, 1]. got {self.ssim_weight}")
        if not self.densification_gradient > 0.0:
            raise ValueError(f"densification_gradient must be positive. got {self.densification_gradient}")
        if not all(0.0 <= channel <= 1.0 for channel in self.background_color):
            raise ValueError(f"background_color must be within [0, 1]. got {self.background_color}")
