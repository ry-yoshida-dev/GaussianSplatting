"""Images of a few Gaussians whose look is known."""

from pathlib import Path

import numpy as np
import numpy.typing as npt
import pytest
import torch
from array_type import Float64Array
from camera_parameter import CameraModel, SingleCameraParameter
from colmap_model import ColmapModel
from PIL import Image
from rotation import SingleRotation

from gaussian_splatting import ColmapFolder, GaussianCloud, GaussianRenderer
from gaussian_splatting.cli import RenderCommand

needs_gpu = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple GPU")

# The constant spherical harmonic.
BASIS: float = 0.5 / np.sqrt(np.pi)


def one_gaussian(position: npt.NDArray[np.floating], color: tuple[float, float, float], scale: float) -> GaussianCloud:
    """Return an opaque ball of the color."""
    return GaussianCloud(
        positions=position.reshape(1, 3).astype(np.float64),
        rotations=np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        log_scales=np.full((1, 3), np.log(scale), dtype=np.float32),
        opacity_logits=np.array([20.0], dtype=np.float32),
        spherical_harmonics=((np.array(color) - 0.5) / BASIS).reshape(1, 1, 3).astype(np.float32),
    )


@pytest.fixture
def camera(tmp_path: Path) -> SingleCameraParameter[CameraModel, SingleRotation]:
    """Camera b of the model: no rotation, and its center at (-4, -5, -6)."""
    ColmapModel(tmp_path / "sparse", tmp_path / "images").write()
    return ColmapFolder(tmp_path).read_cameras()["b.png"]


def test_settings_out_of_range() -> None:
    cloud: GaussianCloud = one_gaussian(np.zeros(3), (1.0, 0.0, 0.0), 1.0)
    for color in ((1.1, 0.0, 0.0), (0.0, 0.0, -0.1)):
        with pytest.raises(ValueError, match="background_color"):
            GaussianRenderer(cloud, background_color=color)
    for distance in (0.0, float("nan")):
        with pytest.raises(ValueError, match="near_distance"):
            GaussianRenderer(cloud, near_distance=distance)


@needs_gpu
@pytest.mark.parametrize("depth", [2.0, 1000.0])
def test_gaussian_lies_where_the_camera_projects_it(
    depth: float, camera: SingleCameraParameter[CameraModel, SingleRotation]
) -> None:
    # At the pixel in column 6 and row 1, whose center COLMAP puts at (6.5, 1.5).
    ray: Float64Array = np.array([(6.5 - 4.0) / 9.0, (1.5 - 3.0) / 9.0, 1.0])
    cloud: GaussianCloud = one_gaussian(
        camera.extrinsic.camera_center + depth * ray, (1.0, 0.0, 0.25), scale=0.05 * depth
    )
    image = GaussianRenderer(cloud, background_color=(0.0, 1.0, 0.0)).render(camera)
    assert image.shape == (6, 8, 3)
    assert image[1, 6] == pytest.approx([1.0, 0.0, 0.25], abs=0.05)
    assert image[5, 0] == pytest.approx([0.0, 1.0, 0.0], abs=1e-3)


@needs_gpu
def test_gaussian_before_the_near_distance_is_left_out(
    camera: SingleCameraParameter[CameraModel, SingleRotation],
) -> None:
    cloud: GaussianCloud = one_gaussian(
        camera.extrinsic.camera_center + np.array([0.0, 0.0, 2.0]), (1.0, 1.0, 1.0), scale=0.5
    )
    assert GaussianRenderer(cloud, near_distance=1.9).render(camera).max() > 0.5
    assert GaussianRenderer(cloud, near_distance=2.1).render(camera).max() == 0.0


@needs_gpu
def test_no_gaussians_leave_the_background(camera: SingleCameraParameter[CameraModel, SingleRotation]) -> None:
    empty: GaussianCloud = GaussianCloud(
        positions=np.empty((0, 3)),
        rotations=np.empty((0, 4), dtype=np.float32),
        log_scales=np.empty((0, 3), dtype=np.float32),
        opacity_logits=np.empty(0, dtype=np.float32),
        spherical_harmonics=np.empty((0, 1, 3), dtype=np.float32),
    )
    image = GaussianRenderer(empty, background_color=(0.25, 0.5, 1.0)).render(camera)
    assert image == pytest.approx(np.broadcast_to([0.25, 0.5, 1.0], (6, 8, 3)))


@needs_gpu
def test_command_writes_the_rendered_values(
    camera: SingleCameraParameter[CameraModel, SingleRotation], tmp_path: Path
) -> None:
    cloud: GaussianCloud = one_gaussian(
        camera.extrinsic.camera_center + np.array([0.0, 0.0, 2.0]), (1.0, 0.5, 0.0), scale=0.5
    )
    cloud.write_ply(tmp_path / "cloud.ply")
    RenderCommand.main([str(tmp_path / "cloud.ply"), str(tmp_path), "--output-directory", str(tmp_path / "renders")])
    with Image.open(tmp_path / "renders" / "b.png") as file:
        written = np.array(file)
    assert written.max() > 200
    np.testing.assert_allclose(written / 255.0, GaussianRenderer(cloud).render(camera), atol=0.51 / 255.0)
