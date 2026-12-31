from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from camera_parameter import PinholeCameraModel
from rotation import RotationMatrix
from textured_scene import TexturedScene

from gaussian_splatting import GaussianCloud, SplattingScene
from gaussian_splatting.backends.scene_normalization import SceneNormalization


def random_cloud(degree: int) -> GaussianCloud:
    generator: np.random.Generator = np.random.default_rng(degree)
    return GaussianCloud(
        positions=generator.normal(size=(20, 3)),
        rotations=generator.normal(size=(20, 4)).astype(np.float32),
        log_scales=generator.normal(size=(20, 3)).astype(np.float32),
        opacity_logits=generator.normal(size=20).astype(np.float32),
        spherical_harmonics=generator.normal(size=(20, (degree + 1) ** 2, 3)).astype(np.float32),
    )


@pytest.mark.parametrize("degree", [0, 1, 2, 3])
def test_ply_returns_what_was_written(degree: int, tmp_path: Path) -> None:
    cloud: GaussianCloud = random_cloud(degree)
    cloud.write_ply(tmp_path / "new" / "cloud.ply")
    result: GaussianCloud = GaussianCloud.read_ply(tmp_path / "new" / "cloud.ply")
    assert result.spherical_harmonics_degree == degree
    np.testing.assert_allclose(result.positions, cloud.positions, atol=1e-6)
    np.testing.assert_array_equal(result.rotations, cloud.rotations)
    np.testing.assert_array_equal(result.log_scales, cloud.log_scales)
    np.testing.assert_array_equal(result.opacity_logits, cloud.opacity_logits)
    np.testing.assert_array_equal(result.spherical_harmonics, cloud.spherical_harmonics)


def test_cloud_refuses_arrays_that_do_not_fit() -> None:
    cloud: GaussianCloud = random_cloud(1)
    with pytest.raises(ValueError, match="arrays must be"):
        replace(cloud, opacity_logits=cloud.opacity_logits[1:])
    with pytest.raises(ValueError, match="spherical_harmonics"):
        replace(cloud, spherical_harmonics=cloud.spherical_harmonics[:, :3])


def test_normalization_keeps_the_images_and_is_undone() -> None:
    scene: SplattingScene[PinholeCameraModel, RotationMatrix] = TexturedScene(
        offset=(4e5, 3.9e6, 80.0), scale=200.0
    ).build()
    normalization: SceneNormalization = SceneNormalization.from_scene(scene)
    normalized: SplattingScene[PinholeCameraModel, RotationMatrix] = normalization.normalize(scene)
    for index, (before, after) in enumerate(zip(scene.views, normalized.views, strict=True)):
        seen: slice = slice(800 * index, 800 * (index + 1))
        np.testing.assert_allclose(
            before.camera.project(scene.points.positions[seen]).pixels,
            after.camera.project(normalized.points.positions[seen]).pixels,
            atol=1e-4,
        )
        assert np.linalg.norm(after.camera.extrinsic.camera_center) <= SceneNormalization.CAMERA_RADIUS + 1e-6
    cloud: GaussianCloud = replace(random_cloud(0), positions=normalized.points.positions[:20])
    restored: GaussianCloud = normalization.restore(cloud)
    np.testing.assert_allclose(restored.positions, scene.points.positions[:20], atol=1e-6)
    np.testing.assert_allclose(np.exp(restored.log_scales) * normalization.scale, np.exp(cloud.log_scales), rtol=1e-4)
