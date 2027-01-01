from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from array_type import Float64Array
from camera_parameter import PinholeCameraModel
from rotation import RotationMatrix
from textured_scene import TexturedScene

from gaussian_splatting import GaussianCloud, SplattingScene
from gaussian_splatting.backends.scene_normalization import SceneNormalization

PLY_COLORS: tuple[str, ...] = ("f_dc_0", "f_dc_1", "f_dc_2")
PLY_SHAPES: tuple[str, ...] = ("scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3")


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


@pytest.mark.parametrize("degree", [0, 3])
def test_ply_without_gaussians(degree: int, tmp_path: Path) -> None:
    empty: GaussianCloud = GaussianCloud(
        positions=np.empty((0, 3)),
        rotations=np.empty((0, 4), dtype=np.float32),
        log_scales=np.empty((0, 3), dtype=np.float32),
        opacity_logits=np.empty(0, dtype=np.float32),
        spherical_harmonics=np.empty((0, (degree + 1) ** 2, 3), dtype=np.float32),
    )
    empty.write_ply(tmp_path / "cloud.ply")
    result: GaussianCloud = GaussianCloud.read_ply(tmp_path / "cloud.ply")
    assert (len(result), result.spherical_harmonics_degree) == (0, degree)


def write_text_ply(path: Path, names: Sequence[str]) -> None:
    """Write a PLY file of one vertex that has the index of a property as its value."""
    header: list[str] = ["ply", "format ascii 1.0", "element vertex 1", *(f"property float {name}" for name in names)]
    path.write_text("\n".join([*header, "end_header", " ".join(str(index) for index in range(len(names))), ""]))


def test_ply_of_other_programs_is_read_by_name(tmp_path: Path) -> None:
    # Other programs write normals, and the order is theirs.
    names: list[str] = [*(f"f_rest_{index}" for index in range(9)), "x", "y", "z", "nx", "ny", "nz", "opacity"]
    write_text_ply(tmp_path / "cloud.ply", [*names, *PLY_COLORS, *PLY_SHAPES])
    cloud: GaussianCloud = GaussianCloud.read_ply(tmp_path / "cloud.ply")
    assert cloud.positions.tolist() == [[9.0, 10.0, 11.0]]
    assert cloud.opacity_logits.tolist() == [15.0]
    assert cloud.log_scales.tolist() == [[19.0, 20.0, 21.0]]
    assert cloud.rotations.tolist() == [[22.0, 23.0, 24.0, 25.0]]
    # Three coefficients of red come first, then three of green, then three of blue.
    assert cloud.spherical_harmonics[0].T.tolist() == [
        [16.0, 0.0, 1.0, 2.0],
        [17.0, 3.0, 4.0, 5.0],
        [18.0, 6.0, 7.0, 8.0],
    ]


@pytest.mark.parametrize(
    ("names", "message"),
    [
        (("x", "y", "z", *PLY_COLORS, *PLY_SHAPES), "lacks .*opacity"),
        (("x", "y", "z", "opacity", "f_rest_0", *PLY_COLORS, *PLY_SHAPES), "spherical_harmonics"),
    ],
)
def test_other_ply_files_are_refused(names: tuple[str, ...], message: str, tmp_path: Path) -> None:
    write_text_ply(tmp_path / "cloud.ply", names)
    with pytest.raises(ValueError, match=message):
        GaussianCloud.read_ply(tmp_path / "cloud.ply")


def normalized_distances(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
) -> tuple[Float64Array, Float64Array]:
    """Distances of the cameras and of the points from the origin of the training frame."""
    normalized: SplattingScene[PinholeCameraModel, RotationMatrix] = SceneNormalization.from_scene(scene).normalize(
        scene
    )
    centers: Float64Array = np.array(
        [view.camera.extrinsic.camera_center for view in normalized.views], dtype=np.float64
    )
    np.testing.assert_allclose(centers.mean(axis=0), 0.0, atol=1e-9)
    return np.linalg.norm(centers, axis=1), np.linalg.norm(normalized.points.positions, axis=1)


def test_cameras_of_a_near_scene_reach_the_radius(scene: SplattingScene[PinholeCameraModel, RotationMatrix]) -> None:
    cameras, points = normalized_distances(scene)
    assert cameras.max() == pytest.approx(4.0)
    assert cameras.max() + np.quantile(points, 0.99) < 50.0


def test_points_of_a_deep_scene_stay_within_the_depth(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
) -> None:
    deep: SplattingScene[PinholeCameraModel, RotationMatrix] = replace(
        scene, points=replace(scene.points, positions=scene.points.positions * 1000.0)
    )
    cameras, points = normalized_distances(deep)
    assert cameras.max() < 4.0
    # The camera farthest from the origin may look at a point on the other side of it.
    assert cameras.max() + np.quantile(points, 0.99) == pytest.approx(50.0)


def test_scene_of_one_view_is_scaled_by_its_depth(scene: SplattingScene[PinholeCameraModel, RotationMatrix]) -> None:
    cameras, points = normalized_distances(replace(scene, views=scene.views[:1]))
    assert cameras.max() == pytest.approx(0.0, abs=1e-9)
    assert np.quantile(points, 0.99) == pytest.approx(50.0)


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
