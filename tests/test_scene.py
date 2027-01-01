from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from array_type import Float64Array, UInt8Array
from camera_parameter import (
    CameraModel,
    CoordinateHandedness,
    PinholeCameraModel,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from colmap_model import ColmapModel
from handedness_rotation import SingleHandedRotation
from PIL import Image
from rotation import RotationMatrix, SingleRotation
from textured_scene import TexturedScene

from gaussian_splatting import ColmapFolder, InitialPoints, SplattingScene, SplattingView
from gaussian_splatting.scene import pinhole_parameters


def test_colmap_folder_returns_what_was_written(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix], tmp_path: Path
) -> None:
    renamed: SplattingScene[PinholeCameraModel, RotationMatrix] = replace(
        scene, views=(replace(scene.views[0], name="left/a.JPG"), *scene.views[1:])
    )
    ColmapFolder(tmp_path).write(renamed)
    result: SplattingScene[CameraModel, SingleRotation] = ColmapFolder(tmp_path).read()
    written: dict[str, SplattingView[PinholeCameraModel, RotationMatrix]] = {view.name: view for view in renamed.views}
    assert [view.name for view in result.views] == sorted([*list(written)[1:], "left/a.JPG.png"])
    for view in result.views:
        source: SplattingView[PinholeCameraModel, RotationMatrix] = written[view.name.replace(".JPG.png", ".JPG")]
        np.testing.assert_array_equal(view.image, source.image)
        np.testing.assert_allclose(pinhole_parameters(view.camera), pinhole_parameters(source.camera))
        np.testing.assert_allclose(view.camera.extrinsic.matrix, source.camera.extrinsic.matrix, atol=1e-12)
    np.testing.assert_array_equal(result.points.positions, scene.points.positions)
    np.testing.assert_array_equal(result.points.colors, scene.points.colors)


def test_reading_reduces_images_with_their_cameras(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix], tmp_path: Path
) -> None:
    ColmapFolder(tmp_path).write(scene)
    result: SplattingScene[CameraModel, SingleRotation] = ColmapFolder(tmp_path).read(maximum_image_side=80)
    assert result.views[0].image.shape == (60, 80, 3)
    np.testing.assert_allclose(
        pinhole_parameters(result.views[0].camera), np.array(pinhole_parameters(scene.views[0].camera)) / 2.0
    )


def test_a_stretched_view_shows_points_at_the_stretched_pixels(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
) -> None:
    view: SplattingView[PinholeCameraModel, RotationMatrix] = scene.views[0]
    stretched: SplattingView[PinholeCameraModel, RotationMatrix] = view.resize((320, 180))
    assert stretched.image.shape == (180, 320, 3)
    np.testing.assert_allclose(
        pinhole_parameters(stretched.camera),
        np.array(pinhole_parameters(view.camera)) * np.array([2.0, 1.5, 2.0, 1.5]),
    )
    assert view.resize((view.image.shape[1], view.image.shape[0])) is view


def test_missing_folder_is_reported(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        ColmapFolder(tmp_path / "nowhere").read()


def test_views_refuse_lens_distortion_and_other_sizes(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
) -> None:
    view: SplattingView[PinholeCameraModel, RotationMatrix] = scene.views[0]
    distorted = SingleIntrinsic(
        camera_model=RadialTangentialCameraModel.create(fx=150.0, fy=150.0, cx=80.0, cy=60.0, k1=-0.1),
        image_size=view.camera.intrinsic.image_size,
        pixel_origin=view.camera.intrinsic.pixel_origin,
    )
    with pytest.raises(ValueError, match="undistort"):
        SplattingView(
            name="distorted",
            image=view.image,
            camera=SingleCameraParameter(intrinsic=distorted, extrinsic=view.camera.extrinsic),
        )
    with pytest.raises(ValueError, match="size of the camera"):
        replace(view, image=view.image[1:])


def test_views_refuse_left_handed_poses_and_other_types(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
) -> None:
    view: SplattingView[PinholeCameraModel, RotationMatrix] = scene.views[0]
    left_handed = SingleExtrinsic(
        rotation=SingleHandedRotation(
            rotation=view.camera.extrinsic.rotation.rotation, coordinate_handedness=CoordinateHandedness.LEFT
        ),
        translation=view.camera.extrinsic.translation,
    )
    with pytest.raises(ValueError, match="right-handed"):
        replace(view, camera=SingleCameraParameter(intrinsic=view.camera.intrinsic, extrinsic=left_handed))
    with pytest.raises(ValueError, match="uint8"):
        replace(view, image=(view.image / 255.0).astype(np.float32))


def test_initial_points_are_checked(scene: SplattingScene[PinholeCameraModel, RotationMatrix]) -> None:
    positions: Float64Array = np.zeros((4, 3))
    colors: UInt8Array = np.zeros((4, 3), dtype=np.uint8)
    assert len(InitialPoints(positions=positions, colors=colors)) == 4
    with pytest.raises(ValueError, match="must both be"):
        InitialPoints(positions=positions, colors=colors[1:])
    with pytest.raises(ValueError, match="must both be"):
        InitialPoints(positions=positions[:, :2], colors=colors[:, :2])
    with pytest.raises(ValueError, match="uint8"):
        InitialPoints(positions=positions, colors=np.zeros((4, 3)))  # type: ignore[arg-type]
    positions[2, 1] = np.nan
    with pytest.raises(ValueError, match="finite"):
        InitialPoints(positions=positions, colors=colors)
    with pytest.raises(ValueError, match="at least one view"):
        replace(scene, views=())


def test_writing_twice_replaces_the_model(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix], tmp_path: Path
) -> None:
    ColmapFolder(tmp_path).write(scene)
    ColmapFolder(tmp_path).write(replace(scene, views=scene.views[:3]))
    assert len(ColmapFolder(tmp_path).read().views) == 3


@pytest.mark.parametrize("folder", ["sparse", "sparse/0"])
def test_model_of_colmap(folder: str, tmp_path: Path) -> None:
    ColmapModel(tmp_path / folder, tmp_path / "images").write()
    result: SplattingScene[CameraModel, SingleRotation] = ColmapFolder(tmp_path).read()
    assert [view.name for view in result.views] == ["a.png", "b.png"]
    first, second = result.views
    # Half a turn about z, by a quaternion that is not normalized.
    np.testing.assert_allclose(first.camera.extrinsic.rotation_matrix, np.diag([-1.0, -1.0, 1.0]), atol=1e-12)
    np.testing.assert_allclose(second.camera.extrinsic.rotation_matrix, np.eye(3), atol=1e-12)
    np.testing.assert_array_equal(first.camera.extrinsic.translation, [1.0, 2.0, 3.0])
    np.testing.assert_array_equal(second.camera.extrinsic.translation, [4.0, 5.0, 6.0])
    for view in result.views:
        assert pinhole_parameters(view.camera) == pytest.approx((9.0, 9.0, 4.0, 3.0))
        # The images are gray.
        np.testing.assert_array_equal(view.image, np.full((6, 8, 3), 100, dtype=np.uint8))
    np.testing.assert_array_equal(result.points.positions, ColmapModel.POSITIONS)
    np.testing.assert_array_equal(result.points.colors, ColmapModel.COLORS)


def test_reading_refuses_images_of_another_size(tmp_path: Path) -> None:
    ColmapModel(tmp_path / "sparse", tmp_path / "images").write()
    Image.new("RGB", (6, 8)).save(tmp_path / "images" / "b.png")
    with pytest.raises(ValueError, match=r"b\.png.*size of its camera"):
        ColmapFolder(tmp_path).read()


def test_images_up_to_the_largest_side_stay(tmp_path: Path) -> None:
    ColmapModel(tmp_path / "sparse", tmp_path / "images").write()
    folder: ColmapFolder = ColmapFolder(tmp_path)
    assert folder.read(maximum_image_side=8).views[0].image.shape == (6, 8, 3)
    assert folder.read(maximum_image_side=4).views[0].image.shape == (3, 4, 3)
    assert folder.read(maximum_image_side=1).views[0].image.shape == (1, 1, 3)
    with pytest.raises(ValueError, match="maximum_image_side"):
        folder.read(maximum_image_side=0)


def test_scene_refuses_repeated_names_and_too_few_points(
    scene: SplattingScene[PinholeCameraModel, RotationMatrix],
) -> None:
    with pytest.raises(ValueError, match="unique"):
        replace(scene, views=(scene.views[0], scene.views[0]))
    with pytest.raises(ValueError, match="at least 4"):
        InitialPoints(positions=np.zeros((3, 3)), colors=np.zeros((3, 3), dtype=np.uint8))


def test_textured_scene_points_project_into_their_view() -> None:
    scene: SplattingScene[PinholeCameraModel, RotationMatrix] = TexturedScene(
        offset=(100.0, 0.0, 5.0), scale=3.0
    ).build()
    pixels = scene.views[0].camera.project(scene.points.positions[:800]).pixels
    assert pixels.min() > -0.6
    assert np.all(pixels.max(axis=0) < np.array([160.0, 120.0]))
