from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from camera_parameter import (
    CameraModel,
    PinholeCameraModel,
    RadialTangentialCameraModel,
    SingleCameraParameter,
    SingleIntrinsic,
)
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
