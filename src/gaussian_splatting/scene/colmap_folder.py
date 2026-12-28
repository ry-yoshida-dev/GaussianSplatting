import struct
from dataclasses import dataclass
from pathlib import Path
from typing import BinaryIO, ClassVar

import numpy as np
from array_type import Float64Array, UInt8Array
from camera_parameter import (
    CameraModel,
    ColmapCameraModel,
    CoordinateHandedness,
    SingleCameraParameter,
    SingleExtrinsic,
    SingleIntrinsic,
)
from handedness_rotation import SingleHandedRotation
from PIL import Image
from rotation import Quaternion, QuaternionFormat, SingleRotation

from .initial_points import InitialPoints
from .pinhole_parameters import pinhole_parameters
from .scene import SplattingScene
from .view import SplattingView


@dataclass(frozen=True)
class ColmapFolder:
    """
    A scene on disk as COLMAP lays it out: ``images/`` and the binary model in ``sparse/0/``.

    Attributes
    ----------
    path : Path
        Folder holding ``images`` and ``sparse``, such as the output of ``colmap image_undistorter``.
    """

    _CAMERA: ClassVar[struct.Struct] = struct.Struct("<iiQQ")
    _IMAGE: ClassVar[struct.Struct] = struct.Struct("<i7di")
    _POINT: ClassVar[struct.Struct] = struct.Struct("<Q3d3BdQ")
    _KEYPOINT_SIZE: ClassVar[int] = 24
    _TRACK_ELEMENT_SIZE: ClassVar[int] = 8

    path: Path

    @property
    def image_directory(self) -> Path:
        """Folder of the photographs."""
        return self.path / "images"

    @property
    def model_directory(self) -> Path:
        """Folder of ``cameras.bin``, ``images.bin`` and ``points3D.bin``: ``sparse/0``, or ``sparse`` without it."""
        numbered: Path = self.path / "sparse" / "0"
        return self.path / "sparse" if (self.path / "sparse" / "cameras.bin").is_file() else numbered

    def read(self, *, maximum_image_side: int | None = None) -> SplattingScene[CameraModel, SingleRotation]:
        """
        Read the images, cameras and points.

        Parameters
        ----------
        maximum_image_side : int | None
            Length in pixels larger images are reduced to on their longer side, with their cameras; None keeps every
            size.

        Raises
        ------
        FileNotFoundError
            If an image or a file of the model is missing.
        ValueError
            If the limit is not positive, a camera has lens distortion, or an image has another size than its camera.
        """
        if maximum_image_side is not None and maximum_image_side <= 0:
            raise ValueError(f"maximum_image_side must be positive. got {maximum_image_side}")
        views: list[SplattingView[CameraModel, SingleRotation]] = []
        for name, camera in self.read_cameras().items():
            with Image.open(self.image_directory / name) as file:
                # COLMAP reads the stored pixels too, whatever orientation the Exif data asks for.
                image: Image.Image = file.convert("RGB")
            if image.size != tuple(camera.intrinsic.image_size.tolist()):
                raise ValueError(f"{name}: {image.size} is not the size of its camera, {camera.intrinsic.image_size}.")
            if maximum_image_side is not None and max(image.size) > maximum_image_side:
                ratio: float = maximum_image_side / max(image.size)
                size: tuple[int, int] = (max(1, round(image.width * ratio)), max(1, round(image.height * ratio)))
                image = image.resize(size, Image.Resampling.LANCZOS)
                camera = camera.resize(size)
            views.append(SplattingView(name=name, image=np.array(image, dtype=np.uint8), camera=camera))
        return SplattingScene(views=tuple(views), points=self._read_points())

    def read_cameras(self) -> dict[str, SingleCameraParameter[CameraModel, SingleRotation]]:
        """
        Read the cameras alone.

        Returns
        -------
        dict[str, SingleCameraParameter]
            Camera of every image, by image name in alphabetical order.

        Raises
        ------
        FileNotFoundError
            If a file of the model is missing.
        """
        intrinsics: dict[int, SingleIntrinsic[CameraModel]] = {}
        with (self.model_directory / "cameras.bin").open("rb") as file:
            for _ in range(self._read_count(file)):
                camera_id, model_id, width, height = self._CAMERA.unpack(file.read(self._CAMERA.size))
                model: ColmapCameraModel = ColmapCameraModel.from_model_id(model_id)
                parameters: Float64Array = np.frombuffer(file.read(8 * len(model.parameter_names)), dtype="<f8")
                intrinsics[camera_id] = SingleIntrinsic.from_colmap(model, parameters, (width, height))
        cameras: dict[str, SingleCameraParameter[CameraModel, SingleRotation]] = {}
        with (self.model_directory / "images.bin").open("rb") as file:
            for _ in range(self._read_count(file)):
                _, qw, qx, qy, qz, tx, ty, tz, camera_id = self._IMAGE.unpack(file.read(self._IMAGE.size))
                name: str = b"".join(iter(lambda: file.read(1), b"\0")).decode("utf-8")
                file.seek(self._KEYPOINT_SIZE * self._read_count(file), 1)
                cameras[name] = SingleCameraParameter(
                    intrinsic=intrinsics[camera_id],
                    extrinsic=SingleExtrinsic(
                        rotation=SingleHandedRotation(
                            rotation=Quaternion.from_unnormalized_components(
                                np.array([qw, qx, qy, qz]), format=QuaternionFormat.WXYZ
                            ),
                            coordinate_handedness=CoordinateHandedness.RIGHT,
                        ),
                        translation=np.array([tx, ty, tz]),
                    ),
                )
        return dict(sorted(cameras.items()))

    def write[M: CameraModel, R: SingleRotation](self, scene: SplattingScene[M, R]) -> None:
        """
        Write a scene, its images as PNG files without loss.

        Parameters
        ----------
        scene : SplattingScene
            Scene to write. ``.png`` is added to the names of images that do not end in it.
        """
        model_directory: Path = self.path / "sparse" / "0"
        model_directory.mkdir(parents=True, exist_ok=True)
        with (
            (model_directory / "cameras.bin").open("wb") as cameras_file,
            (model_directory / "images.bin").open("wb") as images_file,
        ):
            cameras_file.write(struct.pack("<Q", len(scene.views)))
            images_file.write(struct.pack("<Q", len(scene.views)))
            for index, view in enumerate(scene.views, start=1):
                width, height = view.camera.intrinsic.image_size.tolist()
                cameras_file.write(
                    struct.pack(
                        "<iiQQ4d",
                        index,
                        ColmapCameraModel.PINHOLE.model_id,
                        width,
                        height,
                        *pinhole_parameters(view.camera),
                    )
                )
                rotation: Quaternion = Quaternion.from_rotation(view.camera.extrinsic.rotation.rotation).with_format(
                    QuaternionFormat.WXYZ
                )
                name: str = view.name if view.name.endswith(".png") else f"{view.name}.png"
                images_file.write(
                    self._IMAGE.pack(index, *rotation.value, *view.camera.extrinsic.translation, index)
                    + name.encode("utf-8")
                    + b"\0"
                    + struct.pack("<Q", 0)
                )
                image_path: Path = self.image_directory / name
                image_path.parent.mkdir(parents=True, exist_ok=True)
                Image.fromarray(view.image).save(image_path, compress_level=1)
        self._write_points(model_directory / "points3D.bin", scene.points)

    def _read_points(self) -> InitialPoints:
        positions: list[tuple[float, ...]] = []
        colors: list[tuple[int, ...]] = []
        with (self.model_directory / "points3D.bin").open("rb") as file:
            for _ in range(self._read_count(file)):
                _, x, y, z, red, green, blue, _, track_length = self._POINT.unpack(file.read(self._POINT.size))
                file.seek(self._TRACK_ELEMENT_SIZE * track_length, 1)
                positions.append((x, y, z))
                colors.append((red, green, blue))
        position_array: Float64Array = np.array(positions, dtype=np.float64).reshape(-1, 3)
        color_array: UInt8Array = np.array(colors, dtype=np.uint8).reshape(-1, 3)
        return InitialPoints(positions=position_array, colors=color_array)

    @staticmethod
    def _write_points(path: Path, points: InitialPoints) -> None:
        records = np.zeros(
            len(points),
            dtype=[("id", "<u8"), ("position", "<f8", 3), ("color", "u1", 3), ("error", "<f8"), ("track", "<u8")],
        )
        records["id"] = np.arange(1, len(points) + 1)
        records["position"] = points.positions
        records["color"] = points.colors
        path.write_bytes(struct.pack("<Q", len(points)) + records.tobytes())

    @staticmethod
    def _read_count(file: BinaryIO) -> int:
        return int.from_bytes(file.read(8), "little")
