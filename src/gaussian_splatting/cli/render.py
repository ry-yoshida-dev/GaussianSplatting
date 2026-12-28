import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from camera_parameter import CameraModel, SingleCameraParameter
from PIL import Image
from rotation import SingleRotation

from ..gaussian_cloud import GaussianCloud
from ..renderer import GaussianRenderer
from ..scene import ColmapFolder


class RenderCommand:
    """
    Command line rendering a PLY file of Gaussians from every camera of a COLMAP folder, one PNG file per camera.

    Installed as the ``splat-render`` script.
    """

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Parse the arguments and write the images.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing file.
        """
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="splat-render", description="Render 3D Gaussians from the cameras of a COLMAP model."
        )
        parser.add_argument("gaussians", type=Path, help="PLY file")
        parser.add_argument("scene", type=Path, help="folder holding sparse/0/")
        parser.add_argument("--output-directory", type=Path, required=True, help="folder receiving <image name>.png")
        namespace: argparse.Namespace = parser.parse_args(sys.argv[1:] if arguments is None else arguments)
        try:
            renderer: GaussianRenderer = GaussianRenderer(GaussianCloud.read_ply(namespace.gaussians))
            cameras: dict[str, SingleCameraParameter[CameraModel, SingleRotation]] = ColmapFolder(
                namespace.scene
            ).read_cameras()
        except (OSError, ValueError) as error:
            parser.error(str(error))
        for name, camera in cameras.items():
            destination: Path = namespace.output_directory / f"{name.removesuffix('.png')}.png"
            destination.parent.mkdir(parents=True, exist_ok=True)
            image = np.round(renderer.render(camera) * 255.0).astype(np.uint8)
            Image.fromarray(image).save(destination)
            print(destination)
