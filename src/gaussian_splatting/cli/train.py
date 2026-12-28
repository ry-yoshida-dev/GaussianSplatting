import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from camera_parameter import CameraModel
from rotation import SingleRotation

from ..backends import GaussianTrainer
from ..gaussian_cloud import GaussianCloud
from ..presets import TRAINING_PRESETS
from ..scene import ColmapFolder, SplattingScene


class TrainCommand:
    """
    Command line training Gaussians on a COLMAP folder and writing them as a PLY file.

    Settings come from a packaged preset (``--preset msplat/fast``) or a YAML file in the preset format (``--config``).
    Invalid arguments are reported before the training starts.

    Installed as the ``splat-train`` script.
    """

    @classmethod
    def main(cls, arguments: Sequence[str] | None = None) -> None:
        """
        Parse the arguments, train, and write the result.

        Parameters
        ----------
        arguments : Sequence[str] | None
            Command-line arguments without the program name; ``None`` reads ``sys.argv``.

        Raises
        ------
        SystemExit
            If the arguments are invalid, e.g. a missing folder, an unknown preset or invalid settings.
        """
        parser: argparse.ArgumentParser = cls._parser()
        namespace: argparse.Namespace = parser.parse_args(sys.argv[1:] if arguments is None else arguments)
        if namespace.list_presets:
            print("\n".join(TRAINING_PRESETS.names()))
            return
        if namespace.scene is None or namespace.output is None:
            parser.error("the scene and --output are required.")
        try:
            trainer: GaussianTrainer = GaussianTrainer.load(
                TRAINING_PRESETS.load(namespace.preset)
                if namespace.config is None
                else TRAINING_PRESETS.load_file(namespace.config)
            )
            scene: SplattingScene[CameraModel, SingleRotation] = ColmapFolder(namespace.scene).read(
                maximum_image_side=namespace.maximum_image_side
            )
        except (OSError, KeyError, TypeError, ValueError) as error:
            parser.error(str(error))
        cloud: GaussianCloud = trainer.train(scene)
        cloud.write_ply(namespace.output)
        print(f"{len(cloud)} Gaussians from {len(scene.views)} views: {namespace.output}")

    @staticmethod
    def _parser() -> argparse.ArgumentParser:
        parser: argparse.ArgumentParser = argparse.ArgumentParser(
            prog="splat-train", description="Train 3D Gaussians on the undistorted images and model of COLMAP."
        )
        parser.add_argument("scene", type=Path, nargs="?", help="folder holding images/ and sparse/0/")
        parser.add_argument("--output", type=Path, help="PLY file to write")
        source = parser.add_mutually_exclusive_group()
        source.add_argument("--preset", default="metal_gauss/fast", help="packaged preset (default: %(default)s)")
        source.add_argument("--config", type=Path, help="YAML file in the preset format")
        parser.add_argument(
            "--maximum-image-side",
            type=int,
            default=1600,
            help="pixels larger images are reduced to on their longer side (default: %(default)s)",
        )
        parser.add_argument("--list-presets", action="store_true", help="print the packaged presets and exit")
        return parser
