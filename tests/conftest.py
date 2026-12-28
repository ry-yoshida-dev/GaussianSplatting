import pytest
from camera_parameter import PinholeCameraModel
from rotation import RotationMatrix
from textured_scene import TexturedScene

from gaussian_splatting import SplattingScene


@pytest.fixture(scope="session")
def scene() -> SplattingScene[PinholeCameraModel, RotationMatrix]:
    return TexturedScene().build()
