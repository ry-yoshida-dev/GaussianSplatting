from camera_parameter import CameraModel, ColmapCameraModel, PinholeCameraModel, SingleCameraParameter
from rotation import SingleRotation


def pinhole_parameters[M: CameraModel, R: SingleRotation](
    camera: SingleCameraParameter[M, R],
) -> tuple[float, float, float, float]:
    """
    Focal lengths and principal point of a camera, as every engine and the renderer take them.

    Parameters
    ----------
    camera : SingleCameraParameter
        Right-handed pinhole camera.

    Returns
    -------
    tuple[float, float, float, float]
        ``fx``, ``fy``, ``cx`` and ``cy`` in pixels, from the outer corner of the top-left pixel.

    Raises
    ------
    ValueError
        If the camera has lens distortion, skew, or a left-handed pose.
    """
    if not isinstance(camera.intrinsic.camera_model, PinholeCameraModel):
        raise ValueError(
            "Gaussian Splatting needs pinhole images; undistort them first. "
            + f"got {type(camera.intrinsic.camera_model).__name__}"
        )
    if not camera.extrinsic.is_right_handed:
        raise ValueError("the pose of the camera must be right-handed.")
    fx, fy, cx, cy = camera.intrinsic.to_colmap(ColmapCameraModel.PINHOLE).tolist()
    return fx, fy, cx, cy
