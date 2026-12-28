import math

TILE_SIDE: int = 16
"""Pixels along the side of the square tiles msplat divides an image into."""

MINIMUM_TILE_COUNT: int = 400
"""Tiles of an image from which msplat leaves the code path that corrupts gradients."""


def trainable_image_size(width: int, height: int, halving_count: int) -> tuple[int, int]:
    """
    Choose the size to train an image at, near its own, that msplat 1.1.4 computes right gradients for.

    On some GPUs, gradients become NaN along the edges of images whose sides are not multiples of a tile
    (https://github.com/rayanht/msplat/issues/10), and anywhere in images of fewer than 400 tiles
    (https://github.com/rayanht/msplat/issues/11). The size avoids both at every resolution of the training.

    Parameters
    ----------
    width : int
        Width of the image in pixels.
    height : int
        Height of the image in pixels.
    halving_count : int
        How many times the image is halved at the start of the training.

    Returns
    -------
    tuple[int, int]
        Width and height, both multiples of a tile after every halving.
    """
    unit: int = TILE_SIDE * 2**halving_count
    enlargement: float = max(1.0, math.sqrt(MINIMUM_TILE_COUNT * unit**2 / (width * height)))
    columns: float = width * enlargement / unit
    rows: float = height * enlargement / unit
    if round(columns) * round(rows) >= MINIMUM_TILE_COUNT:
        return round(columns) * unit, round(rows) * unit
    return math.ceil(columns) * unit, math.ceil(rows) * unit
