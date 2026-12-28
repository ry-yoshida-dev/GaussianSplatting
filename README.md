# GaussianSplatting

## Overview

`gaussian_splatting` trains 3D Gaussian Splatting on Apple Silicon and renders the result. Photographs with known cameras go in, and a cloud of 3D Gaussians that reproduces them from any viewpoint comes out, also as a PLY file most viewers open.

The training engines are interchangeable. All of them take the same scene and return the same `GaussianCloud`, and one renderer draws the clouds of all, so their results can be compared directly.

| `backend` | Engine | Number of Gaussians | Runs in |
| --------- | ------ | ------------------- | ------- |
| `msplat` | [msplat](https://github.com/rayanht/msplat) (Apache-2.0) | Grows by gradient thresholds, as in the original 3DGS | Metal |
| `metal_gauss` | [metal-gauss](https://github.com/nandometzger/metal-gauss) (MIT) | Up to a limit, moved to where they are needed, as in 3DGS-MCMC | PyTorch with Metal kernels |

Scenes may be of any size and in any coordinates, map coordinates included: each is centered and scaled for the engine, and the Gaussians are put back into its world frame.

Details are in [src/gaussian_splatting/](./src/gaussian_splatting/README.md).

## Installation

It needs an Apple Silicon Mac with macOS 14 or later, Python 3.12 or 3.13, and the Command Line Tools of Xcode (`xcode-select --install`), which compile the renderer on its first use.

```bash
uv pip install gaussian-splatting --extra-index-url https://ry-yoshida-dev.github.io/python-index/simple/
```

Use `uv`, not `pip`, which can take packages of the same names from PyPI.

## Usage

Train on the undistorted images and model of COLMAP (`images/` and `sparse/0/`), and render the result from its cameras:

```bash
splat-train scene/ --preset metal_gauss/fast --output scene.ply
splat-render scene.ply scene/ --output-directory renders
```

`--list-presets` shows the presets, and `--config` takes an edited copy of one. The same in Python:

```python
from pathlib import Path

from gaussian_splatting import TRAINING_PRESETS, ColmapFolder, GaussianRenderer, GaussianTrainer

scene = ColmapFolder(Path("scene")).read(maximum_image_side=1600)
cloud = GaussianTrainer.load(TRAINING_PRESETS.load("metal_gauss/standard")).train(scene)
cloud.write_ply(Path("scene.ply"))
image = GaussianRenderer(cloud).render(scene.views[0].camera)  # (H, W, 3), float32 in [0, 1]
```

A scene can also be built from arrays, with the cameras of [CameraParameter](https://github.com/ry-yoshida-dev/CameraParameter):

```python
from gaussian_splatting import InitialPoints, SplattingScene, SplattingView

scene = SplattingScene(
    # images: (H, W, 3) uint8 RGB without lens distortion; cameras: SingleCameraParameter
    views=tuple(SplattingView(name=name, image=image, camera=camera) for name, image, camera in photographs),
    points=InitialPoints(positions=positions, colors=colors),  # (P, 3) float64 and uint8
)
```
