# gaussian_splatting

## Overview

`GaussianTrainer.load` turns `TrainingSettings` into the trainer of an engine, which turns a `SplattingScene` into a `GaussianCloud`. `GaussianRenderer` draws the cloud.

## Components

| Component | Description |
| --------- | ----------- |
| [scene/](./scene/README.md) | What a training starts from: views, cameras and points, in memory or in a COLMAP folder. |
| [training_settings.py](./training_settings.py) | `TrainingSettings`, the engine and its parameters. |
| [presets.py](./presets.py) | `TRAINING_PRESETS`, the packaged presets by name. |
| [backends/](./backends/README.md) | The training engines. |
| [gaussian_cloud.py](./gaussian_cloud.py) | `GaussianCloud`, the trained Gaussians, read from and written to PLY files. |
| [renderer.py](./renderer.py) | `GaussianRenderer`, images of a cloud from any pinhole camera. |
| [config/](./config/README.md) | YAML presets. |
| [cli/](./cli/README.md) | The `splat-train` and `splat-render` commands. |
