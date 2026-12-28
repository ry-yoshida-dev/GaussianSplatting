# backends

## Overview

The engines `TrainingSettings` chooses from with `backend`, one folder per engine.

## Components

| Component | Description |
| --------- | ----------- |
| [backend.py](./backend.py) | `TrainingBackend`, the engines to choose from, each with its trainer. |
| [trainer.py](./trainer.py) | `GaussianTrainer`, the steps every engine shares: handing over the scene and taking back the Gaussians. |
| [scene_normalization.py](./scene_normalization.py) | `SceneNormalization`, the centered and scaled frame every engine trains in. |
| [msplat/](./msplat/README.md) | msplat. |
| [metal_gauss/](./metal_gauss/README.md) | metal-gauss. |
