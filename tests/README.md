# tests

## Overview

Tests on a small ray-traced scene, whose cameras and surfaces are known. Those that train and render are skipped without an Apple GPU.

## Components

| Component | Description |
| --------- | ----------- |
| [textured_scene.py](./textured_scene.py) | `TexturedScene`, the ray-traced scene. |
| [conftest.py](./conftest.py) | The scene as a fixture. |
| [test_scene.py](./test_scene.py) | Scenes and COLMAP folders. |
| [test_gaussian_cloud.py](./test_gaussian_cloud.py) | Clouds, PLY files and the normalization of scenes. |
| [test_settings.py](./test_settings.py) | Settings, presets and Hydra. |
| [test_training.py](./test_training.py) | Every engine, scored on views it has not seen, and the commands. |
