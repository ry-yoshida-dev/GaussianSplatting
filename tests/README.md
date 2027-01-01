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
| [colmap_model.py](./colmap_model.py) | `ColmapModel`, a model written by hand with keypoints and tracks. |
| [test_commands.py](./test_commands.py) | Arguments of the commands, and of the process of metal-gauss. |
| [test_renderer.py](./test_renderer.py) | Renders of single Gaussians whose look is known. |
| [test_settings.py](./test_settings.py) | Settings, presets and Hydra. |
| [test_training.py](./test_training.py) | Every engine, scored on views it has not seen, and the commands. |
