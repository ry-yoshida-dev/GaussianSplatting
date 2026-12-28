# scene

## Overview

The input of a training, the same for every engine.

## Components

| Component | Description |
| --------- | ----------- |
| [scene.py](./scene.py) | `SplattingScene`, views and points in one world frame. |
| [view.py](./view.py) | `SplattingView`, one photograph with its camera. |
| [initial_points.py](./initial_points.py) | `InitialPoints`, colored points the first Gaussians are placed on. |
| [colmap_folder.py](./colmap_folder.py) | `ColmapFolder`, which reads and writes a scene as COLMAP lays it out. |
| [pinhole_parameters.py](./pinhole_parameters.py) | `pinhole_parameters`, the four intrinsics engines take, refusing any other camera. |
