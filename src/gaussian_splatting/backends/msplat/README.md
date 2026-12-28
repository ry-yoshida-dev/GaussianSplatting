# msplat

## Overview

Training with msplat, whose whole training runs in Metal. Images are resized a little, and small ones enlarged, to sizes msplat computes right gradients for on every GPU.

## Components

| Component | Description |
| --------- | ----------- |
| [trainer.py](./trainer.py) | `MsplatTrainer`, which runs the engine. |
| [image_size.py](./image_size.py) | `trainable_image_size`, the size an image is trained at. |
| [parameters.py](./parameters.py) | `MsplatParameters`, the parameters of the engine. |
