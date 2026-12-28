# config

## Overview

YAML presets, loaded with `TRAINING_PRESETS.load("msplat/fast")`, `splat-train --preset msplat/fast`, or `config@_global_: msplat/fast` in the defaults list of a Hydra config whose `hydra.searchpath` holds `pkg://gaussian_splatting`. The folders mirror `backend`. Every parameter is written out, so a Hydra override of any needs no `+`.

## Components

| Component | Presets |
| --------- | ------- |
| [msplat/](./msplat) | `fast` (2,000 steps), `standard` (7,000), `fine` (30,000) |
| [metal_gauss/](./metal_gauss) | `fast` (2,000 steps), `standard` (7,000), `fine` (30,000) |

## Examples

```yaml
training:
  backend: metal_gauss
  parameters:
    step_count: 7000
    maximum_gaussian_count: 500000
    halving_count: 2
    is_smoothing_filtered: false
    seed: 0
```
