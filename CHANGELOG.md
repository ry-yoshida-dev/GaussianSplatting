# Changelog

All notable changes are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions follow
[Semantic Versioning](https://semver.org/); before 1.0.0, a minor version may break
the API.

## [Unreleased]

### Added

- `SplattingView.resize`, which resizes an image together with its camera.

### Fixed

- msplat no longer returns broken Gaussians on some GPUs for images that are small, or small once halved, or whose sides
  are not multiples of 16. Images are resized for it to sizes without
  [its](https://github.com/rayanht/msplat/issues/10) [bugs](https://github.com/rayanht/msplat/issues/11), so small ones
  train slower.

## [0.1.0] - 2026-12-28

First release: training with msplat or metal-gauss, rendering, COLMAP folders and PLY files.
