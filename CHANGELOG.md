# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
While the project is pre-1.0, breaking changes bump the minor version.

## [Unreleased]

### Added

- Experimental `chunkAtlas` option: each source's chunks live in slots of a few large textures (pages of at most 512 MB) per level of detail instead of one texture per chunk. Volumes then draw up to 8 channels in one pass.
- `chunking` option and `ChunkSource.chunking` override (`ChunkingOptions` with `minEdge` and `maxEdge`): shape Idetik chunks by merging small source chunks or splitting large ones. Chunks are assembled on the GPU from boxes of cached source chunks without CPU copies. Defaults to the source chunks.
- `chunkCacheMB` option (default `512`): CPU memory for decoded source chunks, shared by all sources. Chunks evicted from the GPU, or shown again after their layer is removed, reload without fetching or decoding.
- `MemoryStats.chunkCacheBytes` and `MemoryStats.chunkCacheCount`.

### Changed

- Channels and timepoints stored in the same source chunk are fetched and decoded once instead of once each.
- Chunks load in spatial order with all channels of a region together, instead of one channel at a time.
- `maxConcurrentRequests` now caps source chunk requests across all sources, rather than chunks being loaded.

### Fixed

- Each decode worker opens an array once, instead of once per request that arrives while it is opening.
- **Breaking:** `maxGpuUploadsPerUpdate` is replaced by `gpuUploadBudgetMs` (default `4`), a per-frame time budget for GPU texture uploads. Small chunks are no longer limited to a few per frame. Pass `Infinity` to upload chunks as soon as they load.

## [0.55.0] - 2026-12-16

### Added

- `ChannelProps.colorMap` which colors a channel by intensity using `ColorMapPreset` instead of `color`.
- `ChannelProps.emission` which multiplies a channel's brightness. Values above `1` require HDR rendering.
- `rendererSettings` option with `enableHDR` (default `false`) and `exposure` (default `1`).
- `rendererSettings.bloom`, which adds a glow around the brightest parts of the image with adjustable intensity, threshold and radius. Off by default and requires HDR rendering.

### Changed

- `multiply` and `subtractive` blending now preserve destination alpha.
- Input colors are treated as sRGB and decoded in shaders. Layers are blended in linear space before the result is converted back to sRGB for display.
- Meshes are lit by a headlight that follows the camera, shining from over the viewer's right shoulder, and are lit on whichever side faces the viewer.
- Chunk descriptors are created on demand and dropped when no longer needed, instead of being allocated for the whole image up front. This reduces memory use for large images.
- Faster chunk queue updates when many chunks are pending, which removes lag during camera interaction while prefetching.

### Fixed

- Alpha accumulation for `normal` and `additive` blending.
- Transparency when blending is disabled and when drawing wireframe overlays.
- Volume rendering with an orthographic camera. Rays now start on the near plane and run parallel to the view direction.

## [0.54.0] - 2026-11-10

### Added

- `autoDraw` option (default `true`). When `false`, the frame loop keeps running but draws only on `requestRender()`.
- `isSettled` getter and `settled()` promise, which report when no layers are loading, no chunks are queued, in flight or awaiting upload, and no camera controls are moving.
- `captureFrameBlob({ type, quality })`, which draws and encodes the canvas in the same frame and resolves with a `Blob`.
- `QueueStats.awaitingUpload`.

### Changed

- `maxGpuUploadsPerUpdate` is now a total across all sources rather than per source, and chunks are uploaded in priority order across sources.
- Chunks larger than the memory limit are never requested; the chunk manager warns once when this happens.
- Resizing no longer draws synchronously from the resize observer. The new size is applied on the next frame, so there are still no blank frames.
- `stop()` followed by `start()` now works.

## [0.53.0] - 2026-10-29

### Changed

- Package renamed from `@idetik/core` to `idetik`.
- Releases are now cut by pushing a version tag instead of by semantic-release. Prerelease tags such as `v0.53.0-rc.1` publish under the `next` dist-tag and leave `latest` untouched.
- Updated zod to 4.x, vite to 6.4.5, and vitest to 4.1.12.
- Repository moved to the Biohub GitHub organization.

[Unreleased]: https://github.com/Biohub/idetik/compare/v0.55.0...HEAD
[0.55.0]: https://github.com/Biohub/idetik/compare/v0.54.0...v0.55.0
[0.54.0]: https://github.com/Biohub/idetik/compare/v0.53.0...v0.54.0
[0.53.0]: https://github.com/Biohub/idetik/compare/v0.52.0...v0.53.0
