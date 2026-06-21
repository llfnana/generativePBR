# Implementation Notes

## What is implemented

- Blender deterministic multi-view buffer renderer.
- Multi-view grid builder and splitter.
- Diffusers ControlNet img2img baseline.
- UV-space correlated initial noise, including supersampled UV projection.
- Diffusers self-attention bias hook with dense-bias validation implementation.
- nvdiffrast inverse rendering for albedo/roughness/height optimization.

## Known limitations

- The dense attention bias path is for 4-view/low-token validation only. Use FlexAttention or sparse score modification for 16 views.
- The nvdiffrast renderer uses a simplified PBR shader. It is intentionally stable for texture optimization, not a path-traced reference.
- Blender UV material assumes the active UV layer is named `UVMap`. If your asset uses another UV layer name, rename it or update the script.
- Direct normal optimization is not enabled by default; height optimization is used as a more stable proxy.
- `world_pos.exr` output from Blender uses emission color. EXR output is required; do not use PNG for world position or UV.

## Validation order

1. Verify Blender UV, normal, mask, and world position buffers visually.
2. Run diffusion baseline without UV noise.
3. Run UV noise version and compare cross-view detail stability.
4. Only then enable geometry attention bias.
5. Run inverse rendering with 100 iterations first before a full run.
