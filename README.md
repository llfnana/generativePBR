# Generative Detail Enhancement Reproduction

This is an engineering reproduction scaffold for the pipeline discussed in **Generative Detail Enhancement for Physically Based Materials**:

1. Blender multi-view G-buffer rendering.
2. Structure-preserving diffusion enhancement with SD1.5 + ControlNet Tile + ControlNet Normal.
3. Optional UV-space correlated initial noise.
4. Optional geometry-based self-attention bias hook.
5. nvdiffrast inverse rendering to recover PBR texture maps.

The code is designed for Windows/Linux with NVIDIA CUDA. Blender is used only for deterministic buffer generation. Diffusion and inverse rendering run in Python.

## Quick start

```powershell
conda create -n gendetail python=3.10 -y
conda activate gendetail
pip install -r requirements.txt
# Install PyTorch CUDA from https://pytorch.org/get-started/locally/
# Install nvdiffrast:
# pip install git+https://github.com/NVlabs/nvdiffrast.git
```

## Pipeline

### 1. Render buffers in Blender

```powershell
blender --background --python scripts/blender_render_buffers.py -- --config configs/default.yaml
```

### 2. Build multi-view grids

```powershell
python scripts/build_grids.py --config configs/default.yaml
```

### 3. Run diffusion baseline or UV-noise version

```powershell
python scripts/run_diffusion.py --config configs/default.yaml --mode baseline
python scripts/run_diffusion.py --config configs/default.yaml --mode uvnoise
```

### 4. Split enhanced grid back into views

```powershell
python scripts/split_grid.py --config configs/default.yaml --image outputs/diffusion/enhanced_grid.png
```

### 5. Run inverse rendering with nvdiffrast

```powershell
python scripts/run_inverse_render.py --config configs/default.yaml
```

## Notes

- First validate with 4 views before using 9/16 views.
- UV-correlated noise replaces only the initial random noise in img2img.
- Geometry attention bias requires multi-view grid mode; self-attention does not cross batch boundaries.
- The dense attention bias implementation is for validation only. For 16 views, port it to FlexAttention or a sparse score modifier.
