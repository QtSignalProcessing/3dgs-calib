# 3DGS-Calib: LiDAR-Camera Extrinsic Calibration via 3D Gaussian Splatting

An unofficial PyTorch reimplementation of 3DGS-Calib (https://arxiv.org/pdf/2403.11577, no official code released).

LiDAR-camera extrinsic calibration using 3D Gaussian Splatting. LiDAR point 
cloud positions serve as fixed Gaussian means; a hash-grid MLP predicts 
per-Gaussian appearance, opacity, and scale. Camera-to-LiDAR extrinsics are 
jointly optimized via photometric loss between rendered and real images.

Evaluated on KITTI-360. Our reproduction achieves 0.606° / 10.4 cm (rotation / 
translation error), consistent with the paper's reported 0.45° / 9.6 cm.
No official implementation was available; this repo was built from scratch 
based on the paper alone.

### LiDAR projection comparison

LiDAR points projected onto camera image (color = depth: red=near, blue=far).
Left: perturbed calibration (+3°/15 cm) — points misaligned with scene geometry.
Right: optimized calibration (0.281°/4.2 cm residual) — points snap onto road and vehicles.

![LiDAR projection comparison](assets/lidar_projection_straight.jpg)

## Method Overview

### Problem Definition

Multi-modal spatio-temporal calibration: given LiDAR and multi-camera data, jointly solve for each camera's:

- **Spatial extrinsic** $T^i_L$: rotation + translation of the camera relative to the LiDAR
- **Temporal offset** $\delta_i$: timestamp difference between camera and LiDAR (sub-millisecond)

### Core Innovation: 3DGS Instead of NeRF

Prior work (MOISST) uses an implicit neural radiance field to reconstruct the scene, then optimizes calibration via rendering consistency — training takes 5000+ seconds. This paper uses **3D Gaussian Splatting** as the scene representation, achieving ~10× faster training with higher accuracy.

### Full Pipeline

```
LiDAR point cloud (positions fixed — no gradient)
        │
   Progressive voxelization  (10 cm → 5 cm → 2 cm)
        │
  Instant-NGP multi-resolution hash grid  ← learnable
        │
     Shared MLP + four output heads
  ┌────┬──────┬──────┬──────────┐
  color  opacity  scale  rotation quat
        │
  Differentiable Gaussian rasterization (gsplat)
        │
     Rendered image
        │
  vs. real image → loss
        │
  Gradients flow back to: NGP weights + calibration params (extrinsics + temporal offset)
```

### Camera Pose Computation

$$T^{n_i}_\text{cam} = \underbrace{T_L(t^{n_i} + \delta_i)}_{\text{LiDAR trajectory interpolation (SLERP)}} \circ \underbrace{T^i_L}_{\text{spatial extrinsic (optimized)}}$$

Rotation is interpolated with **SLERP** (spherical linear interpolation); translation uses linear interpolation.

### Loss Function

$$\mathcal{L} = \underbrace{(1-0.2)\,\mathcal{L}_1 + 0.2\,\mathcal{L}_\text{D-SSIM}}_{\text{photometric loss}} + 0.001\underbrace{\sum_m \|s_m - \bar{s}\|_1}_{\text{scale regularization}}$$

Scale regularization discourages highly anisotropic Gaussians (needle-like or flat ellipsoids), improving rendering quality.

### Key Differences from Standard 3DGS

| | Standard 3DGS | 3DGS-Calib |
|---|---|---|
| Gaussian positions | Learned from random init | **Fixed** at LiDAR point cloud positions |
| Parameter prediction | Each Gaussian stores its own params | **NGP hash grid + MLP** predicts params from 3D position |
| Color representation | View-dependent spherical harmonics | **View-independent RGB** (SH degree 0) |
| Densification | Adaptive point splitting/pruning | **Disabled** (prevents overfitting to wrong pose) |

Colors must be view-independent: if view-dependent colors are allowed, the model compensates for wrong camera poses by changing color appearance, preventing calibration from converging to the true value.

### Convergence Basin

The method converges reliably from initial errors of ~1-2° / 5-10 cm. For larger perturbations (>2°/10 cm), the hash-grid MLP memorizes scene appearance at the wrong camera pose during the warmup phase, creating a stable local minimum that calibration gradients cannot escape. Plan initialization within the convergence basin (e.g., from factory calibration or hand-eye calibration).

---

## Camera Coordinate Conventions

- `cam_to_lidar_init[i]` = T_velo_from_cam_i (camera frame → velodyne frame)
- `lidar_poses[t]` = T_world_from_velo at timestep t
- Camera-to-world = T_world_from_velo × T_velo_from_cam

KITTI-360 cameras:
- **cam00** (index 0): front-left perspective, 1408×376, pinhole rectified
- **cam01** (index 1): front-right perspective, 1408×376, pinhole rectified
- **cam02** (index 2): left fisheye, MEI model → undistorted to 700×700
- **cam03** (index 3): right fisheye, MEI model → undistorted to 700×700

With `image_crop_top: 0.5`, only the lower half of perspective images is used.

---

## Results (KITTI-360, cam00)

| Sequence | Δrot (ours) | Δtrans (ours) | Paper |
|---|---|---|---|
| Seq0009 straight | 0.54° | 7.3 cm | — |
| Seq0009 turn     | 0.54° | 13.4 cm | — |
| Seq0010 zigzag   | 0.74° | 10.5 cm | — |
| **Average**      | **0.61°** | **10.4 cm** | **0.45° / 9.6 cm** |

Evaluation: 5 seeds × 3 sequences, 1°/5 cm initial perturbation, cam00 only.
Paper result: 10 seeds × 3 sequences, Table I.

**Convergence note**: The method reliably converges from initial errors of ~1°/5 cm.
For larger perturbations (>2°/10 cm), an appearance-pose ambiguity in the hash-grid
MLP prevents reliable convergence. Plan initialization within the convergence basin
(e.g., from factory calibration or hand-eye calibration).

---

## Requirements

```
Python >= 3.9
CUDA GPU with >= 8 GB VRAM
```

Install dependencies:

```bash
pip install -r requirements.txt
```

Key packages:
- `gsplat>=1.0.0` — differentiable Gaussian rasterizer
- `pytorch-msssim` — D-SSIM loss
- `open3d` (optional, for LiDAR visualization)

---

## Dataset: KITTI-360

### Download

KITTI-360 requires free registration at:
https://www.cvlibs.net/datasets/kitti-360/user_login.php

Run the download helper to see the required files and verify your layout:

```bash
bash download_kitti360.sh ./data/kitti360
```

The script will list the exact files to download from the KITTI-360 website (~25 GB total):
- `calibration.zip`
- `data_2d_raw_0009.zip`, `data_2d_raw_0010.zip` (perspective images)
- `data_3d_velodyne_0009.zip`, `data_3d_velodyne_0010.zip` (LiDAR scans)
- `data_poses_0009.zip`, `data_poses_0010.zip` (vehicle poses)

### Expected layout

```
data/kitti360/
├── calibration/
│   ├── perspective.txt
│   ├── calib_cam_to_velo.txt
│   ├── calib_cam_to_pose.txt
│   ├── image_02.yaml
│   └── image_03.yaml
├── 2013_05_28_drive_0009_sync/
│   └── poses.txt
├── 2013_05_28_drive_0010_sync/
│   └── poses.txt
├── data_2d_raw/
│   ├── 2013_05_28_drive_0009_sync/image_00/data_rect/*.png
│   └── 2013_05_28_drive_0010_sync/image_00/data_rect/*.png
└── data_3d_raw/
    ├── 2013_05_28_drive_0009_sync/velodyne_points/data/*.bin
    └── 2013_05_28_drive_0010_sync/velodyne_points/data/*.bin
```

---

## Quick Start

### 1. Edit config to point at your data

Open a config file and set `data_root`:

```yaml
# configs/kitti360_seq0009_straight.yaml
data:
  data_root: "./data/kitti360"   # ← set this
```

Or create a symlink:

```bash
ln -s /path/to/your/kitti360 ./data/kitti360
```

### 2. Run training with perturbation

```bash
./run.sh --config configs/kitti360_seq0009_straight.yaml --perturb --seed 42
```

The `--perturb` flag adds random noise to the initial calibration (default: 1°/5 cm).
The script activates the Python environment, sets CUDA memory flags, and calls `train.py`.

Training takes ~5 minutes on an RTX 3090. At the end it prints:

```
=== Final Calibration Parameters ===
  cam0: Δrot=0.542°  Δtrans=8.3cm  Δt=0.0000frames
```

### 3. Visualize results

```bash
python visualize.py \
    --config configs/kitti360_seq0009_straight.yaml \
    --ckpt output/kitti360_seq0009_straight/ckpt_final.pt
```

This renders several frames and saves side-by-side comparisons (GT | rendered | diff) to
`output/kitti360_seq0009_straight/vis/`.

```bash
# Render all frames + show LiDAR point cloud
python visualize.py \
    --config configs/kitti360_seq0009_straight.yaml \
    --ckpt output/kitti360_seq0009_straight/ckpt_final.pt \
    --render_all --show_lidar
```

### 4. Reproduce the paper evaluation (3 × 5 seeds)

```bash
./run_eval.sh
```

Runs all 15 experiments sequentially (one at a time to avoid GPU OOM). Results are saved
to `output/eval_results.txt`. Expected runtime: ~75 minutes on an RTX 3090.

---

## Configuration

All training parameters are in the YAML config file. Key options:

| Parameter | Default | Description |
|---|---|---|
| `cameras` | `[0]` | Camera IDs (0=front-left, 1=front-right, 2/3=fisheye) |
| `image_crop_top` | `0.5` | Discard top fraction of image (sky) |
| `total_steps` | `3000` | Training iterations |
| `warmup_steps` | `300` | Steps before calibration optimizer activates |
| `perturb_rot_deg` | `1.0` | Rotation perturbation magnitude (with `--perturb`) |
| `perturb_trans_m` | `0.05` | Translation perturbation magnitude (m) |
| `lr_rotation` | `1e-4` | Learning rate for rotation parameters |
| `lr_translation` | `5e-3` | Learning rate for translation parameters |
| `lr_network` | `1e-3` | Learning rate for hash-grid MLP |
| `lambda_scale` | `0.001` | Scale regularization weight |

The loss function follows the paper:
```
L = L_photo + 0.001 × L_scale
L_photo = 0.8 × L1 + 0.2 × D-SSIM
```

---

## Project Structure

```
3dgs_calib/
├── train.py             main training script
├── visualize.py         rendering and visualization
├── run.sh               launch training (wrapper around train.py)
├── run_eval.sh          paper evaluation: 3 sequences × 5 seeds
├── download_kitti360.sh KITTI-360 download instructions + layout checker
├── requirements.txt
├── configs/
│   ├── kitti360_seq0009_straight.yaml   paper sequence 1
│   ├── kitti360_seq0009_turn.yaml       paper sequence 2
│   └── kitti360_seq0010_zigzag.yaml     paper sequence 3
├── data/
│   └── kitti360.py      KITTI-360 dataset loader
└── gscalib/
    ├── gaussian_model.py  hash-grid MLP for Gaussian attributes
    ├── calibration.py     learnable SE3 calibration (6D rotation)
    ├── trajectory.py      SLERP/lerp LiDAR pose interpolation
    ├── losses.py          photometric + scale + depth losses
    ├── appearance.py      per-camera color affine correction
    ├── hash_encoder.py    multi-resolution hash grid (vectorized)
    └── epipolar.py        optional epipolar / rigid constraints
```

---



## Troubleshooting

**CUDA out of memory**: Reduce `max_visible` in the config (default: 800000). On 8 GB GPUs, try 400000.

**Training diverges (NaN loss)**: Usually caused by too many Gaussians projecting to a single tile. Increase `min_depth` in `_frustum_mask` or reduce `max_visible`.

**Poor convergence**: Check that the initial perturbation is within the convergence basin (~1°/5 cm). Use `--seed` for reproducibility.

**Missing KITTI-360 files**: Run `bash download_kitti360.sh ./data/kitti360` to check which files are present.
