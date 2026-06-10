"""
3DGS-Calib visualization: render images and show calibration results.

Usage:
    # Render GT vs. rendered comparison for selected frames
    python visualize.py --config configs/kitti360_seq0009_straight.yaml \
                        --ckpt output/kitti360_seq0009_straight/ckpt_final.pt

    # Render all frames
    python visualize.py --config configs/kitti360_seq0009_straight.yaml \
                        --ckpt output/kitti360_seq0009_straight/ckpt_final.pt \
                        --render_all

    # Show LiDAR point cloud with camera frustums (requires open3d)
    python visualize.py --config configs/kitti360_seq0009_straight.yaml \
                        --ckpt output/kitti360_seq0009_straight/ckpt_final.pt \
                        --show_lidar

    # Plot training progress curves (loss + calibration error over steps)
    # Requires: train was run with --save_every 500 to create intermediate checkpoints
    python visualize.py --config configs/kitti360_seq0009_straight.yaml \
                        --plot_progress output/kitti360_seq0009_straight

Outputs are saved to <ckpt_dir>/vis/
"""

import argparse
import csv
import gc
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from gsplat import rasterization
from data.kitti360 import KITTI360Dataset
from gscalib.gaussian_model import GaussianNGP
from gscalib.calibration import CalibrationModel
from gscalib.trajectory import TrajectoryInterpolator
from gscalib.appearance import AppearanceModel


# ---------------------------------------------------------------------------
# Loading helpers
# ---------------------------------------------------------------------------

def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def load_model_and_dataset(cfg: dict, ckpt_path: str, device: torch.device):
    dataset = KITTI360Dataset(
        data_root        = cfg["data"]["data_root"],
        sequence         = cfg["data"].get("sequence", "2013_05_28_drive_0009_sync"),
        cameras          = cfg["data"]["cameras"],
        n_frames         = cfg["data"]["n_frames"],
        frame_start      = cfg["data"].get("frame_start", 0),
        frame_stride     = cfg["data"].get("frame_stride", 1),
        image_crop_top   = cfg["data"]["image_crop_top"],
        max_lidar_range  = cfg["data"].get("max_lidar_range", 60.0),
        fisheye_fov_deg  = cfg["data"].get("fisheye_fov_deg", 140.0),
        fisheye_out_size = cfg["data"].get("fisheye_out_size", 700),
    )
    traj = TrajectoryInterpolator(dataset.lidar_poses.to(device))

    mcfg = cfg["model"]
    ckpt = torch.load(ckpt_path, map_location=device)

    # Detect legacy checkpoint (sigmoid RGB vs. SH coefficients)
    ckpt_color_w = ckpt["model"].get("head_color.weight")
    if ckpt_color_w is not None and ckpt_color_w.shape[0] == 3:
        ckpt_sh_degree = 0
        legacy_color = True
        print("  Note: legacy checkpoint (sigmoid RGB, no SH)")
    else:
        ckpt_sh_degree = mcfg.get("sh_degree", 0)
        legacy_color = False

    model = GaussianNGP(
        n_levels             = mcfg["n_levels"],
        n_features_per_level = mcfg["n_features_per_level"],
        log2_hashmap_size    = mcfg["log2_hashmap_size"],
        base_resolution      = mcfg["base_resolution"],
        max_resolution       = mcfg["max_resolution"],
        hidden_dim           = mcfg["hidden_dim"],
        n_hidden_layers      = mcfg["n_hidden_layers"],
        sh_degree            = ckpt_sh_degree,
    ).to(device)
    model.legacy_color = legacy_color

    calib = CalibrationModel(
        n_cameras         = len(dataset.cameras),
        init_cam_to_lidar = dataset.cam_to_lidar_init,
    ).to(device)

    appear = AppearanceModel(n_cameras=len(dataset.cameras)).to(device)

    fine_vs   = cfg["training"]["voxel_schedule"][-1][0]
    max_range = cfg["data"].get("max_lidar_range", 50.0)
    print(f"Accumulating LiDAR at {fine_vs}m voxels...")
    pts = dataset.accumulate_lidar(voxel_size=fine_vs, max_range=max_range).to(device)
    model.set_positions(pts)
    model.set_max_scale(fine_vs)
    model.set_bbox(pts.min(dim=0).values - 1.0, pts.max(dim=0).values + 1.0)

    model.load_state_dict(ckpt["model"], strict=False)
    calib.load_state_dict(ckpt["calib"])
    if "appear" in ckpt:
        appear.load_state_dict(ckpt["appear"])

    model.eval()
    appear.eval()
    print(f"Loaded checkpoint step {ckpt['step']}")

    return dataset, traj, model, calib, appear, pts


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def render_frame(model, calib, appear, traj, dataset, frame_idx, cam_local, device):
    cam_id = dataset.cameras[cam_local]
    has_per_cam = hasattr(dataset, "image_size_for_cam")
    if has_per_cam:
        cam_h, cam_w = dataset.image_size_for_cam(cam_local)
    else:
        cam_h, cam_w = dataset.image_size()

    delta  = calib.get_delta_t(cam_local)
    T_wl   = traj(frame_idx, delta)
    T_c2l  = calib.get_cam_to_lidar(cam_local)
    T_c2w  = T_wl @ T_c2l
    vm     = torch.linalg.inv(T_c2w).unsqueeze(0)
    K      = dataset.get_intrinsics(cam_local).to(device).unsqueeze(0)

    with torch.no_grad():
        means, colors, opacities, scales, quats, _ = model(
            viewmat=vm[0], K=K[0], img_h=cam_h, img_w=cam_w,
            max_visible=500_000,
        )
        torch.cuda.empty_cache()
        eval_sh = None if model.legacy_color else model.sh_degree
        renders, _, _ = rasterization(
            means=means, quats=quats, scales=scales,
            opacities=opacities, colors=colors,
            viewmats=vm, Ks=K,
            width=cam_w, height=cam_h,
            near_plane=0.1, far_plane=200.0,
            render_mode="RGB", sh_degree=eval_sh, packed=True,
        )
        rendered = renders[0].clamp(0, 1)
        rendered = appear.apply(rendered, cam_local)
    return rendered.cpu().numpy()


def compute_metrics(rendered: np.ndarray, gt: np.ndarray) -> dict:
    l1  = float(np.abs(rendered - gt).mean())
    mse = float(((rendered - gt) ** 2).mean())
    psnr = -10 * np.log10(mse + 1e-10)
    return {"l1": l1, "psnr": psnr}


# ---------------------------------------------------------------------------
# Calibration report
# ---------------------------------------------------------------------------

def print_calibration(calib: CalibrationModel, dataset: KITTI360Dataset, device):
    print("\n=== Calibration Error (estimated vs. GT initial) ===")
    cam_to_lidar_all = calib.get_all_cam_to_lidar()
    init_all = dataset.cam_to_lidar_init.to(device)
    results = []
    for i, cam_id in enumerate(dataset.cameras):
        T_est   = cam_to_lidar_all[i].detach().cpu().numpy()
        T_init  = init_all[i].cpu().numpy()
        delta   = calib.delta_t[i].detach().item()
        dR      = T_est[:3, :3] @ T_init[:3, :3].T
        rot_err = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        t_err   = float(np.linalg.norm(T_est[:3, 3] - T_init[:3, 3]) * 100)
        print(f"  cam{cam_id}: Δrot={rot_err:.3f}°  Δtrans={t_err:.1f}cm  Δt={delta:.4f}frames")
        results.append((cam_id, rot_err, t_err))
    return results


# ---------------------------------------------------------------------------
# LiDAR + camera frustum visualization (requires open3d)
# ---------------------------------------------------------------------------

def visualize_lidar(pts_world: torch.Tensor, dataset: KITTI360Dataset,
                    calib: CalibrationModel, traj, out_dir: Path, device):
    try:
        import open3d as o3d
    except ImportError:
        print("open3d not installed — skipping LiDAR visualization.")
        return

    xyz = pts_world.cpu().numpy()
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    # Color by height
    z_norm = (xyz[:, 2] - xyz[:, 2].min()) / (xyz[:, 2].max() - xyz[:, 2].min() + 1e-6)
    colors = np.stack([z_norm, 1.0 - z_norm, np.zeros_like(z_norm)], axis=1)
    pcd.colors = o3d.utility.Vector3dVector(colors)

    geoms = [pcd]

    cam_to_lidar_all = calib.get_all_cam_to_lidar()
    for fi in range(0, dataset.n_frames, max(1, dataset.n_frames // 10)):
        for li, cam_id in enumerate(dataset.cameras):
            delta  = calib.get_delta_t(li)
            T_wl   = traj(fi, delta)
            T_c2l  = cam_to_lidar_all[li]
            T_c2w  = (T_wl @ T_c2l).detach().cpu().numpy()

            # Draw coordinate frame at camera position
            frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.5)
            frame.transform(T_c2w)
            geoms.append(frame)

    o3d.io.write_point_cloud(str(out_dir / "pointcloud.ply"), pcd)
    print(f"  Saved point cloud to {out_dir / 'pointcloud.ply'}")

    # Non-interactive render (save a top-down view)
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=False, width=1280, height=720)
    for g in geoms:
        vis.add_geometry(g)
    ctr = vis.get_view_control()
    ctr.set_zoom(0.05)
    ctr.set_up([0, 0, 1])
    ctr.set_front([0, -1, 0])
    vis.poll_events()
    vis.update_renderer()
    vis.capture_screen_image(str(out_dir / "lidar_topdown.png"))
    vis.destroy_window()
    print(f"  Saved top-down view to {out_dir / 'lidar_topdown.png'}")


# ---------------------------------------------------------------------------
# Training progress: plot curves + render intermediate checkpoints
# ---------------------------------------------------------------------------

def plot_progress(out_root: Path, cfg: dict, frame_idx: int = 0):
    """
    Read train_log.csv and all intermediate checkpoints in out_root,
    then produce:
      vis/progress_curves.png   — loss + calibration error vs. step
      vis/progress_renders.jpg  — rendered frame at each saved checkpoint
    """
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib not installed — skipping curve plots. pip install matplotlib")
        plt = None

    out_root = Path(out_root)
    vis_dir  = out_root / "vis"
    vis_dir.mkdir(parents=True, exist_ok=True)

    # ---- Read CSV log --------------------------------------------------
    log_path = out_root / "train_log.csv"
    if not log_path.exists():
        print(f"  train_log.csv not found in {out_root} — was training run with this version?")
        return

    steps, losses, photos, rots, transs = [], [], [], {}, {}
    with open(log_path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            steps.append(int(row["step"]))
            losses.append(float(row["loss"]))
            photos.append(float(row["photo"]))
            for k, v in row.items():
                if k.startswith("rot_cam"):
                    rots.setdefault(k, []).append(float(v))
                elif k.startswith("trans_cam"):
                    transs.setdefault(k, []).append(float(v))

    if not steps:
        print("  train_log.csv is empty.")
        return

    # ---- Plot curves ---------------------------------------------------
    if plt is not None:
        cam_keys_rot   = sorted(rots.keys())
        cam_keys_trans = sorted(transs.keys())
        n_cams = len(cam_keys_rot)
        fig, axes = plt.subplots(3, 1, figsize=(10, 4 + 2 * n_cams), sharex=True)

        # Loss
        axes[0].plot(steps, losses, label="total loss", color="steelblue")
        axes[0].plot(steps, photos, label="photo loss", color="orange", linestyle="--")
        axes[0].set_ylabel("Loss")
        axes[0].legend(fontsize=8)
        axes[0].set_title("Training loss")
        axes[0].grid(True, alpha=0.3)

        # Rotation error
        for k in cam_keys_rot:
            label = k.replace("rot_", "").replace("_deg", "") + " rot (°)"
            axes[1].plot(steps, rots[k], label=label)
        axes[1].set_ylabel("Δrot (°)")
        axes[1].legend(fontsize=8)
        axes[1].set_title("Rotation error vs. initial calibration")
        axes[1].grid(True, alpha=0.3)

        # Translation error
        for k in cam_keys_trans:
            label = k.replace("trans_", "").replace("_cm", "") + " trans (cm)"
            axes[2].plot(steps, transs[k], label=label)
        axes[2].set_ylabel("Δtrans (cm)")
        axes[2].set_xlabel("Training step")
        axes[2].legend(fontsize=8)
        axes[2].set_title("Translation error vs. initial calibration")
        axes[2].grid(True, alpha=0.3)

        # Mark warmup boundary
        warmup = cfg["training"].get("warmup_steps", 0)
        for ax in axes:
            ax.axvline(warmup, color="red", linestyle=":", alpha=0.6, label=f"warmup end ({warmup})")

        plt.tight_layout()
        curve_path = vis_dir / "progress_curves.png"
        fig.savefig(str(curve_path), dpi=150)
        plt.close(fig)
        print(f"  Saved training curves → {curve_path}")

    # ---- Render intermediate checkpoints --------------------------------
    ckpt_files = sorted(out_root.glob("ckpt_*.pt"))
    final_ckpt = out_root / "ckpt_final.pt"
    if final_ckpt.exists() and final_ckpt not in ckpt_files:
        ckpt_files.append(final_ckpt)

    if not ckpt_files:
        print("  No checkpoints found — run training with --save_every 500 to generate them.")
        return

    # Limit to at most 8 checkpoints for the grid
    if len(ckpt_files) > 8:
        indices = np.linspace(0, len(ckpt_files) - 1, 8, dtype=int)
        ckpt_files = [ckpt_files[i] for i in indices]

    device = torch.device(cfg["training"]["device"])
    rows = []
    for ckpt_path in ckpt_files:
        step_tag = ckpt_path.stem  # e.g. "ckpt_000500" or "ckpt_final"
        print(f"  Rendering {step_tag} ...", end=" ", flush=True)
        try:
            dataset, traj, model, calib, appear, _ = load_model_and_dataset(
                cfg, str(ckpt_path), device
            )
            frame_idx_clamped = min(frame_idx, dataset.n_frames - 1)
            rendered = render_frame(model, calib, appear, traj, dataset,
                                    frame_idx_clamped, 0, device)
            gc.collect()
            torch.cuda.empty_cache()

            img_u8 = (rendered.clip(0, 1) * 255).astype(np.uint8)
            # Label with step number + calibration error
            errs = print_calibration(calib, dataset, device)
            rot_str   = f"rot={errs[0][1]:.2f}°" if errs else ""
            trans_str = f"trans={errs[0][2]:.1f}cm" if errs else ""
            label = f"{step_tag}  {rot_str}  {trans_str}"
            cv2.putText(img_u8, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(img_u8, label, (6, 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.55, (0, 0, 0), 1, cv2.LINE_AA)
            rows.append(img_u8)
            print(f"{rot_str}  {trans_str}")
        except Exception as e:
            print(f"  FAILED: {e}")
            continue

        # Free GPU memory between checkpoints
        del model, calib, appear, dataset
        gc.collect()
        torch.cuda.empty_cache()

    if rows:
        # Pad all images to the same size, then stack into a grid (2 columns)
        h_max = max(r.shape[0] for r in rows)
        w_max = max(r.shape[1] for r in rows)
        padded = []
        for r in rows:
            ph = h_max - r.shape[0]
            pw = w_max - r.shape[1]
            padded.append(np.pad(r, ((0, ph), (0, pw), (0, 0))))

        # Arrange in a 2-column grid
        cols = 2
        while len(padded) % cols:
            padded.append(np.zeros_like(padded[0]))
        grid_rows = [np.concatenate(padded[i:i+cols], axis=1)
                     for i in range(0, len(padded), cols)]
        grid = np.concatenate(grid_rows, axis=0)

        render_path = vis_dir / "progress_renders.jpg"
        cv2.imwrite(str(render_path),
                    cv2.cvtColor(grid, cv2.COLOR_RGB2BGR),
                    [cv2.IMWRITE_JPEG_QUALITY, 92])
        print(f"  Saved render grid → {render_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="3DGS-Calib visualization")
    parser.add_argument("--config",        required=True,
                        help="Config YAML file used for training")
    parser.add_argument("--ckpt",          default=None,
                        help="Checkpoint file (e.g. output/.../ckpt_final.pt)")
    parser.add_argument("--render_all",    action="store_true",
                        help="Render all frames; default renders a few samples")
    parser.add_argument("--frames",        nargs="+", type=int, default=None,
                        help="Frame indices to render (default: 5 evenly spaced)")
    parser.add_argument("--show_lidar",    action="store_true",
                        help="Visualize LiDAR point cloud with camera frustums")
    parser.add_argument("--plot_progress", default=None, metavar="OUTPUT_DIR",
                        help="Plot training curves + render grid from intermediate "
                             "checkpoints in OUTPUT_DIR. Requires training was run "
                             "with --save_every 500.")
    parser.add_argument("--progress_frame", type=int, default=0,
                        help="Frame index to render for each intermediate checkpoint "
                             "(used with --plot_progress, default: 0)")
    args = parser.parse_args()

    cfg = load_config(args.config)

    # ---- Progress mode: plot curves + intermediate renders --------------
    if args.plot_progress is not None:
        plot_progress(Path(args.plot_progress), cfg, frame_idx=args.progress_frame)
        return

    if args.ckpt is None:
        parser.error("--ckpt is required unless --plot_progress is used")

    device = torch.device(cfg["training"]["device"])
    out_dir = Path(args.ckpt).resolve().parent / "vis"
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset, traj, model, calib, appear, pts = load_model_and_dataset(
        cfg, args.ckpt, device
    )

    # Calibration error
    print_calibration(calib, dataset, device)

    # LiDAR visualization
    if args.show_lidar:
        visualize_lidar(pts, dataset, calib, traj, out_dir, device)

    # Choose which frames to render
    if args.render_all:
        frames_to_render = list(range(dataset.n_frames))
    elif args.frames is not None:
        frames_to_render = args.frames
    else:
        step = max(1, dataset.n_frames // 5)
        frames_to_render = list(range(0, dataset.n_frames, step))[:5]

    print(f"\nRendering {len(frames_to_render)} frames → {out_dir}/")
    all_metrics = []

    for frame_idx in frames_to_render:
        if frame_idx >= dataset.n_frames:
            print(f"  Skipping frame {frame_idx} (out of range)")
            continue

        for cam_local, cam_id in enumerate(dataset.cameras):
            rendered = render_frame(model, calib, appear, traj, dataset,
                                    frame_idx, cam_local, device)
            gc.collect()
            torch.cuda.empty_cache()

            gt      = dataset.load_image(frame_idx, cam_local).numpy()
            metrics = compute_metrics(rendered, gt)
            all_metrics.append(metrics)

            # Side-by-side comparison
            gt_u8   = (gt.clip(0, 1) * 255).astype(np.uint8)
            rend_u8 = (rendered.clip(0, 1) * 255).astype(np.uint8)

            # Add text labels
            h, w = gt_u8.shape[:2]
            label_gt   = gt_u8.copy()
            label_rend = rend_u8.copy()
            cv2.putText(label_gt,   "Ground Truth",    (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(label_rend, "Rendered (3DGS)", (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (255, 255, 255), 2, cv2.LINE_AA)

            # Diff image (scaled for visibility)
            diff = np.abs(gt.astype(np.float32) - rendered.astype(np.float32))
            diff_u8 = (diff * 5.0 * 255).clip(0, 255).astype(np.uint8)
            diff_colored = cv2.applyColorMap(diff_u8.mean(axis=2, keepdims=True)
                                             .astype(np.uint8).repeat(3, axis=2),
                                             cv2.COLORMAP_HOT)
            diff_colored = cv2.cvtColor(diff_colored, cv2.COLOR_BGR2RGB)
            cv2.putText(diff_colored, f"Diff x5  PSNR={metrics['psnr']:.1f}dB",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                        0.8, (255, 255, 255), 2, cv2.LINE_AA)

            combined = np.concatenate([label_gt, label_rend, diff_colored], axis=1)
            out_path = out_dir / f"frame{frame_idx:03d}_cam{cam_id}.jpg"
            cv2.imwrite(str(out_path),
                        cv2.cvtColor(combined, cv2.COLOR_RGB2BGR))
            print(f"  frame{frame_idx:03d} cam{cam_id}:"
                  f" PSNR={metrics['psnr']:.2f}dB  L1={metrics['l1']:.4f}"
                  f"  → {out_path.name}")

    if all_metrics:
        mean_psnr = float(np.mean([m["psnr"] for m in all_metrics]))
        mean_l1   = float(np.mean([m["l1"]   for m in all_metrics]))
        print(f"\nMean PSNR: {mean_psnr:.2f} dB   Mean L1: {mean_l1:.4f}")

    print(f"\nAll outputs saved to: {out_dir}")


if __name__ == "__main__":
    main()
