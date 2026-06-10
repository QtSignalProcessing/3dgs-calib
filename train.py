"""
3DGS-Calib: LiDAR-Camera Extrinsic Calibration via 3D Gaussian Splatting.

Usage:
    python train.py --config configs/kitti360_seq0009_straight.yaml
    python train.py --config configs/kitti360_seq0009_straight.yaml --perturb
    python train.py --config configs/kitti360_seq0009_straight.yaml --perturb --seed 42
"""

import argparse
import csv
import gc
import os
import random
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from gsplat import rasterization
from data.kitti360 import KITTI360Dataset
from gscalib.gaussian_model import GaussianNGP
from gscalib.calibration import CalibrationModel
from gscalib.trajectory import TrajectoryInterpolator
from gscalib.losses import photometric_loss, scale_regularization_loss, lidar_depth_loss
from gscalib.appearance import AppearanceModel
from gscalib.epipolar import extract_correspondences, epipolar_loss, build_relative_poses_gt, rigid_constraint_loss


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def make_viewmat(cam_to_world: torch.Tensor) -> torch.Tensor:
    return torch.linalg.inv(cam_to_world)


def perturb_calibration(calib: CalibrationModel, rot_deg: float = 1.0, trans_m: float = 0.05):
    """Add random noise to calibration parameters to simulate miscalibration."""
    with torch.no_grad():
        dev = calib.rot6d.device
        for i in range(calib.n_cameras):
            calib.rot6d.data[i] += torch.randn(6, device=dev) * (rot_deg * np.pi / 180.0) * 0.3
            calib.trans.data[i] += torch.randn(3, device=dev) * trans_m


def _calib_errors(calib: CalibrationModel, init_all: torch.Tensor) -> list:
    """Return [(rot_deg, trans_cm), ...] for each camera vs. init."""
    cam_to_lidar_all = calib.get_all_cam_to_lidar()
    errors = []
    for i in range(calib.n_cameras):
        T_est  = cam_to_lidar_all[i].detach().cpu().numpy()
        T_init = init_all[i].cpu().numpy()
        dR     = T_est[:3, :3] @ T_init[:3, :3].T
        rot    = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))))
        trans  = float(np.linalg.norm(T_est[:3, 3] - T_init[:3, 3]) * 100)
        errors.append((rot, trans))
    return errors


def train(cfg: dict, add_perturbation: bool = False, resume_path: str = None):
    device = torch.device(cfg["training"]["device"])
    out_dir = Path(cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    tcfg = cfg["training"]
    mcfg = cfg["model"]
    print("=== Experiment: " + str(out_dir) + " ===")
    print(f"  perturb: {add_perturbation}")
    print()

    # ---- Dataset -------------------------------------------------------
    print("Loading dataset...")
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
    img_h, img_w = dataset.image_size()
    n_cams = len(dataset.cameras)
    print(f"  {dataset.n_frames} frames, {n_cams} cameras, image {img_h}x{img_w}")
    has_per_cam_size = hasattr(dataset, "image_size_for_cam")

    # ---- Trajectory ----------------------------------------------------
    traj = TrajectoryInterpolator(dataset.lidar_poses.to(device))

    # ---- Model ---------------------------------------------------------
    model = GaussianNGP(
        n_levels             = mcfg["n_levels"],
        n_features_per_level = mcfg["n_features_per_level"],
        log2_hashmap_size    = mcfg["log2_hashmap_size"],
        base_resolution      = mcfg["base_resolution"],
        max_resolution       = mcfg["max_resolution"],
        hidden_dim           = mcfg["hidden_dim"],
        n_hidden_layers      = mcfg["n_hidden_layers"],
        sh_degree            = mcfg.get("sh_degree", 0),
    ).to(device)

    # ---- Calibration ---------------------------------------------------
    calib = CalibrationModel(
        n_cameras         = n_cams,
        init_cam_to_lidar = dataset.cam_to_lidar_init,
    ).to(device)

    # ---- Per-camera appearance correction -----------------------------
    appear = AppearanceModel(n_cameras=n_cams).to(device)

    # ---- Optional epipolar correspondences (extracted once from GT images) ---
    lambda_epipolar = tcfg.get("lambda_epipolar", 0.0)
    epi_pairs = tcfg.get("epipolar_pairs", [])
    epi_correspondences = {}
    if lambda_epipolar > 0 and epi_pairs:
        print("Extracting epipolar correspondences...")
        epi_correspondences = extract_correspondences(
            dataset,
            cam_pairs=[(p[0], p[1]) for p in epi_pairs],
            n_frames=tcfg.get("epipolar_n_frames", 20),
        )

    # ---- Optional rigid inter-camera constraint -----------------------
    lambda_rigid = tcfg.get("lambda_rigid", 0.0)
    rigid_pairs_cfg = tcfg.get("rigid_pairs", [])
    rel_poses_gt = {}
    if lambda_rigid > 0:
        print("Building GT relative poses for rigid constraint...")
        pairs = [(p[0], p[1]) for p in rigid_pairs_cfg] if rigid_pairs_cfg else []
        rel_poses_gt = build_relative_poses_gt(dataset, pairs, device)

    if add_perturbation:
        rot_deg = tcfg.get("perturb_rot_deg", 1.0)
        trans_m = tcfg.get("perturb_trans_m", 0.05)
        print(f"Adding calibration perturbation: rot={rot_deg}°  trans={trans_m*100:.1f}cm")
        perturb_calibration(calib, rot_deg=rot_deg, trans_m=trans_m)

    # ---- CSV training log ----------------------------------------------
    # Records step, losses, and per-camera calibration errors.
    # Used by visualize.py --plot_progress to plot convergence curves.
    log_path = out_dir / "train_log.csv"
    _init_all = dataset.cam_to_lidar_init.to(device)
    cam_ids   = dataset.cameras
    log_header = (["step", "loss", "photo", "scale"] +
                  [f"rot_cam{c}_deg"  for c in cam_ids] +
                  [f"trans_cam{c}_cm" for c in cam_ids])
    _log_file = open(log_path, "w", newline="")
    _log_csv  = csv.writer(_log_file)
    _log_csv.writerow(log_header)

    # ---- Resume from checkpoint ----------------------------------------
    start_step = 0
    if resume_path is not None:
        print(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location=device)
        model.load_state_dict(ckpt["model"])
        calib.load_state_dict(ckpt["calib"])
        if "appear" in ckpt:
            appear.load_state_dict(ckpt["appear"])
        start_step = ckpt["step"]
        print(f"  Resumed at step {start_step}")

    # ---- Voxel schedule ------------------------------------------------
    voxel_schedule = cfg["training"]["voxel_schedule"]
    voxel_sizes    = [v[0] for v in voxel_schedule]
    step_counts    = [v[1] for v in voxel_schedule]

    def _load_voxel(vs: float) -> torch.Tensor:
        print(f"\n  Accumulating LiDAR at {vs:.2f}m voxels...", end=" ", flush=True)
        gc.collect()
        torch.cuda.empty_cache()
        pts_cpu = dataset.accumulate_lidar(voxel_size=vs)
        pts_gpu = pts_cpu.to(device)
        del pts_cpu
        gc.collect()
        print(f"{len(pts_gpu):,} points")
        return pts_gpu

    cum_voxel_steps = np.cumsum(step_counts)
    start_vs_idx = int(np.searchsorted(cum_voxel_steps, start_step, side='right'))
    start_vs_idx = min(start_vs_idx, len(voxel_sizes) - 1)

    current_pts = _load_voxel(voxel_sizes[start_vs_idx])
    model.set_positions(current_pts)
    model.set_max_scale(voxel_sizes[start_vs_idx])
    bbox_min = current_pts.min(dim=0).values - 1.0
    bbox_max = current_pts.max(dim=0).values + 1.0
    model.set_bbox(bbox_min, bbox_max)

    # ---- Optimizers ----------------------------------------------------
    wd_hashgrid = tcfg.get("weight_decay_hashgrid", 0.0)
    other_net_params = (
        list(model.mlp.parameters()) +
        list(model.head_color.parameters()) + list(model.head_opacity.parameters()) +
        list(model.head_scale.parameters()) + list(model.head_rotation.parameters()) +
        list(appear.parameters())
    )
    opt_network = torch.optim.Adam([
        {"params": list(model.hash_grid.parameters()), "weight_decay": wd_hashgrid},
        {"params": other_net_params, "weight_decay": 0.0},
    ], lr=tcfg["lr_network"])
    opt_calib = torch.optim.Adam([
        {"params": [calib.rot6d],   "lr": tcfg["lr_rotation"]},
        {"params": [calib.trans],   "lr": tcfg["lr_translation"]},
        {"params": [calib.delta_t], "lr": tcfg["lr_temporal"]},
    ])

    total_steps        = tcfg["total_steps"]
    warmup_steps       = tcfg["warmup_steps"]
    lr_decay           = tcfg.get("lr_decay_factor", 0.1)
    lambda_depth       = tcfg.get("lambda_depth", 0.0)
    lambda_affine      = tcfg.get("lambda_affine", 0.0)
    sh_degree_max      = mcfg.get("sh_degree", 0)
    sh_degree_interval = mcfg.get("sh_degree_interval", 1000)

    # Linear decay from 1.0 → lr_decay_factor (matching the paper)
    _remaining = total_steps - start_step
    def _linear(step):
        return 1.0 - (1.0 - lr_decay) * (step / max(_remaining, 1))
    sched_network = torch.optim.lr_scheduler.LambdaLR(opt_network, _linear)
    sched_calib   = torch.optim.lr_scheduler.LambdaLR(opt_calib,   _linear)

    all_pairs = [
        (f, c) for f in range(dataset.n_frames) for c in range(n_cams)
    ]

    # ---- Training loop -------------------------------------------------
    pbar = tqdm(range(start_step, total_steps), dynamic_ncols=True)
    current_vs_idx = start_vs_idx

    for step in pbar:
        # Progressive voxelization
        if current_vs_idx < len(cum_voxel_steps) and step == int(cum_voxel_steps[current_vs_idx]):
            current_vs_idx += 1
            if current_vs_idx < len(voxel_sizes):
                new_vs = voxel_sizes[current_vs_idx]
                del current_pts
                current_pts = _load_voxel(new_vs)
                model.set_positions(current_pts)
                model.set_max_scale(new_vs)
                model.set_bbox(current_pts.min(dim=0).values - 1.0,
                               current_pts.max(dim=0).values + 1.0)
                print(f"[Step {step}] Using voxel_size={new_vs:.2f}m ({len(current_pts):,} pts)")

        sh_degree = min(step // sh_degree_interval, sh_degree_max)

        frame_idx, cam_local = random.choice(all_pairs)

        delta          = calib.get_delta_t(cam_local)
        T_world_lidar  = traj(frame_idx, delta)
        T_cam_to_lidar = calib.get_cam_to_lidar(cam_local)
        T_cam_to_world = T_world_lidar @ T_cam_to_lidar
        viewmat        = make_viewmat(T_cam_to_world).unsqueeze(0)

        K = dataset.get_intrinsics(cam_local).to(device).unsqueeze(0)
        cam_h, cam_w = (dataset.image_size_for_cam(cam_local)
                        if has_per_cam_size else (img_h, img_w))

        try:
            means, colors, opacities, scales, quats, scales_raw = model(
                viewmat=viewmat[0], K=K[0], img_h=cam_h, img_w=cam_w,
                max_visible=tcfg.get("max_visible", 200_000),
            )
            torch.cuda.empty_cache()

            render_mode = "RGB+ED" if lambda_depth > 0 else "RGB"
            renders, alphas, info = rasterization(
                means=means, quats=quats, scales=scales,
                opacities=opacities, colors=colors,
                viewmats=viewmat, Ks=K,
                width=cam_w, height=cam_h,
                near_plane=0.1, far_plane=200.0,
                render_mode=render_mode,
                sh_degree=sh_degree,
                packed=True,
            )
            rendered = renders[0, :, :, :3].clamp(0, 1)
            rendered = appear.apply(rendered, cam_local)

            gt_img   = dataset.load_image(frame_idx, cam_local).to(device)
            ego_mask = dataset.get_ego_mask(cam_local)
            if ego_mask is not None:
                ego_mask = ego_mask.to(device)

            l_photo = photometric_loss(rendered, gt_img, lambda_ssim=tcfg["lambda_ssim"],
                                       mask=ego_mask)
            l_scale = scale_regularization_loss(scales_raw)
            loss    = l_photo + tcfg["lambda_scale"] * l_scale

            if lambda_affine > 0:
                loss = loss + lambda_affine * appear.reg_loss()

            depth_warmup = tcfg.get("depth_warmup_steps", 0)
            if lambda_depth > 0 and step >= depth_warmup:
                depth_map = renders[0, :, :, 3]
                with torch.no_grad():
                    depth_mask = model._frustum_mask(
                        current_pts, viewmat[0], K[0], img_h, img_w
                    )
                depth_pts = current_pts[depth_mask]
                l_depth = lidar_depth_loss(depth_map, depth_pts, viewmat[0], K[0], img_h, img_w)
                loss = loss + lambda_depth * l_depth

            if lambda_epipolar > 0 and step >= warmup_steps and epi_correspondences:
                l_epi = epipolar_loss(calib, dataset, epi_correspondences, device)
                loss = loss + lambda_epipolar * l_epi

            if lambda_rigid > 0 and step >= warmup_steps and rel_poses_gt:
                l_rigid = rigid_constraint_loss(calib, rel_poses_gt, device)
                loss = loss + lambda_rigid * l_rigid

            opt_network.zero_grad(set_to_none=True)
            if step >= warmup_steps:
                opt_calib.zero_grad(set_to_none=True)

            loss.backward()
            opt_network.step()
            sched_network.step()
            if step >= warmup_steps:
                opt_calib.step()
                sched_calib.step()

        except torch.cuda.OutOfMemoryError:
            for v in ('means','colors','opacities','scales','quats','scales_raw',
                      'renders','rendered','gt_img','loss'):
                if v in dir():
                    del locals()[v]
            opt_network.zero_grad(set_to_none=True)
            if step >= warmup_steps:
                opt_calib.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            gc.collect()
            continue

        torch.cuda.empty_cache()

        if step % tcfg["log_every"] == 0:
            postfix = {
                "loss":  f"{loss.item():.4f}",
                "photo": f"{l_photo.item():.4f}",
                "scale": f"{l_scale.item():.4f}",
                "sh":    str(sh_degree),
            }
            pbar.set_postfix(postfix)
            # Write to CSV: losses + per-camera calibration errors
            errs = _calib_errors(calib, _init_all)
            row  = ([step, f"{loss.item():.6f}", f"{l_photo.item():.6f}", f"{l_scale.item():.6f}"] +
                    [f"{e[0]:.4f}" for e in errs] +
                    [f"{e[1]:.2f}"  for e in errs])
            _log_csv.writerow(row)
            _log_file.flush()

        if step > 0 and step % tcfg["save_every"] == 0:
            ckpt = {
                "step":   step,
                "model":  model.state_dict(),
                "calib":  calib.state_dict(),
                "appear": appear.state_dict(),
            }
            torch.save(ckpt, out_dir / f"ckpt_{step:06d}.pt")

    # Final checkpoint
    _log_file.close()
    ckpt = {
        "step":   total_steps,
        "model":  model.state_dict(),
        "calib":  calib.state_dict(),
        "appear": appear.state_dict(),
    }
    torch.save(ckpt, out_dir / "ckpt_final.pt")
    print("\nTraining complete. Final checkpoint saved.")
    _report_calibration(calib, dataset)


def _report_calibration(calib: CalibrationModel, dataset):
    print("\n=== Final Calibration Parameters ===")
    cam_to_lidar_all = calib.get_all_cam_to_lidar()
    init_all = dataset.cam_to_lidar_init.to(cam_to_lidar_all.device)

    for i, cam_id in enumerate(dataset.cameras):
        T_est  = cam_to_lidar_all[i].detach().cpu().numpy()
        T_init = init_all[i].cpu().numpy()
        delta  = calib.delta_t[i].detach().item()

        dR = T_est[:3, :3] @ T_init[:3, :3].T
        rot_err_deg = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        trans_err_m = np.linalg.norm(T_est[:3, 3] - T_init[:3, 3])

        print(f"  cam{cam_id}: Δrot={rot_err_deg:.3f}°  Δtrans={trans_err_m*100:.1f}cm  Δt={delta:.4f}frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/kitti360_seq0009_straight.yaml")
    parser.add_argument("--name",   default=None,
                        help="Experiment name; overrides output_dir to output/<name>/")
    parser.add_argument("--perturb", action="store_true",
                        help="Add random perturbation to initial calibration")
    parser.add_argument("--seed",   type=int, default=None,
                        help="Fix random seed for reproducible perturbation")
    parser.add_argument("--resume", default=None, metavar="CKPT",
                        help="Resume training from a checkpoint file")
    parser.add_argument("--save_every", type=int, default=None,
                        help="Save a checkpoint every N steps (overrides config save_every). "
                             "Use e.g. --save_every 500 to keep intermediate checkpoints "
                             "for visualize.py --plot_progress.")
    args = parser.parse_args()

    if args.seed is not None:
        random.seed(args.seed)
        np.random.seed(args.seed)
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        print(f"Random seed fixed: {args.seed}")

    cfg = load_config(args.config)
    project_root = Path(__file__).resolve().parent
    if args.name:
        cfg["output_dir"] = str((project_root / "output" / args.name).resolve())
    else:
        cfg["output_dir"] = str((project_root / cfg["output_dir"]).resolve())
    if args.save_every is not None:
        cfg["training"]["save_every"] = args.save_every
    train(cfg, add_perturbation=args.perturb, resume_path=args.resume)
