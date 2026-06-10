"""
Epipolar geometry constraint for LiDAR-camera calibration.

Workflow:
  1. extract_correspondences() — once at training start, matches ORB features
     between overlapping camera pairs from GT images. Results are fixed.
  2. epipolar_loss() — called each training step, computes Sampson distance
     using the *current* calibration parameters. Fully differentiable w.r.t.
     both rotation and translation of every camera in a pair.

Why this helps translation:
  Pure photometric loss can't constrain translation along the optical axis
  (scene colors can compensate). Epipolar constraint directly penalizes
  misalignment of the epipole / baseline vector, giving strong translation
  gradient even for front-facing cameras.
"""

import cv2
import numpy as np
import torch


# -----------------------------------------------------------------------
# Geometry helpers (all differentiable)
# -----------------------------------------------------------------------

def _skew(v: torch.Tensor) -> torch.Tensor:
    """3×3 skew-symmetric matrix for cross-product. v: (3,)"""
    z = torch.zeros(1, device=v.device, dtype=v.dtype).squeeze()
    return torch.stack([
        torch.stack([z,    -v[2],  v[1]]),
        torch.stack([v[2],  z,    -v[0]]),
        torch.stack([-v[1], v[0],  z   ]),
    ])


def fundamental_matrix(
    T_i: torch.Tensor, T_j: torch.Tensor,
    K_i: torch.Tensor, K_j: torch.Tensor,
) -> torch.Tensor:
    """
    Compute fundamental matrix from cam-to-lidar (= cam-to-world) transforms.

    T_i, T_j : (4,4) cam-to-lidar SE3
    K_i, K_j : (3,3) intrinsics
    Returns F : (3,3) s.t. x_j^T F x_i = 0 for correct correspondences.
    """
    # world-to-cam viewmats
    vm_i = torch.linalg.inv(T_i)
    vm_j = torch.linalg.inv(T_j)
    R_i, t_i = vm_i[:3, :3], vm_i[:3, 3]
    R_j, t_j = vm_j[:3, :3], vm_j[:3, 3]

    # Relative pose: express camera-i origin in camera-j frame
    R_rel = R_j @ R_i.T            # (3,3)
    t_rel = t_j - R_rel @ t_i      # (3,)

    # Essential matrix E = [t_rel]× R_rel
    E = _skew(t_rel) @ R_rel       # (3,3)

    # Fundamental matrix F = K_j^{-T} E K_i^{-1}
    F = torch.linalg.inv(K_j).T @ E @ torch.linalg.inv(K_i)
    return F


def sampson_distance(
    pts_i: torch.Tensor,
    pts_j: torch.Tensor,
    F: torch.Tensor,
) -> torch.Tensor:
    """
    Sampson epipolar distance — first-order approximation of reprojection error.
    Differentiable w.r.t. F (and hence w.r.t. calibration).

    pts_i, pts_j : (N, 2) pixel coordinates
    F            : (3, 3) fundamental matrix
    Returns      : scalar mean Sampson distance
    """
    ones = pts_i.new_ones(pts_i.shape[0], 1)
    x_i = torch.cat([pts_i, ones], dim=1)   # (N,3)
    x_j = torch.cat([pts_j, ones], dim=1)   # (N,3)

    Fx_i  = x_i @ F.T       # (N,3)  = (F x_i)^T for each row
    FTx_j = x_j @ F         # (N,3)

    numerator = (x_j * Fx_i).sum(dim=1) ** 2           # (N,)
    denom = Fx_i[:, 0]**2 + Fx_i[:, 1]**2 + FTx_j[:, 0]**2 + FTx_j[:, 1]**2
    return (numerator / (denom + 1e-8)).mean()


# -----------------------------------------------------------------------
# Feature matching (runs once at startup)
# -----------------------------------------------------------------------

def extract_correspondences(
    dataset,
    cam_pairs: list,
    n_frames: int = 10,
    max_pts_per_frame: int = 200,
) -> dict:
    """
    Extract ORB feature correspondences between overlapping camera pairs.

    cam_pairs   : list of (local_idx_i, local_idx_j)
    n_frames    : how many evenly-spaced frames to sample
    max_pts_per_frame : keep top-N matches (by descriptor distance) per frame

    Returns dict {(li, lj): (pts_i, pts_j)} where tensors are (N,2) float32.
    """
    orb = cv2.ORB_create(nfeatures=2000)
    bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)

    frame_indices = np.linspace(0, dataset.n_frames - 1, n_frames, dtype=int)
    result = {}

    for (li, lj) in cam_pairs:
        cam_i_id = dataset.cameras[li]
        cam_j_id = dataset.cameras[lj]
        all_i, all_j = [], []

        for fi in frame_indices:
            img_i = (dataset.load_image(fi, li).numpy() * 255).astype(np.uint8)
            img_j = (dataset.load_image(fi, lj).numpy() * 255).astype(np.uint8)
            gray_i = cv2.cvtColor(img_i, cv2.COLOR_RGB2GRAY)
            gray_j = cv2.cvtColor(img_j, cv2.COLOR_RGB2GRAY)

            kp_i, des_i = orb.detectAndCompute(gray_i, None)
            kp_j, des_j = orb.detectAndCompute(gray_j, None)

            if des_i is None or des_j is None:
                continue
            if len(kp_i) < 10 or len(kp_j) < 10:
                continue

            matches = bf.match(des_i, des_j)
            matches = sorted(matches, key=lambda m: m.distance)[:max_pts_per_frame]
            if len(matches) < 8:
                continue

            all_i.append(np.array([kp_i[m.queryIdx].pt for m in matches], np.float32))
            all_j.append(np.array([kp_j[m.trainIdx].pt for m in matches], np.float32))

        if all_i:
            pts_i = torch.from_numpy(np.concatenate(all_i, axis=0))
            pts_j = torch.from_numpy(np.concatenate(all_j, axis=0))
            result[(li, lj)] = (pts_i, pts_j)
            print(f"  epipolar cam{cam_i_id}↔cam{cam_j_id}: "
                  f"{pts_i.shape[0]} correspondences from {n_frames} frames")
        else:
            print(f"  epipolar cam{cam_i_id}↔cam{cam_j_id}: no matches found")

    return result


# -----------------------------------------------------------------------
# Training-time loss
# -----------------------------------------------------------------------

def epipolar_loss(calib, dataset, correspondences: dict, device) -> torch.Tensor:
    """
    Mean Sampson distance over all camera pairs. Differentiable w.r.t. calib.

    correspondences : output of extract_correspondences (held fixed during training)
    """
    if not correspondences:
        return torch.zeros((), device=device)

    cam_to_lidar_all = calib.get_all_cam_to_lidar()   # (C,4,4), grad-enabled
    losses = []

    for (li, lj), (pts_i, pts_j) in correspondences.items():
        T_i = cam_to_lidar_all[li]
        T_j = cam_to_lidar_all[lj]
        K_i = dataset.get_intrinsics(li).to(device)
        K_j = dataset.get_intrinsics(lj).to(device)

        F = fundamental_matrix(T_i, T_j, K_i, K_j)
        losses.append(sampson_distance(pts_i.to(device), pts_j.to(device), F))

    return torch.stack(losses).mean()


# -----------------------------------------------------------------------
# Rigid inter-camera constraint
# -----------------------------------------------------------------------

def build_relative_poses_gt(dataset, cam_pairs: list, device) -> dict:
    """
    Pre-compute GT relative poses from dataset.cam_to_lidar_init.

    T_rel[(li, lj)] = inv(T_j_gt) @ T_i_gt
    This is the transform from camera-i frame to camera-j frame, fixed by the
    physical rig. Computed once at training start and held fixed.

    cam_pairs : list of (local_idx_i, local_idx_j); if empty, all pairs are used.
    """
    T_gt = dataset.cam_to_lidar_init.to(device)  # (C, 4, 4), float32
    n = T_gt.shape[0]

    if not cam_pairs:
        cam_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

    result = {}
    for (li, lj) in cam_pairs:
        T_i = T_gt[li]
        T_j = T_gt[lj]
        T_rel = torch.linalg.inv(T_j) @ T_i  # (4, 4), no grad
        result[(li, lj)] = T_rel
        cam_i_id = dataset.cameras[li]
        cam_j_id = dataset.cameras[lj]
        t_norm = T_rel[:3, 3].norm().item()
        print(f"  rigid GT cam{cam_i_id}↔cam{cam_j_id}: baseline={t_norm:.3f}m")

    return result


def rigid_constraint_loss(calib, rel_poses_gt: dict, device) -> torch.Tensor:
    """
    Penalize deviation of current inter-camera relative poses from GT.

    For each pair (li, lj), computes Frobenius norm of
      (inv(T_j_cur) @ T_i_cur) - T_rel_gt

    Gradient flows to rot/trans of both cameras in each pair, directly
    constraining their relative rotation AND translation.
    """
    if not rel_poses_gt:
        return torch.zeros((), device=device)

    cam_to_lidar_all = calib.get_all_cam_to_lidar()  # (C, 4, 4), grad-enabled
    losses = []

    for (li, lj), T_rel_gt in rel_poses_gt.items():
        T_i = cam_to_lidar_all[li]
        T_j = cam_to_lidar_all[lj]
        T_rel_cur = torch.linalg.inv(T_j) @ T_i
        diff = T_rel_cur - T_rel_gt
        losses.append(torch.norm(diff, 'fro'))

    return torch.stack(losses).mean()
