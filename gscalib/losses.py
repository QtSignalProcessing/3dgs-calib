"""
Loss functions for 3DGS-Calib.

  L_total = L_photo + lambda_scale * L_scale + lambda_depth * L_depth
  L_photo = (1 - lambda_ssim) * L1 + lambda_ssim * L_DSSIM
  L_scale = sum_m ||s_m - s_tilde_m||_1   (s_tilde = per-axis mean scale)
  L_depth = mean L1 between rendered expected-depth and projected LiDAR depth
"""

import torch
import torch.nn.functional as F
from pytorch_msssim import ssim


def photometric_loss(
    rendered: torch.Tensor,
    target: torch.Tensor,
    lambda_ssim: float = 0.2,
    mask: torch.Tensor = None,
) -> torch.Tensor:
    """
    Args:
        rendered:    (H, W, 3) rendered image in [0, 1]
        target:      (H, W, 3) ground-truth image in [0, 1]
        lambda_ssim: weight for D-SSIM term
        mask:        (H, W) bool, True = invalid pixels to ignore (ego vehicle, sky).
                     L1 is computed only on valid pixels; for SSIM the masked region
                     in rendered is replaced with target so it contributes zero loss.
    Returns:
        scalar loss
    """
    if mask is not None:
        valid = ~mask  # (H, W) True = valid
        l1 = torch.abs(rendered[valid] - target[valid]).mean()
        # Replace masked pixels with GT before SSIM so they contribute nothing
        rendered_ssim = rendered.clone()
        rendered_ssim[mask] = target[mask]
        r = rendered_ssim.permute(2, 0, 1).unsqueeze(0)
    else:
        l1 = torch.abs(rendered - target).mean()
        r = rendered.permute(2, 0, 1).unsqueeze(0)

    # ssim expects (B, C, H, W)
    t = target.permute(2, 0, 1).unsqueeze(0)
    ssim_val = ssim(r, t, data_range=1.0, size_average=True)
    d_ssim   = (1.0 - ssim_val) / 2.0

    return (1.0 - lambda_ssim) * l1 + lambda_ssim * d_ssim


def scale_regularization_loss(scales_raw: torch.Tensor) -> torch.Tensor:
    """
    Penalize anisotropic Gaussians by pulling each scale toward the
    per-axis mean scale.

    Args:
        scales_raw: (N, 3) positive scale values (NOT log-space)
    Returns:
        scalar loss
    """
    s_mean = scales_raw.mean(dim=0, keepdim=True)  # (1, 3) per-axis mean
    return (scales_raw - s_mean).abs().sum(dim=-1).mean()


def lidar_depth_loss(
    rendered_depth: torch.Tensor,
    world_pts: torch.Tensor,
    viewmat: torch.Tensor,
    K: torch.Tensor,
    img_h: int,
    img_w: int,
) -> torch.Tensor:
    """
    Sparse L1 depth loss: sample rendered expected-depth at LiDAR-projected pixel
    locations and compare with the true LiDAR depth.

    Args:
        rendered_depth: (H, W) expected depth from gsplat render_mode "RGB+ED"
        world_pts:      (M, 3) LiDAR points in world frame (frustum-culled subset)
        viewmat:        (4, 4) world-to-camera transform
        K:              (3, 3) camera intrinsics (adjusted for image crop)
        img_h, img_w:   image dimensions
    Returns:
        scalar L1 loss (zero if no LiDAR points project into the image)
    """
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    pts_cam = (world_pts @ R.T) + t  # (M, 3) in camera frame
    # Detach z: LiDAR depth is ground-truth, not a learnable quantity.
    # Without detach, z also depends on calib (viewmat), and optimizer can
    # "cheat" by rotating the camera so rendered_depth and z move together,
    # reducing the loss while making calibration worse.
    z = pts_cam[:, 2].detach()

    valid = z > 0.5
    if not valid.any():
        return world_pts.new_zeros(())
    pts_cam = pts_cam[valid]
    z = z[valid]

    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    # Keep u,v as float — gradient flows through projection coordinates back to
    # calibration params. Using .long() + integer indexing kills this gradient path,
    # causing the loss to only train scene depth without constraining calibration.
    u = pts_cam[:, 0] / z * fx + cx   # (M,) float, grad w.r.t. calibration
    v = pts_cam[:, 1] / z * fy + cy   # (M,) float, grad w.r.t. calibration

    in_bounds = (u >= 0) & (u < img_w) & (v >= 0) & (v < img_h)
    if not in_bounds.any():
        return world_pts.new_zeros(())
    u, v, z = u[in_bounds], v[in_bounds], z[in_bounds]

    # Bilinear sampling: differentiable w.r.t. (u,v) → gradient reaches calibration.
    # grid_sample expects coords in [-1,1] and input (N,C,H,W).
    u_norm = (u / (img_w - 1)) * 2.0 - 1.0  # [-1, 1]
    v_norm = (v / (img_h - 1)) * 2.0 - 1.0
    grid = torch.stack([u_norm, v_norm], dim=-1).unsqueeze(0).unsqueeze(0)  # (1,1,M,2)
    depth_in = rendered_depth.unsqueeze(0).unsqueeze(0)  # (1,1,H,W)
    pred_z = F.grid_sample(depth_in, grid, mode='bilinear',
                           align_corners=True, padding_mode='border')
    pred_z = pred_z.squeeze()  # (M,)
    return F.l1_loss(pred_z, z)
