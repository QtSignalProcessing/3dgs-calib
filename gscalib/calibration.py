"""
Per-camera spatial (SE3) and temporal (scalar offset) calibration parameters.

Spatial extrinsic: T_lidar_cam  (maps points from camera frame to LiDAR frame)
  Camera-to-world pose = T_world_lidar(t + delta) @ T_lidar_cam

Rotation is parameterized as a 6D continuous representation (first two columns
of the rotation matrix), which avoids gimbal lock and has smooth gradients.
"""

import torch
import torch.nn as nn


def rot6d_to_rotmat(r6d: torch.Tensor) -> torch.Tensor:
    """
    Convert 6D rotation representation to 3x3 rotation matrix.
    Zhou et al. "On the Continuity of Rotation Representations in Neural Networks", CVPR 2019.
    Args:
        r6d: (..., 6)
    Returns:
        rotmat: (..., 3, 3)
    """
    a1 = r6d[..., :3]
    a2 = r6d[..., 3:]
    b1 = nn.functional.normalize(a1, dim=-1)
    b2 = nn.functional.normalize(a2 - (b1 * a2).sum(-1, keepdim=True) * b1, dim=-1)
    b3 = torch.cross(b1, b2, dim=-1)
    return torch.stack([b1, b2, b3], dim=-1)  # (..., 3, 3)


def se3_to_mat44(R: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Construct 4x4 SE3 matrix from (3,3) rotation and (3,) translation."""
    mat = torch.eye(4, device=R.device, dtype=R.dtype)
    mat[:3, :3] = R
    mat[:3, 3]  = t
    return mat


class CalibrationModel(nn.Module):
    """
    Learnable spatial and temporal calibration per camera.

    Spatial: T_lidar_cam = [R_lidar_cam | t_lidar_cam]
      where R is parameterized as 6D continuous representation.
    Temporal: delta_t in units of frame indices (fractional frames).
    """

    def __init__(self, n_cameras: int, init_cam_to_lidar: torch.Tensor):
        """
        Args:
            n_cameras: number of cameras
            init_cam_to_lidar: (n_cameras, 4, 4) initial camera-to-lidar transforms
        """
        super().__init__()
        self.n_cameras = n_cameras

        # Extract initial rotation (as 6D) and translation
        R_init = init_cam_to_lidar[:, :3, :3]  # (C, 3, 3)
        t_init = init_cam_to_lidar[:, :3, 3]   # (C, 3)

        # 6D rotation: first two columns of R
        r6d_init = torch.cat([R_init[:, :, 0], R_init[:, :, 1]], dim=-1)  # (C, 6)

        self.rot6d = nn.Parameter(r6d_init.clone())       # (C, 6)
        self.trans = nn.Parameter(t_init.clone())          # (C, 3)
        self.delta_t = nn.Parameter(torch.zeros(n_cameras))  # temporal offset (frames)

    def get_cam_to_lidar(self, cam_idx: int) -> torch.Tensor:
        """Returns (4, 4) camera-to-lidar SE3 matrix for camera cam_idx."""
        R = rot6d_to_rotmat(self.rot6d[cam_idx])   # (3, 3)
        t = self.trans[cam_idx]                      # (3,)
        return se3_to_mat44(R, t)                    # (4, 4)

    def get_all_cam_to_lidar(self) -> torch.Tensor:
        """Returns (C, 4, 4) SE3 matrices for all cameras."""
        R = rot6d_to_rotmat(self.rot6d)             # (C, 3, 3)
        t = self.trans                               # (C, 3)
        C = self.n_cameras
        mats = torch.eye(4, device=R.device).unsqueeze(0).expand(C, -1, -1).clone()
        mats[:, :3, :3] = R
        mats[:, :3, 3]  = t
        return mats

    def get_delta_t(self, cam_idx: int) -> torch.Tensor:
        return self.delta_t[cam_idx]
