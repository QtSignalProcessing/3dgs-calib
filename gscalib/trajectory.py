"""
LiDAR/ego trajectory interpolation using SLERP (rotation) + lerp (translation).

Frames are indexed 0..T-1. Continuous-time queries (frame_idx + delta) interpolate
between adjacent frames.
"""

import torch


def quat_from_rotmat(R: torch.Tensor) -> torch.Tensor:
    """
    Convert (N, 3, 3) or (3, 3) rotation matrix to unit quaternion (w, x, y, z).

    Fully vectorized — no Python-level loops over batch dim.
    Python loops on GPU tensors cause repeated implicit .item() CUDA syncs
    which can leave CUDA in an inconsistent state and segfault when numpy
    subsequently tries large allocations.
    """
    if R.dim() == 2:
        R = R.unsqueeze(0)
        squeeze = True
    else:
        squeeze = False

    # Four candidate scale factors for the four branches of Shepperd's method
    trace = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]               # (N,)
    s0 = torch.sqrt((trace + 1.0).clamp(min=1e-10)) * 2          # branch 0: 4w
    s1 = torch.sqrt((1.0 + R[:, 0, 0] - R[:, 1, 1] - R[:, 2, 2]).clamp(min=1e-10)) * 2  # branch 1: 4x
    s2 = torch.sqrt((1.0 + R[:, 1, 1] - R[:, 0, 0] - R[:, 2, 2]).clamp(min=1e-10)) * 2  # branch 2: 4y
    s3 = torch.sqrt((1.0 + R[:, 2, 2] - R[:, 0, 0] - R[:, 1, 1]).clamp(min=1e-10)) * 2  # branch 3: 4z

    # Compute q for each branch
    q0 = torch.stack([0.25 * s0,
                      (R[:, 2, 1] - R[:, 1, 2]) / s0.clamp(1e-10),
                      (R[:, 0, 2] - R[:, 2, 0]) / s0.clamp(1e-10),
                      (R[:, 1, 0] - R[:, 0, 1]) / s0.clamp(1e-10)], dim=-1)

    q1 = torch.stack([(R[:, 2, 1] - R[:, 1, 2]) / s1.clamp(1e-10),
                      0.25 * s1,
                      (R[:, 0, 1] + R[:, 1, 0]) / s1.clamp(1e-10),
                      (R[:, 0, 2] + R[:, 2, 0]) / s1.clamp(1e-10)], dim=-1)

    q2 = torch.stack([(R[:, 0, 2] - R[:, 2, 0]) / s2.clamp(1e-10),
                      (R[:, 0, 1] + R[:, 1, 0]) / s2.clamp(1e-10),
                      0.25 * s2,
                      (R[:, 1, 2] + R[:, 2, 1]) / s2.clamp(1e-10)], dim=-1)

    q3 = torch.stack([(R[:, 1, 0] - R[:, 0, 1]) / s3.clamp(1e-10),
                      (R[:, 0, 2] + R[:, 2, 0]) / s3.clamp(1e-10),
                      (R[:, 1, 2] + R[:, 2, 1]) / s3.clamp(1e-10),
                      0.25 * s3], dim=-1)

    # Select branch based on which diagonal component is largest (all vectorized)
    branch = torch.where(trace > 0,
                         torch.zeros_like(trace, dtype=torch.long),
                         torch.where(R[:, 0, 0] > R[:, 1, 1],
                                     torch.where(R[:, 0, 0] > R[:, 2, 2],
                                                 torch.ones_like(trace, dtype=torch.long),
                                                 3 * torch.ones_like(trace, dtype=torch.long)),
                                     torch.where(R[:, 1, 1] > R[:, 2, 2],
                                                 2 * torch.ones_like(trace, dtype=torch.long),
                                                 3 * torch.ones_like(trace, dtype=torch.long))))

    # Vectorized selection among the four candidates
    branch_exp = branch.unsqueeze(-1).expand(-1, 4)
    q = torch.where(branch_exp == 0, q0,
        torch.where(branch_exp == 1, q1,
        torch.where(branch_exp == 2, q2, q3)))

    q = torch.nn.functional.normalize(q, dim=-1)
    if squeeze:
        q = q.squeeze(0)
    return q


def slerp(q0: torch.Tensor, q1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """
    Spherical linear interpolation between unit quaternions q0 and q1.
    Args:
        q0, q1: (4,) unit quaternions (w, x, y, z)
        t: scalar interpolation factor in [0, 1]
    Returns:
        (4,) interpolated unit quaternion
    """
    dot = (q0 * q1).sum().clamp(-1.0, 1.0)
    # Ensure shortest arc
    if dot < 0:
        q1 = -q1
        dot = -dot
    if dot > 0.9995:
        # Linear interpolation for near-identical quaternions
        result = q0 + t * (q1 - q0)
        return torch.nn.functional.normalize(result, dim=0)
    theta_0 = torch.acos(dot)
    theta = theta_0 * t
    sin_theta   = torch.sin(theta)
    sin_theta_0 = torch.sin(theta_0)
    s0 = torch.cos(theta) - dot * sin_theta / sin_theta_0.clamp(min=1e-10)
    s1 = sin_theta / sin_theta_0.clamp(min=1e-10)
    return (s0 * q0 + s1 * q1)


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert unit quaternion (w, x, y, z) to (3, 3) rotation matrix."""
    w, x, y, z = q[0], q[1], q[2], q[3]
    return torch.stack([
        1 - 2*(y*y + z*z),   2*(x*y - w*z),   2*(x*z + w*y),
        2*(x*y + w*z),   1 - 2*(x*x + z*z),   2*(y*z - w*x),
        2*(x*z - w*y),       2*(y*z + w*x),   1 - 2*(x*x + y*y),
    ]).reshape(3, 3)


class TrajectoryInterpolator:
    """
    Stores ego (LiDAR) poses and provides continuous-time interpolation.

    Poses are (T, 4, 4) SE3 matrices (ego-to-world / lidar-to-world).
    """

    def __init__(self, poses: torch.Tensor):
        """
        Args:
            poses: (T, 4, 4) ego-to-world transforms, one per frame
        """
        self.poses = poses                  # (T, 4, 4) on device
        # Pre-extract translations and quaternions for efficiency
        R = poses[:, :3, :3]               # (T, 3, 3)
        self.translations = poses[:, :3, 3]  # (T, 3)
        self.quaternions  = quat_from_rotmat(R)  # (T, 4)
        self.n_frames = poses.shape[0]

    def __call__(self, frame_idx: float, delta: torch.Tensor) -> torch.Tensor:
        """
        Interpolated ego-to-world SE3 at continuous frame index (frame_idx + delta).

        Args:
            frame_idx: integer frame index
            delta: scalar Tensor (differentiable temporal offset in frames)
        Returns:
            (4, 4) interpolated SE3 matrix
        """
        t_cont = frame_idx + delta.clamp(-0.5, 0.5)  # clamp temporal offset
        t0_idx = int(t_cont.detach().floor().clamp(0, self.n_frames - 2).item())
        t1_idx = t0_idx + 1
        alpha  = t_cont - t0_idx  # fractional part in [0, 1]

        q0 = self.quaternions[t0_idx]
        q1 = self.quaternions[t1_idx]
        t0 = self.translations[t0_idx]
        t1 = self.translations[t1_idx]

        q_interp = slerp(q0, q1, alpha)
        t_interp = (1.0 - alpha) * t0 + alpha * t1

        R_interp = quat_to_rotmat(q_interp)   # (3, 3)
        mat = torch.eye(4, device=self.poses.device, dtype=self.poses.dtype)
        mat[:3, :3] = R_interp
        mat[:3, 3]  = t_interp
        return mat
