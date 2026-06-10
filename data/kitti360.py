"""
Data loader for the KITTI-360 dataset.

Directory layout (relative to data_root):
    calibration/perspective.txt         cam00/01 intrinsics + stereo
    calibration/calib_cam_to_velo.txt   cam00_unrect → velodyne (3x4)
    calibration/calib_cam_to_pose.txt   camXX_unrect → pose sensor (3x4 each)
    calibration/image_02.yaml           fisheye cam02 MEI params
    calibration/image_03.yaml           fisheye cam03 MEI params
    {seq}/poses.txt                     T_world_from_cam00_rect per frame (3x4)
    data_2d_raw/{seq}/image_00/data_rect/{frame:010d}.png   left rect
    data_2d_raw/{seq}/image_01/data_rect/{frame:010d}.png   right rect
    data_2d_raw/{seq}/image_02/data_rgb/{frame:010d}.png    left fisheye
    data_2d_raw/{seq}/image_03/data_rgb/{frame:010d}.png    right fisheye
    data_3d_raw/{seq}/velodyne_points/data/{frame:010d}.bin Velodyne scan

Camera indices:
    0 = image_00  perspective, left  (pinhole, rectified)
    1 = image_01  perspective, right (pinhole, rectified)
    2 = image_02  fisheye, left      (MEI model → pre-undistorted)
    3 = image_03  fisheye, right     (MEI model → pre-undistorted)
"""

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch


# ---------------------------------------------------------------------------
# File parsers
# ---------------------------------------------------------------------------

def _parse_perspective(path: Path) -> dict:
    data = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or ':' not in line:
            continue
        key, _, val = line.partition(':')
        try:
            data[key.strip()] = list(map(float, val.split()))
        except ValueError:
            pass
    return data


def _parse_cam_to_velo(path: Path) -> np.ndarray:
    """3x4 → 4x4 float64."""
    vals = list(map(float, path.read_text().split()))
    T = np.eye(4, dtype=np.float64)
    T[:3, :] = np.array(vals).reshape(3, 4)
    return T


def _parse_cam_to_pose(path: Path) -> Dict[str, np.ndarray]:
    """Parse calib_cam_to_pose.txt → {camera_name: 4x4 matrix}."""
    result = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or ':' not in line:
            continue
        key, _, val = line.partition(':')
        vals = list(map(float, val.split()))
        if len(vals) == 12:
            T = np.eye(4, dtype=np.float64)
            T[:3, :] = np.array(vals).reshape(3, 4)
            result[key.strip()] = T
    return result


def _parse_mei_yaml(path: Path) -> dict:
    """Parse OpenCV MEI YAML calibration file."""
    data = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith('%') or line.startswith('model_type') or line.startswith('camera_name'):
            continue
        if ':' in line:
            key, _, val = line.partition(':')
            key = key.strip()
            val = val.strip()
            try:
                data[key] = float(val)
            except ValueError:
                pass
    return data


def _parse_poses(path: Path) -> dict:
    """Parse poses.txt → {frame_idx: T_world_from_cam00_rect (4x4)}."""
    poses = {}
    for line in path.read_text().splitlines():
        parts = line.split()
        if len(parts) < 13:
            continue
        idx = int(parts[0])
        T = np.eye(4, dtype=np.float64)
        T[:3, :] = np.array(list(map(float, parts[1:13]))).reshape(3, 4)
        poses[idx] = T
    return poses


def _interpolate_pose(poses: dict, frame_idx: int) -> np.ndarray:
    keys = sorted(poses.keys())
    if frame_idx in poses:
        return poses[frame_idx]
    lo = [k for k in keys if k < frame_idx]
    hi = [k for k in keys if k > frame_idx]
    if not lo:
        return poses[keys[0]]
    if not hi:
        return poses[keys[-1]]
    k0, k1 = lo[-1], hi[0]
    alpha = (frame_idx - k0) / (k1 - k0)
    T = poses[k0] + alpha * (poses[k1] - poses[k0])
    U, _, Vt = np.linalg.svd(T[:3, :3])
    T[:3, :3] = U @ Vt
    return T


# ---------------------------------------------------------------------------
# MEI undistortion
# ---------------------------------------------------------------------------

def _compute_mei_undistort_map(
    mei: dict,
    out_h: int,
    out_w: int,
    fov_deg: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Build cv2.remap maps and virtual pinhole K for a MEI fisheye camera.

    For each output pixel in the virtual pinhole image, back-project to a
    ray, then forward-project through the MEI model to find the source
    fisheye pixel.

    Returns:
        map_x, map_y  (float32, shape (out_h, out_w)) for cv2.remap
        K_out         (3x3 float32) virtual pinhole intrinsics
    """
    xi     = mei['xi']
    k1, k2 = mei['k1'], mei['k2']
    p1, p2 = mei['p1'], mei['p2']
    gam1   = mei['gamma1']
    gam2   = mei['gamma2']
    u0, v0 = mei['u0'], mei['v0']

    # Virtual pinhole K
    half_fov = np.radians(fov_deg / 2.0)
    f_out    = (out_w / 2.0) / np.tan(half_fov)
    cx_out   = out_w / 2.0
    cy_out   = out_h / 2.0
    K_out = np.array([[f_out, 0, cx_out],
                      [0, f_out, cy_out],
                      [0, 0, 1]], dtype=np.float32)

    # Grid of output pixels
    grid_v, grid_u = np.mgrid[0:out_h, 0:out_w].astype(np.float64)

    # Back-project output pixel to unit direction vector
    mx = (grid_u - cx_out) / f_out
    my = (grid_v - cy_out) / f_out
    norm = np.sqrt(mx**2 + my**2 + 1.0)
    mx_s = mx / norm
    my_s = my / norm
    mz_s = 1.0 / norm

    # MEI forward projection: unit sphere → mirror plane
    mp_x = mx_s / (mz_s + xi)
    mp_y = my_s / (mz_s + xi)

    # Radial + tangential distortion
    r2 = mp_x**2 + mp_y**2
    radial  = 1.0 + k1 * r2 + k2 * r2**2
    mp_x_d  = mp_x * radial + 2*p1*mp_x*mp_y + p2*(r2 + 2*mp_x**2)
    mp_y_d  = mp_y * radial + p1*(r2 + 2*mp_y**2) + 2*p2*mp_x*mp_y

    # Apply fisheye camera matrix → source pixel
    map_x = (gam1 * mp_x_d + u0).astype(np.float32)
    map_y = (gam2 * mp_y_d + v0).astype(np.float32)

    return map_x, map_y, K_out


# ---------------------------------------------------------------------------
# Voxel downsampling
# ---------------------------------------------------------------------------

def voxel_downsample(points: np.ndarray, voxel_size: float) -> np.ndarray:
    voxel_idx = np.floor(points / voxel_size).astype(np.int64)
    vmin = voxel_idx.min(axis=0)
    voxel_idx -= vmin
    sz = voxel_idx.max(axis=0) + 1
    keys = (voxel_idx[:, 0] * (sz[1] * sz[2])
            + voxel_idx[:, 1] * sz[2]
            + voxel_idx[:, 2])
    _, first_idx = np.unique(keys, return_index=True)
    return points[first_idx].astype(np.float32)


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class KITTI360Dataset:
    """
    Loads KITTI-360 data for 3DGS-Calib.

    Coordinate convention:
      cam_to_lidar_init[i] = T_velo_from_cam_i   (cam → velodyne frame)
      lidar_poses[t]       = T_world_from_velo at timestep t
    """

    FISHEYE_CAMS = {2, 3}   # camera IDs that use MEI model

    def __init__(
        self,
        data_root: str,
        sequence: str = "2013_05_28_drive_0000_sync",
        cameras: Optional[List[int]] = None,
        n_frames: Optional[int] = None,
        frame_start: int = 0,
        frame_stride: int = 1,
        image_crop_top: float = 0.0,
        max_lidar_range: float = 60.0,
        load_size: Optional[Tuple[int, int]] = None,
        fisheye_fov_deg: float = 140.0,
        fisheye_out_size: int = 700,
    ):
        self.data_root       = Path(data_root)
        self.sequence        = sequence
        self.cameras         = cameras if cameras is not None else [0, 1, 2, 3]
        self.image_crop_top  = image_crop_top
        self.max_lidar_range = max_lidar_range
        self.frame_stride    = frame_stride
        self.fisheye_fov_deg = fisheye_fov_deg
        self.fisheye_out_h   = fisheye_out_size
        self.fisheye_out_w   = fisheye_out_size

        # Frame list from available perspective images
        img_dir     = self.data_root / "data_2d_raw" / sequence / "image_00" / "data_rect"
        all_frames  = sorted(int(p.stem) for p in img_dir.glob("*.png"))
        all_frames  = [f for f in all_frames if f >= frame_start]
        all_frames  = all_frames[::frame_stride]
        if n_frames is not None:
            all_frames = all_frames[:n_frames]
        self.frame_list = all_frames
        self.n_frames   = len(self.frame_list)

        # Perspective image dimensions (from calibration)
        calib          = _parse_perspective(self.data_root / "calibration" / "perspective.txt")
        orig_w, orig_h = int(calib["S_rect_00"][0]), int(calib["S_rect_00"][1])
        self.orig_h    = orig_h
        self.orig_w    = orig_w
        self.crop_row  = int(orig_h * image_crop_top)
        self.crop_h    = orig_h - self.crop_row
        if load_size is not None:
            self.load_h, self.load_w = load_size
        else:
            self.load_h, self.load_w = self.crop_h, orig_w

        self._calib = calib
        self._all_poses = _parse_poses(self.data_root / sequence / "poses.txt")

        self._load_calibrations()

    # ------------------------------------------------------------------
    # Calibration
    # ------------------------------------------------------------------

    def _load_calibrations(self):
        calib     = self._calib
        data_root = self.data_root

        # --- Perspective intrinsics (cam00 and cam01) ---
        scale_w = self.load_w / self.orig_w
        scale_h = self.load_h / self.crop_h
        persp_K = {}
        for cid, cname in [(0, "00"), (1, "01")]:
            P     = np.array(calib[f"P_rect_{cname}"]).reshape(3, 4)
            fx, fy, cx, cy = P[0,0], P[1,1], P[0,2], P[1,2]
            K = np.array([
                [fx * scale_w, 0,            cx * scale_w],
                [0,            fy * scale_h, (cy - self.crop_row) * scale_h],
                [0,            0,            1],
            ], dtype=np.float32)
            persp_K[cid] = torch.from_numpy(K)

        # --- Raw cam00 unrectified → velo (for pose chain) ---
        T_cam00_to_velo = _parse_cam_to_velo(
            data_root / "calibration" / "calib_cam_to_velo.txt"
        )  # 4x4, unrectified cam00 → velo

        # --- Rectification rotation for perspective cams ---
        R_rect_00 = np.array(calib["R_rect_00"]).reshape(3, 3)
        R_rect_01 = np.array(calib["R_rect_01"]).reshape(3, 3)

        # T_velo_from_cam00_rect:  x_velo = R_cv @ R_rect00^T @ x_rect + t_cv
        R_cv = T_cam00_to_velo[:3, :3]
        t_cv = T_cam00_to_velo[:3, 3]
        T_velo_cam00_rect = np.eye(4, dtype=np.float64)
        T_velo_cam00_rect[:3, :3] = R_cv @ R_rect_00.T
        T_velo_cam00_rect[:3,  3] = t_cv

        # T_velo_from_cam01_rect  (via stereo extrinsic in perspective.txt)
        R_01 = np.array(calib["R_01"]).reshape(3, 3)
        T_01 = np.array(calib["T_01"])
        T_cam00_from_cam01_rect = np.eye(4, dtype=np.float64)
        T_cam00_from_cam01_rect[:3, :3] = R_01.T @ R_rect_01.T
        T_cam00_from_cam01_rect[:3,  3] = -R_01.T @ T_01
        T_velo_cam01_rect = T_cam00_to_velo @ T_cam00_from_cam01_rect

        persp_extr = {0: T_velo_cam00_rect, 1: T_velo_cam01_rect}

        # --- Fisheye cameras: extrinsics via pose sensor chain ---
        cam_to_pose = _parse_cam_to_pose(
            data_root / "calibration" / "calib_cam_to_pose.txt"
        )
        T_cam00_to_pose = cam_to_pose["image_00"]
        # T_velo_from_pose = T_cam00_to_velo @ inv(T_cam00_to_pose)
        T_velo_from_pose = T_cam00_to_velo @ np.linalg.inv(T_cam00_to_pose)

        fisheye_extr = {}
        fisheye_K    = {}
        self._fisheye_maps = {}  # cam_id → (map_x, map_y)

        for cid, cname in [(2, "image_02"), (3, "image_03")]:
            yaml_path = data_root / "calibration" / f"{cname}.yaml"
            mei = _parse_mei_yaml(yaml_path)

            # Extrinsic
            T_cam_to_pose = cam_to_pose[cname]
            fisheye_extr[cid] = T_velo_from_pose @ T_cam_to_pose

            # Undistortion map and virtual K
            map_x, map_y, K_out = _compute_mei_undistort_map(
                mei,
                out_h    = self.fisheye_out_h,
                out_w    = self.fisheye_out_w,
                fov_deg  = self.fisheye_fov_deg,
            )
            self._fisheye_maps[cid] = (map_x, map_y)
            fisheye_K[cid] = torch.from_numpy(K_out)

        # --- Assemble cam_to_lidar_init (C, 4, 4) ---
        all_extr = {**persp_extr, **fisheye_extr}
        self.intrinsics = []
        self.cam_to_lidar_init = []
        for cid in self.cameras:
            self.intrinsics.append(persp_K[cid] if cid in persp_K else fisheye_K[cid])
            self.cam_to_lidar_init.append(
                torch.from_numpy(all_extr[cid].astype(np.float32))
            )
        self.cam_to_lidar_init = torch.stack(self.cam_to_lidar_init, dim=0)  # (C, 4, 4)

        # --- LiDAR poses T_world_from_velo (N, 4, 4) ---
        T_cam00_rect_from_velo = np.linalg.inv(T_velo_cam00_rect)
        lidar_poses = []
        for fi in self.frame_list:
            T_world_cam = _interpolate_pose(self._all_poses, fi)
            lidar_poses.append((T_world_cam @ T_cam00_rect_from_velo).astype(np.float32))

        T0_inv = np.linalg.inv(lidar_poses[0])
        lidar_poses = [T0_inv @ T for T in lidar_poses]
        self.lidar_poses = torch.from_numpy(np.stack(lidar_poses, axis=0))  # (N,4,4)

    # ------------------------------------------------------------------
    # LiDAR accumulation
    # ------------------------------------------------------------------

    def accumulate_lidar(self, voxel_size: float = 0.05, max_range: float = None) -> torch.Tensor:
        if max_range is None:
            max_range = self.max_lidar_range
        pre_voxel = max(voxel_size * 2.0, 0.05)
        all_pts   = []
        lidar_dir = (self.data_root / "data_3d_raw" / self.sequence
                     / "velodyne_points" / "data")
        for i, fi in enumerate(self.frame_list):
            path = lidar_dir / f"{fi:010d}.bin"
            if not path.exists():
                continue
            pts = np.fromfile(str(path), dtype=np.float32).reshape(-1, 4)
            xyz = pts[:, :3]
            r   = np.linalg.norm(xyz, axis=1)
            xyz = xyz[(r > 0.5) & (r < max_range)]
            T   = self.lidar_poses[i].numpy()
            xyz_w = (T[:3, :3] @ xyz.T).T + T[:3, 3]
            xyz_w = xyz_w[xyz_w[:, 2] > -5.0]
            xyz_w = voxel_downsample(xyz_w, pre_voxel)
            all_pts.append(xyz_w)
        all_pts = np.concatenate(all_pts, axis=0)
        return torch.from_numpy(voxel_downsample(all_pts, voxel_size))

    # ------------------------------------------------------------------
    # Image loading
    # ------------------------------------------------------------------

    def load_image(self, frame_idx: int, cam_local_idx: int) -> torch.Tensor:
        cam_id = self.cameras[cam_local_idx]
        fi     = self.frame_list[frame_idx]

        if cam_id in self.FISHEYE_CAMS:
            cam_dir  = f"image_{cam_id:02d}"
            img_path = str(
                self.data_root / "data_2d_raw" / self.sequence
                / cam_dir / "data_rgb" / f"{fi:010d}.png"
            )
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"Fisheye image not found: {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            map_x, map_y = self._fisheye_maps[cam_id]
            img = cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR,
                            borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        else:
            cam_dir  = f"image_{cam_id:02d}"
            img_path = str(
                self.data_root / "data_2d_raw" / self.sequence
                / cam_dir / "data_rect" / f"{fi:010d}.png"
            )
            img = cv2.imread(img_path)
            if img is None:
                raise FileNotFoundError(f"Image not found: {img_path}")
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = img[self.crop_row:, :, :]
            if (self.load_h, self.load_w) != (img.shape[0], img.shape[1]):
                img = cv2.resize(img, (self.load_w, self.load_h))

        return torch.from_numpy(img.astype(np.float32) / 255.0)

    # ------------------------------------------------------------------
    # Accessors
    # ------------------------------------------------------------------

    def get_intrinsics(self, cam_local_idx: int) -> torch.Tensor:
        return self.intrinsics[cam_local_idx]

    def image_size(self) -> Tuple[int, int]:
        """Returns (H, W) — perspective crop size (used for display only)."""
        return (self.load_h, self.load_w)

    def image_size_for_cam(self, cam_local_idx: int) -> Tuple[int, int]:
        """Returns (H, W) for the given camera index."""
        cam_id = self.cameras[cam_local_idx]
        if cam_id in self.FISHEYE_CAMS:
            return (self.fisheye_out_h, self.fisheye_out_w)
        return (self.load_h, self.load_w)

    def get_ego_mask(self, cam_local_idx: int):
        return None
