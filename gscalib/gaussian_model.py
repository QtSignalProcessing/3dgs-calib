"""
Gaussian NGP model: 3D Gaussian Splatting with Instant-NGP parameter prediction.

LiDAR positions are fixed. A hash grid + MLP predicts per-Gaussian
color (as SH coefficients), opacity, scale, and rotation from 3D position.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from .hash_encoder import MultiResHashGrid

# C0 constant from gsplat SH evaluation; color = C0 * dc_coeff + higher_order
_SH_C0 = 0.28209479177387814


class GaussianNGP(nn.Module):
    def __init__(
        self,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 19,
        base_resolution: int = 16,
        max_resolution: int = 2048,
        hidden_dim: int = 64,
        n_hidden_layers: int = 2,
        sh_degree: int = 3,
    ):
        super().__init__()

        self.sh_degree = sh_degree
        self.n_sh = (sh_degree + 1) ** 2  # number of SH bands (16 for degree 3)

        self.hash_grid = MultiResHashGrid(
            n_levels=n_levels,
            n_features_per_level=n_features_per_level,
            log2_hashmap_size=log2_hashmap_size,
            base_resolution=base_resolution,
            max_resolution=max_resolution,
        )
        in_dim = n_levels * n_features_per_level

        # Shared MLP trunk
        layers = []
        cur_dim = in_dim
        for _ in range(n_hidden_layers):
            layers += [nn.Linear(cur_dim, hidden_dim), nn.ReLU(inplace=True)]
            cur_dim = hidden_dim
        self.mlp = nn.Sequential(*layers)

        # Output heads
        # head_color outputs raw SH coefficients (N, n_sh*3) → reshaped to (N, n_sh, 3)
        # No sigmoid; gsplat evaluates SH and we clamp the rendered output to [0,1]
        self.head_color    = nn.Linear(hidden_dim, self.n_sh * 3)
        self.head_opacity  = nn.Linear(hidden_dim, 1)
        self.head_scale    = nn.Linear(hidden_dim, 3)
        self.head_rotation = nn.Linear(hidden_dim, 4)

        # SH DC init: C0 * dc = 0.5 (neutral gray) → dc = 0.5 / C0 ≈ 1.77
        # DC coefficients are the first 3 outputs (R, G, B for band-0)
        nn.init.constant_(self.head_color.bias, 0.0)
        self.head_color.bias.data[:3] = 0.5 / _SH_C0

        # Legacy mode: old checkpoints used sigmoid(head_color) → (N,3) RGB.
        # Set to True via model.legacy_color = True when loading old checkpoints.
        self.legacy_color = False
        # Scale: initial ≈ 0.05m → softplus bias = log(exp(0.05)-1) ≈ -2.94
        nn.init.constant_(self.head_scale.bias, -2.94)
        # Opacity: initial ≈ 0.5 → sigmoid(0) = 0.5; keep default bias=0.
        # Explicitly set to 0 to avoid the optimizer collapsing opacities to near-zero
        # when calibration is wrong (perturb mode failure mode).
        nn.init.constant_(self.head_opacity.bias, 0.0)

        # The following buffers are derived from LiDAR data at runtime and must NOT
        # be saved in checkpoints (persistent=False). They are always re-populated
        # by set_positions / set_bbox / set_max_scale after loading a checkpoint.
        self.register_buffer("max_scale", torch.tensor(0.3),     persistent=False)
        self.register_buffer("bbox_min",  torch.zeros(3),        persistent=False)
        self.register_buffer("bbox_max",  torch.ones(3),         persistent=False)
        self.register_buffer("positions", torch.zeros(0, 3),     persistent=False)

    # ------------------------------------------------------------------
    # State setters called by the training loop
    # ------------------------------------------------------------------

    def set_positions(self, positions: torch.Tensor):
        self.positions = positions.to(self.bbox_min.device)

    def set_bbox(self, bbox_min: torch.Tensor, bbox_max: torch.Tensor):
        self.bbox_min = bbox_min.to(self.bbox_min.device)
        self.bbox_max = bbox_max.to(self.bbox_max.device)

    def set_max_scale(self, voxel_size: float):
        """
        Clamp Gaussian scale to 1.5 × voxel_size.
        Keeps projected radius ≤ ~75px at 2m depth (within 4 tiles), preventing
        the isect_tiles buffer from exploding for near-field Gaussians.
        """
        self.max_scale = torch.tensor(voxel_size * 1.5, device=self.max_scale.device)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, viewmat: torch.Tensor = None, K: torch.Tensor = None,
                img_h: int = None, img_w: int = None,
                max_visible: int = 200_000):
        """
        Returns per-Gaussian parameters.

        Args:
            viewmat:     (4, 4) world-to-camera for frustum culling
            K:           (3, 3) camera intrinsics
            img_h/img_w: image size
            max_visible: subsample to at most this many visible Gaussians per step.
                         Acts as stochastic mini-batch over the scene; keeps GPU
                         memory bounded regardless of total point count.

        Returns:
            means:      (N, 3)
            colors:     (N, n_sh, 3)  raw SH coefficients (n_sh = (sh_degree+1)^2)
            opacities:  (N,)    [0, 1]
            scales:     (N, 3)  linear scale in metres (passed directly to gsplat)
            quats:      (N, 4)  unit quaternion wxyz
            scales_raw: (N, 3)  linear scale in metres (for regularisation)
        """
        pos = self.positions

        if viewmat is not None and K is not None and img_h is not None:
            mask    = self._frustum_mask(pos, viewmat, K, img_h, img_w)
            pos_vis = pos[mask]
        else:
            pos_vis = pos

        # Random subsample to cap memory: every step sees a different random subset
        # (stochastic gradient estimate — all points are covered over many steps)
        if max_visible > 0 and len(pos_vis) > max_visible:
            idx     = torch.randperm(len(pos_vis), device=pos_vis.device)[:max_visible]
            pos_vis = pos_vis[idx]

        enc = self.hash_grid(pos_vis, self.bbox_min, self.bbox_max)
        h   = self.mlp(enc)

        if self.legacy_color:
            # Old checkpoints: head_color → 3 outputs → sigmoid → (N, 3) RGB
            colors = torch.sigmoid(self.head_color(h))
        else:
            # SH coefficients: (N, n_sh*3) → (N, n_sh, 3); no activation
            colors = self.head_color(h).reshape(-1, self.n_sh, 3)
        opacities  = torch.sigmoid(self.head_opacity(h)).squeeze(-1)

        # Scale: softplus → clamp to max_scale.
        # gsplat rasterization expects LINEAR scales (it does NOT apply exp internally;
        # the strategy layer does torch.exp(params["scales"]) before calling rasterization).
        scales_raw = F.softplus(self.head_scale(h)) + 1e-6
        scales_raw = scales_raw.clamp(max=self.max_scale.item())
        scales     = scales_raw  # linear metres, as gsplat expects

        quats = F.normalize(self.head_rotation(h), dim=-1)

        return pos_vis, colors, opacities, scales, quats, scales_raw

    # ------------------------------------------------------------------
    # Frustum culling
    # ------------------------------------------------------------------

    @torch.no_grad()
    def _frustum_mask(self, pos: torch.Tensor, viewmat: torch.Tensor,
                      K: torch.Tensor, img_h: int, img_w: int,
                      margin: float = 1.1) -> torch.Tensor:
        """Boolean mask: True for points inside the camera frustum (+ small margin)."""
        R = viewmat[:3, :3]
        t = viewmat[:3, 3]
        pos_cam = (pos @ R.T) + t          # (N, 3) in camera frame
        z = pos_cam[:, 2]
        # min_depth=2m: a 0.075m Gaussian at 2m projects to ~37px radius (~17 tiles)
        # vs. at 0.1m it would be 750px (whole image) → billions of tile entries
        valid = z > 2.0

        fx, fy = K[0, 0].item(), K[1, 1].item()
        cx, cy = K[0, 2].item(), K[1, 2].item()
        z_safe = z.clamp(min=1e-4)
        u = pos_cam[:, 0] / z_safe * fx + cx
        v = pos_cam[:, 1] / z_safe * fy + cy

        pad_x = img_w * (margin - 1) / 2
        pad_y = img_h * (margin - 1) / 2
        valid = valid & (u > -pad_x) & (u < img_w + pad_x)
        valid = valid & (v > -pad_y) & (v < img_h + pad_y)
        return valid
