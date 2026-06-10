"""
Multi-resolution hash grid encoder — fully vectorized PyTorch implementation.

Replaces the original nested-loop version (128 autograd nodes → ~14 GB graph)
with a vectorized version that computes all 8 trilinear corners in one batch
(~48 autograd nodes → ~200 MB graph for the same input size).

Reference: Müller et al. "Instant Neural Graphics Primitives", SIGGRAPH 2022.
"""

import numpy as np
import torch
import torch.nn as nn


# Spatial hash primes (same as Instant-NGP)
_PI1 = 1
_PI2 = 2654435761
_PI3 = 805459861

# Pre-build the 8 corner offsets once: shape (8, 3) with values 0 or 1
_CORNER_OFFSETS = torch.tensor(
    [[i, j, k] for i in range(2) for j in range(2) for k in range(2)],
    dtype=torch.long,
)  # (8, 3)


class MultiResHashGrid(nn.Module):
    def __init__(
        self,
        n_levels: int = 16,
        n_features_per_level: int = 2,
        log2_hashmap_size: int = 19,
        base_resolution: int = 16,
        max_resolution: int = 2048,
    ):
        super().__init__()
        self.n_levels = n_levels
        self.n_features_per_level = n_features_per_level
        self.output_dim = n_levels * n_features_per_level
        self.T = 2 ** log2_hashmap_size

        b = np.exp(np.log(max_resolution / base_resolution) / (n_levels - 1))
        self.resolutions = [int(np.floor(base_resolution * b**i)) for i in range(n_levels)]

        self.embeddings = nn.ModuleList([
            nn.Embedding(self.T, n_features_per_level)
            for _ in range(n_levels)
        ])
        for emb in self.embeddings:
            nn.init.uniform_(emb.weight, -1e-4, 1e-4)

    # ------------------------------------------------------------------
    # Vectorized hash: all 8 corners of all N points in one call
    # ------------------------------------------------------------------

    def _hash_corners(self, corners: torch.Tensor) -> torch.Tensor:
        """
        Args:
            corners: (N, 8, 3) integer grid coordinates
        Returns:
            (N, 8) hash indices in [0, T)
        """
        x = corners[..., 0]   # (N, 8)
        y = corners[..., 1]
        z = corners[..., 2]
        return ((x * _PI1) ^ (y * _PI2) ^ (z * _PI3)) % self.T

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(self, x: torch.Tensor, bbox_min: torch.Tensor, bbox_max: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:        (N, 3) world-space positions
            bbox_min: (3,) scene bounding-box minimum
            bbox_max: (3,) scene bounding-box maximum
        Returns:
            (N, n_levels * n_features_per_level) encoded features
        """
        device = x.device
        offsets = _CORNER_OFFSETS.to(device)   # (8, 3)

        # Normalise to [0, 1]
        span   = (bbox_max - bbox_min).clamp(min=1e-6)
        x_norm = ((x - bbox_min) / span).clamp(0.0, 1.0)   # (N, 3)

        level_features = []

        for level, res in enumerate(self.resolutions):
            # Continuous grid coords in [0, res-1]
            xg  = x_norm * (res - 1)              # (N, 3)
            x0  = xg.long().clamp(0, res - 1)     # (N, 3) floor corner
            xd  = xg - x0.float()                  # (N, 3) fractional parts

            # --- All 8 corners at once ---
            # corners: (N, 8, 3) — broadcast x0 + offsets
            x0_exp  = x0.unsqueeze(1).expand(-1, 8, -1)       # (N, 8, 3)
            corners = (x0_exp + offsets.unsqueeze(0)).clamp(0, res - 1)  # (N, 8, 3)

            # --- Hash all 8 corners at once ---
            idx = self._hash_corners(corners)      # (N, 8)

            # --- Lookup features for all corners ---
            # Flatten to (N*8,) for embedding, then reshape back
            feats = self.embeddings[level](idx.reshape(-1)).reshape(
                x.shape[0], 8, self.n_features_per_level
            )  # (N, 8, F)

            # --- Trilinear interpolation weights ---
            # Each corner weight = product of (xd or 1-xd) along each axis
            # offsets[:,i] is 0 → weight = (1-xd[:,i]), 1 → weight = xd[:,i]
            # offsets: (8, 3), xd: (N, 3)
            w_per_axis = torch.where(
                offsets.bool().unsqueeze(0),         # (1, 8, 3) mask
                xd.unsqueeze(1).expand(-1, 8, -1),   # (N, 8, 3) xd for offset=1
                1.0 - xd.unsqueeze(1).expand(-1, 8, -1),  # 1-xd for offset=0
            )  # (N, 8, 3)
            weights = w_per_axis.prod(dim=-1)        # (N, 8)

            # Weighted sum over 8 corners → (N, F)
            feat = (weights.unsqueeze(-1) * feats).sum(dim=1)
            level_features.append(feat)

        return torch.cat(level_features, dim=-1)    # (N, L*F)
