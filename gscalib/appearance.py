"""
Per-camera appearance model: learnable 3×3 color affine + bias.

Corrects for exposure/white-balance differences across cameras.
Applied as: corrected = (rendered @ A^T + b).clamp(0, 1)

Regularized toward identity (A=I, b=0) via L2 loss.
"""

import torch
import torch.nn as nn


class AppearanceModel(nn.Module):
    def __init__(self, n_cameras: int):
        super().__init__()
        # A: (C, 3, 3) color transform; b: (C, 3) additive bias
        self.A = nn.Parameter(torch.eye(3).unsqueeze(0).repeat(n_cameras, 1, 1))
        self.b = nn.Parameter(torch.zeros(n_cameras, 3))
        self._eye = None  # cached identity for reg_loss

    def apply(self, rendered: torch.Tensor, cam_idx: int) -> torch.Tensor:
        """Apply per-camera affine to rendered image (H, W, 3) → (H, W, 3)."""
        A = self.A[cam_idx]  # (3, 3)
        b = self.b[cam_idx]  # (3,)
        return (rendered @ A.T + b).clamp(0.0, 1.0)

    def reg_loss(self) -> torch.Tensor:
        """L2 regularization toward identity transform."""
        if self._eye is None or self._eye.device != self.A.device:
            self._eye = torch.eye(3, device=self.A.device)
        return ((self.A - self._eye) ** 2).mean() + (self.b ** 2).mean()
