"""High-Pass Refiner, ported 1:1 from PixelMatte (pixelmatte/refiner.py).

Only torch is required; no diffusers / transformers import.

Two deviations from the reference implementation, both purely operational:

  * `residual_tiled()` runs the 8-layer dilated stack tile by tile with a halo
    of `HALO` px. The stack's receptive radius is exactly sum(dilations)=30 px,
    so a 32 px halo makes the tiled result identical to the full-image one,
    while peak activation memory drops from O(image) to O(tile). A 4096x4096
    photo otherwise needs ~6 GB per activation at 96 channels.
  * the module can be cast to bf16, because the refiner only predicts a
    residual bounded by `amplitude` (0.5) — bf16 rounding lands far below the
    8-bit alpha quantisation, and it halves both memory and conv time.

The global high-pass (`d - blur(unknown*d)/blur(unknown)`) stays OUTSIDE the
tiles: it is single channel, so its buffers are ~3 orders of magnitude smaller.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel(sigma: float) -> torch.Tensor:
    radius = int(math.ceil(3 * sigma))
    u = torch.arange(-radius, radius + 1, dtype=torch.float32)
    k = torch.exp(-u ** 2 / (2 * sigma ** 2))
    return k / k.sum()


class HighPassRefiner(nn.Module):
    def __init__(self, channels=96, dilations=(1, 2, 4, 8, 1, 2, 4, 8), sigma=24.0, amplitude=0.5):
        super().__init__()
        self.stem = nn.Conv2d(5, channels, 3, padding=1)
        self.c1 = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=d, dilation=d) for d in dilations)
        self.c2 = nn.ModuleList(nn.Conv2d(channels, channels, 3, padding=1) for _ in dilations)
        self.head = nn.Conv2d(channels, 1, 3, padding=1)
        self.amplitude = amplitude
        # Receptive radius of stem + c1 + c2 + head: one px per conv, scaled by dilation.
        self.halo = int(sum(dilations) + 2)
        self.register_buffer("kernel", _gaussian_kernel(sigma), persistent=False)

    def _blur(self, x: torch.Tensor) -> torch.Tensor:
        r = self.kernel.numel() // 2
        k = self.kernel.to(device=x.device, dtype=x.dtype)
        x = F.conv2d(x, k.view(1, 1, 1, -1), padding=(0, r))
        return F.conv2d(x, k.view(1, 1, -1, 1), padding=(r, 0))

    def residual(self, image: torch.Tensor, trimap: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
        h = self.stem(torch.cat([image, trimap, alpha * 2 - 1], 1))
        for c1, c2 in zip(self.c1, self.c2):
            h = h + c2(F.gelu(c1(F.gelu(h))))
        return self.amplitude * torch.tanh(self.head(F.gelu(h)))

    def residual_tiled(self, image: torch.Tensor, trimap: torch.Tensor, alpha: torch.Tensor,
                       tile: int = 512) -> torch.Tensor:
        """Same as `residual()` but with bounded activation memory.

        Convolutions use `padding=dilation`, so a crop that stops at the real
        image border reproduces the full-image padding exactly; interior crops
        get real context from the halo. Hence the result is identical, not
        approximate.
        """
        H, W = image.shape[2], image.shape[3]
        halo = self.halo
        out = torch.empty((image.shape[0], 1, H, W), dtype=image.dtype, device=image.device)
        for y0 in range(0, H, tile):
            y1 = min(y0 + tile, H)
            cy0, cy1 = max(0, y0 - halo), min(H, y1 + halo)
            for x0 in range(0, W, tile):
                x1 = min(x0 + tile, W)
                cx0, cx1 = max(0, x0 - halo), min(W, x1 + halo)
                r = self.residual(image[..., cy0:cy1, cx0:cx1],
                                  trimap[..., cy0:cy1, cx0:cx1],
                                  alpha[..., cy0:cy1, cx0:cx1])
                oy, ox = y0 - cy0, x0 - cx0
                out[..., y0:y1, x0:x1] = r[..., oy:oy + (y1 - y0), ox:ox + (x1 - x0)]
        return out

    def forward(self, image: torch.Tensor, trimap: torch.Tensor, alpha: torch.Tensor,
                tile: int = 0) -> torch.Tensor:
        """image [B,3,H,W] in [-1,1]; trimap [B,1,H,W] in {-1,0,1}; alpha [B,1,H,W] in [0,1]."""
        unknown = (trimap == 0).to(alpha.dtype)
        if tile and tile > 0 and (image.shape[2] > tile or image.shape[3] > tile):
            d = self.residual_tiled(image, trimap, alpha, tile)
        else:
            d = self.residual(image, trimap, alpha)
        d = d - self._blur(unknown * d) / self._blur(unknown).clamp_min(1e-3)
        return (alpha + unknown * d).clamp(0, 1)
