"""Shared implementation for the PixelMatte ComfyUI nodes.

Design goals:
  * backbone stays 100% native comfy HiDream-O1 (native loader / KSampler / vbar offload)
  * only two things are plugin-owned: LayerShift (mlp pre-hook) and HighPassRefiner
  * no diffusers / transformers dependency at runtime
"""
import json
import os
import threading
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image as PILImage

import comfy.conds
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import folder_paths
from comfy.ldm.hidream_o1.utils import get_rope_index_fix_point
from comfy.text_encoders.hidream_o1 import (
    IMAGE_TOKEN_ID, VISION_START_ID, TMS_TOKEN_ID,
)
from safetensors import safe_open

from .refiner import HighPassRefiner

PATCH_SIZE = 32
POSITION_ORIGIN = 4096
NUM_SEGMENTS = 3
BACKGROUND, UNKNOWN, FOREGROUND = 0, 128, 255

_aux_cache = {}
_cache_lock = threading.Lock()
_DEBUG = os.environ.get("PIXELMATTE_DEBUG", "").lower() in ("1", "true", "yes")


def aux_folder():
    p = os.path.join(folder_paths.models_dir, "pixelmatte")
    os.makedirs(p, exist_ok=True)
    try:
        paths = folder_paths.get_folder_paths("pixelmatte")
    except KeyError:
        folder_paths.add_model_folder_path("pixelmatte", p, is_default=True)
        paths = folder_paths.get_folder_paths("pixelmatte")
    return paths[0] if paths else p


def list_aux():
    try:
        return sorted(f for f in os.listdir(aux_folder()) if f.endswith(".safetensors"))
    except Exception:
        return []


class PixelMatteAux:
    def __init__(self, name, cfg, shift, refiner_sd):
        self.name = name
        self.cfg = cfg
        self.shift = shift
        self.refiner_sd = refiner_sd
        self._refiner = None
        self._refiner_device = None
        self._refiner_dtype = None

    @property
    def prompt_ids(self):
        return self.cfg["prompt_ids"]

    def get_refiner(self, dtype=torch.float32):
        device = comfy.model_management.get_torch_device()
        with _cache_lock:
            if (self._refiner is None or self._refiner_device != device
                    or self._refiner_dtype != dtype):
                rcfg = self.cfg["refiner"]
                r = HighPassRefiner(
                    rcfg["channels"], tuple(rcfg["dilations"]),
                    float(rcfg["sigma"]), float(rcfg["amplitude"]),
                )
                r.load_state_dict(self.refiner_sd, strict=True)
                r = r.to(device=device, dtype=dtype).eval().requires_grad_(False)
                self._refiner, self._refiner_device, self._refiner_dtype = r, device, dtype
            return self._refiner


def load_aux(name):
    if name not in list_aux():
        raise FileNotFoundError("PixelMatte aux checkpoint not found: %s" % name)
    path = os.path.join(aux_folder(), name)
    with _cache_lock:
        hit = _aux_cache.get(path)
        if hit is not None:
            return hit
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        cfg = json.loads(meta["config"])
        shift = f.get_tensor("layer_shift.shift").float().contiguous()
        rsd = {k[len("refiner."):]: f.get_tensor(k)
               for k in f.keys() if k.startswith("refiner.")}
    out = PixelMatteAux(name, cfg, shift, rsd)
    with _cache_lock:
        _aux_cache[path] = out
    return out


# ---------------------------------------------------------------------------
# LayerShift: official hook is on each block's MLP input (after post-attn LN).
# We reproduce it with an object patch on the MLP module, so the native block
# and its KV cache / two-pass attention are untouched.
# ---------------------------------------------------------------------------
class _ShiftMLP(nn.Module):
    def __init__(self, mlp, state, index):
        super().__init__()
        self.mlp = mlp
        self.state = state
        self.index = index

    def forward(self, x):
        info = self.state.get("info")
        if info is None:
            return self.mlp(x)
        shift, mask, t = info
        n = mask.shape[1]
        if x.ndim != 3 or x.shape[1] < t + n:
            return self.mlp(x)
        v = shift[self.index].to(device=x.device, dtype=x.dtype) * mask[:, :n].to(dtype=x.dtype)
        x = torch.cat((x[:, :t], x[:, t:t + n] + v, x[:, t + n:]), dim=1)
        return self.mlp(x)


# ---------------------------------------------------------------------------
# Unused Qwen3-VL vision tower
#
# comfy's native HiDreamO1Transformer builds the full Qwen3-VL model, which
# includes a 27-block ViT (`visual.*`, hidden 1152, ~455M params). PixelMatte
# never touches it: the image and trimap go in as patch tokens (ref_patches)
# and the ViT branch only runs when `ref_pixel_values` is passed, which this
# pipeline never does. The checkpoint has no `visual.*` weights, so the tower
# stays randomly initialised and costs ~0.85 GB of bf16 (or, with int8 loaded
# checkpoints, one "Missing weight for layer visual.*" warning per layer).
# Dropping it before the model goes to the GPU is free: nothing reads it.
# Opt out with PIXELMATTE_KEEP_VISUAL=1.
# ---------------------------------------------------------------------------
def keep_visual():
    return os.environ.get("PIXELMATTE_KEEP_VISUAL", "") not in ("", "0", "false", "False")


def drop_unused_visual(model):
    """Detach the never-called ViT from the native model; returns the param count freed."""
    if keep_visual():
        return 0
    try:
        dm = model.get_model_object("diffusion_model")
    except Exception:
        return 0
    vis = getattr(dm, "visual", None)
    if vis is None or not isinstance(vis, nn.Module):
        return 0
    n = sum(p.numel() for p in vis.parameters())
    dm.visual = None                      # nn.Module.__setattr__ removes the child
    if hasattr(dm, "_visual_cache"):
        dm._visual_cache = None
    del vis
    return n


def apply_layer_shift(model, aux, strength):
    freed = drop_unused_visual(model)
    if freed and _DEBUG:
        print("[pixelmatte] dropped unused ViT: %.1fM params (%.2f GB bf16)"
              % (freed / 1e6, freed * 2 / 2 ** 30), flush=True)
    m = model.clone()
    state = {"info": None}

    for i in range(aux.shift.shape[0]):
        path = "diffusion_model.language_model.layers.%d.mlp" % i
        original = model.get_model_object(path)
        if original is None:
            raise RuntimeError("missing native layer at %s" % path)
        m.add_object_patch(path, _ShiftMLP(original, state, i))

    def wrapper(executor, *args, **kwargs):
        mask = kwargs.get("pixelmatte_shift_mask", None)
        plen = kwargs.get("pixelmatte_prompt_len", None)
        if mask is None or plen is None or float(strength) == 0.0:
            state["info"] = None
        else:
            state["info"] = (aux.shift, mask, int(plen))
        try:
            return executor(*args, **kwargs)
        finally:
            state["info"] = None

    m.add_wrapper_with_key(
        comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL,
        "pixelmatte_layer_shift", wrapper,
    )
    return m


# ---------------------------------------------------------------------------
# Conditioning + pixel-space noise latent
# ---------------------------------------------------------------------------
def _working_size(width, height, short_side, multiple, max_long_side=0):
    scale = short_side / min(width, height)
    if max_long_side and max(width, height) * scale > max_long_side:
        scale = max_long_side / max(width, height)
    return (
        max(multiple, round(height * scale / multiple) * multiple),
        max(multiple, round(width * scale / multiple) * multiple),
    )


def trimap_from_mask(mask: torch.Tensor, low: float = 0.2, high: float = 0.8,
                     fg_margin: float = 0.025, bg_margin: float = 0.025) -> torch.Tensor:
    """Official PixelMatte demo algorithm (auto_trimap.py), verbatim.

    mask: [B, H, W] float in [0, 1] (foreground PROBABILITY, not binary).

    A pixel is definite FG only where mask >= `high` AND the whole disk of
    radius fg_margin around it is also >= high; definite BG only where
    mask <= `low` AND the whole disk of radius bg_margin is <= low.
    Everything else (soft 0.2~0.8 values AND the margin band) stays UNKNOWN.

    Margins are FRACTIONS OF THE SHORTER IMAGE SIDE, exactly as upstream.
    Returns [B, H, W] float with values 0 / 128/255 / 1.
    """
    import cv2

    out = []
    for b in range(mask.shape[0]):
        m = mask[b].float().detach().cpu().numpy()
        short = min(m.shape)
        distance = lambda region: cv2.distanceTransform(
            region.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
        tri = np.full(m.shape, UNKNOWN, np.uint8)
        tri[distance(m >= high) > max(1, round(fg_margin * short))] = FOREGROUND
        tri[distance(m <= low) > max(1, round(bg_margin * short))] = BACKGROUND
        out.append(torch.from_numpy(tri.astype(np.float32) / 255.0))
    return torch.stack(out, dim=0)


def _patchify(x, p=PATCH_SIZE):
    B, C, H, W = x.shape
    return x.reshape(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5).reshape(
        B, (H // p) * (W // p), C * p * p)


def _normalize_trimap(t):
    t = torch.clamp(t, 0, 1)
    if float(t.max()) <= 1.0:
        vals = torch.round(t * 255).to(torch.uint8)
    else:
        vals = torch.round(t).clamp(0, 255).to(torch.uint8)
    out = torch.full_like(vals, UNKNOWN)
    out[vals <= 10] = BACKGROUND
    out[vals >= 245] = FOREGROUND
    return out


def _trimap_at_image_size(trimap, image):
    """Normalize trimap to 0/128/255 and resize to the image's HxW with NEAREST.

    The official pipeline does this too: a trimap whose size differs from the
    photo is resized with NEAREST before any use. Without it the High-Pass
    Refiner's cat([image, trimap, alpha]) fails with a shape mismatch.
    """
    t = trimap
    if t.dim() == 3 and t.shape[0] == 1:
        t = t[0]
    h0, w0 = image.shape[1], image.shape[2]
    arr = _normalize_trimap(t).cpu().numpy()
    if arr.shape != (h0, w0):
        arr = np.asarray(PILImage.fromarray(arr, "L").resize((w0, h0), PILImage.NEAREST))
    return torch.from_numpy(np.asarray(arr).copy())


def build_conditioning(image, trimap, aux, short_side, max_long_side):
    """image: [B,H,W,3] float [0,1]; trimap: [B,H,W] float [0,1].

    Returns a single CONDITIONING whose model_conds drive the native
    HiDreamO1Transformer directly (text_input_ids is deliberately absent so
    comfy's own build_extra_conds cannot overwrite our 3-segment layout).
    """
    B = image.shape[0]
    if B != 1:
        raise ValueError("PixelMatte currently supports batch_size=1")
    H0, W0 = image.shape[1], image.shape[2]
    p = int(aux.cfg.get("patch_size", PATCH_SIZE))
    H, W = _working_size(W0, H0, int(short_side), p, int(max_long_side))
    rows, cols = H // p, W // p
    n = rows * cols

    dev = comfy.model_management.intermediate_device()
    img_u8 = (torch.clamp(image[0], 0, 1) * 255 + 0.5).to(torch.uint8).cpu().numpy()
    img_pil = PILImage.fromarray(img_u8, "RGB").resize((W, H), PILImage.BILINEAR)
    rgb = torch.from_numpy(np.asarray(img_pil).copy()).to(dev).permute(2, 0, 1)[None].float() / 255 * 2 - 1

    tri_np = _trimap_at_image_size(trimap, image).cpu().numpy()
    tri_full = PILImage.fromarray(tri_np, "L")
    tri_small = tri_full.resize((W, H), PILImage.NEAREST)
    tri_in = torch.from_numpy(np.asarray(tri_small).copy()).to(dev)[None, None].float() / 255 * 2 - 1

    ref_patches = torch.cat([_patchify(rgb), _patchify(tri_in.expand(-1, 3, -1, -1))], dim=1)

    ids = torch.tensor([aux.prompt_ids], dtype=torch.long, device=dev)
    t = ids.shape[1]
    picture = torch.full((1, n), IMAGE_TOKEN_ID, dtype=torch.long, device=dev)
    picture[0, 0] = VISION_START_ID
    ids_pad = torch.cat([ids, picture], dim=-1)
    grid = torch.tensor([[1, rows, cols]], dtype=torch.long, device=dev)
    pos, _ = get_rope_index_fix_point(
        1, IMAGE_TOKEN_ID, VISION_START_ID,
        input_ids=ids_pad, image_grid_thw=grid, attention_mask=None,
        skip_vision_start_token=[1], fix_point=POSITION_ORIGIN,
    )
    matte = pos[:, :, t:]
    step = torch.tensor([1, 0, 0], dtype=pos.dtype, device=dev).view(3, 1, 1)
    pos_full = torch.cat([pos[:, :, :t]] + [matte + k * step for k in range(NUM_SEGMENTS)], dim=-1)

    types = torch.zeros((1, t + NUM_SEGMENTS * n), dtype=torch.long, device=dev)
    types[0, t - 1:] = 1
    vmask = torch.zeros((1, t + NUM_SEGMENTS * n), dtype=torch.bool, device=dev)
    vmask[0, t:t + n] = True

    unknown = (tri_in.abs() < 0.9).float()
    shift_mask = (torch.nn.functional.avg_pool2d(unknown, p) > 0).flatten(1).unsqueeze(-1)

    cond = {
        "input_ids": comfy.conds.CONDRegular(ids),
        "position_ids": comfy.conds.CONDRegular(pos_full[:, 0].unsqueeze(0)),
        "token_types": comfy.conds.CONDRegular(types),
        "vinput_mask": comfy.conds.CONDRegular(vmask),
        "ref_patches": comfy.conds.CONDRegular(ref_patches),
        "pixelmatte_shift_mask": comfy.conds.CONDRegular(shift_mask),
        "ar_len": comfy.conds.CONDConstant(t - 1),
        "pixelmatte_prompt_len": comfy.conds.CONDConstant(t),
    }
    # ComfyUI CONDITIONING entry = [cross_attn tensor, pooled dict]; model_conds
    # lives in the pooled dict (sampler_helpers.convert_cond reads c[1]).
    surrogate = torch.zeros((1, 1, 1), dtype=torch.float32, device=dev)
    conditioning = [[surrogate, {"model_conds": cond}]]
    latent = {"samples": torch.zeros((B, 3, H, W), device=dev)}
    return conditioning, latent, tri_np, (H, W)


# ---------------------------------------------------------------------------
# Foreground colour decontamination (official app.py: estimate_foreground)
#
# This is the ONLY extra step the official demo runs after the network, and it
# is applied to the RGB of the cut-out, never to alpha:
#   app.py: foreground = estimate_foreground(np.asarray(image), alpha)
#           cutout.png = dstack([foreground, alpha*255])   # straight RGBA
#
# Why it matters: inside the unknown band every pixel is a mix of the subject
# and the OLD background. The predicted alpha is correct there, but the RGB
# still holds that background (green foliage, a grey studio wall, ...). Saved
# straight as RGBA, those semi-transparent pixels paint a coloured halo that
# reads as "semi-transparent traces in the unknown region". The estimator
# solves F from I = a*F + (1-a)*B locally, so the halo takes the colour of the
# subject instead of the old background.
# Reference: "Approximate Fast Foreground Colour Estimation" (ICIP 2021).
# ---------------------------------------------------------------------------
def estimate_foreground(image: np.ndarray, alpha: np.ndarray, radius: int = 90) -> np.ndarray:
    """image uint8/float [H, W, 3], alpha float [H, W] -> float32 [H, W, 3] in 0..255.

    Verbatim port of auto/app.py `estimate_foreground` (two box-filter passes:
    a wide one to seed F and B, a 6 px one to sharpen).
    """
    import cv2

    img = image.astype(np.float32) / 255
    a = alpha.astype(np.float32)[..., None]
    r = max(3, int(radius))

    def step(fg, bg, rr):
        blur_a = cv2.blur(a, (rr, rr))[..., None]
        blur_fg = cv2.blur(fg * a, (rr, rr)) / (blur_a + 1e-5)
        blur_bg = cv2.blur(bg * (1 - a), (rr, rr)) / ((1 - blur_a) + 1e-5)
        return np.clip(blur_fg + a * (img - a * blur_fg - (1 - a) * blur_bg), 0, 1), blur_bg

    fg, bg = step(img, img, r)
    fg, _ = step(fg, bg, 6)
    return fg * 255


@torch.no_grad()
def cutout_from_alpha(image, alpha, radius=90):
    """image [B,H,W,3] float 0..1, alpha [B,H,W] float 0..1 -> straight RGBA [B,H,W,4].

    Same order the official demo uses: decontaminate the RGB, then glue the
    untouched alpha on as the 4th channel.
    """
    b = alpha.shape[0]
    fg = []
    for i in range(b):
        a = np.clip(alpha[i].float().cpu().numpy().astype(np.float32), 0.0, 1.0)
        if a.shape != (image.shape[1], image.shape[2]):
            a = np.asarray(PILImage.fromarray((a * 255).astype(np.uint8), "L").resize(
                (image.shape[2], image.shape[1]), PILImage.BILINEAR), np.float32) / 255.0
        rgb = (image[i, :, :, :3].float().cpu().numpy() * 255.0 + 0.5).astype(np.uint8)
        fg.append(torch.from_numpy(estimate_foreground(rgb, a, radius) / 255.0))
    foreground = torch.stack(fg, dim=0).clamp(0, 1)
    return torch.cat((foreground, alpha.float().unsqueeze(-1).clamp(0, 1)), dim=-1)


# ---------------------------------------------------------------------------
# Output: pixel-space x0 -> alpha, resize, high-pass refine
# ---------------------------------------------------------------------------

def _plan_refine(dev, channels, dtype, H, W, halo):
    """Pick a tile size from the VRAM that is free right now -> (tile, bytes_needed).

    Why this exists: the refiner is a 96-channel conv stack. At 1620x1080 one
    activation tensor is ~1 GB in fp32, and with the 8B DiT still resident
    (11.7 / 12.2 GB on a 4070) those allocations spill into WDDM shared memory,
    which is ~20x slower - the "decode is slow on big images" symptom. Sizing the
    tile to the free VRAM keeps every allocation inside VRAM, so nothing has to
    be evicted and nothing has to be reloaded on the next run.
    """
    per_px = channels * (torch.finfo(dtype).bits // 8) * 4   # h, gelu(h), conv1, conv2
    if dev.type == "cuda":
        free = comfy.model_management.get_free_memory(dev)
        budget = min(max(int(free * 0.5), 128 << 20), 8 << 30)
    else:
        budget = 512 << 20
    side = int((budget / per_px) ** 0.5) - 2 * halo
    tile = max(128, side // 64 * 64)
    if tile >= max(H, W):                                  # whole image already fits
        return 0, int(H * W * per_px)
    return tile, int((tile + 2 * halo) ** 2 * per_px)


@torch.no_grad()
def latent_to_alpha(latent, image, trimap, aux, refine=True, fg_radius=90):
    t0 = time.time()
    x0 = latent["samples"].float()
    alpha = ((x0.mean(dim=1, keepdim=True) + 1) / 2).clamp(0, 1)

    B, _, H, W = x0.shape
    H0, W0 = image.shape[1], image.shape[2]
    if (H, W) != (H0, W0):
        if aux.cfg.get("downscale", "bilinear") == "area" and H >= H0 and W >= W0:
            alpha = torch.nn.functional.interpolate(alpha, size=(H0, W0), mode="area")
        else:
            alpha = torch.nn.functional.interpolate(alpha, size=(H0, W0), mode="bilinear", align_corners=False)
        alpha = alpha.clamp(0, 1)

    tri = _trimap_at_image_size(trimap, image).to(alpha.dtype).to(alpha.device)
    tri_full = tri[None, None] if tri.ndim == 2 else tri[:, None]
    t1 = time.time()
    tile = 0
    if refine:
        rdev = comfy.model_management.get_torch_device()
        # bf16: the refiner only predicts a residual bounded by `amplitude`, so
        # bf16 rounding lands far below 8-bit alpha quantisation, while it halves
        # both memory and conv time.
        rdtype = torch.bfloat16 if rdev.type == "cuda" else torch.float32
        refiner = aux.get_refiner(rdtype)
        ch = int(aux.cfg["refiner"]["channels"])
        tile, need = _plan_refine(rdev, ch, rdtype, H0, W0, refiner.halo)
        # Play by comfy's rules: announce the requirement so its own accounting
        # may evict models (a no-op when the tiles already fit in free VRAM).
        if rdev.type == "cuda":
            comfy.model_management.free_memory(need, rdev)
        rgb_full = image.permute(0, 3, 1, 2).to(dtype=rdtype).to(rdev).mul(2).sub(1)
        sign = ((tri_full == FOREGROUND).to(rdtype) - (tri_full == BACKGROUND).to(rdtype)).to(rdev)
        alpha = refiner(
            rgb_full.contiguous(memory_format=torch.channels_last),
            sign, alpha.to(device=rdev, dtype=rdtype), tile=tile,
        ).to(alpha.device, torch.float32)
        if rdev.type == "cuda":
            comfy.model_management.soft_empty_cache()
    t2 = time.time()
    alpha = torch.where(tri_full == BACKGROUND, torch.zeros_like(alpha), alpha)
    alpha = torch.where(tri_full == FOREGROUND, torch.ones_like(alpha), alpha)
    alpha = alpha[:, 0].clamp(0, 1).cpu()
    # Official app.py does exactly this pair of steps after the network:
    #   foreground = estimate_foreground(image, alpha); cutout = dstack([fg, alpha])
    cutout = cutout_from_alpha(image, alpha, fg_radius)
    if _DEBUG:
        print("[pixelmatte] %dx%d alpha %.2fs refiner %.2fs (tile=%d) total %.2fs"
              % (W0, H0, t1 - t0, t2 - t1, tile, time.time() - t0), flush=True)
    return alpha, cutout
