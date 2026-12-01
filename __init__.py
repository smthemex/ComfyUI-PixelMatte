"""ComfyUI PixelMatte: pixel-space one-step matting on the native HiDream-O1 DiT.

Nodes
-----
Load PixelMatte Aux            -> PIXELMATTE_AUX  (LayerShift vectors + HighPassRefiner)
Apply PixelMatte LayerShift    -> MODEL           (the only DiT-side patch)
PixelMatte Conditioning        -> CONDITIONING + LATENT (pixel-space, no VAE)
PixelMatte Alpha Output        -> MASK alpha + straight RGBA cut-out
PixelMatte Trimap to Mask      -> MASK trimap (official distance-transform algorithm)

The backbone is loaded by the native UNETLoader and sampled by the native
KSampler (steps=1, cfg=1.0, euler, simple, denoise=1.0).
"""
import ast
import logging
import os

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]


class _UnusedVisualFilter(logging.Filter):
    """Drop the load-time noise about the vision tower PixelMatte never uses.

    comfy's native HiDreamO1Transformer instantiates the whole Qwen3-VL model,
    ViT included, while the PixelMatte checkpoint ships no `visual.*` weights
    (the image and trimap enter as patch tokens instead). That produces one
    "Missing weight for layer visual.*" warning per layer - 110 lines - plus a
    single "unet missing: [...]" list, none of which indicates a problem.
    Only those records are dropped; every other warning still gets through.
    """

    def filter(self, record):
        if record.levelno < logging.WARNING:
            return True
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if msg.startswith("Missing weight for layer visual."):
            return False
        if msg.startswith("unet missing:"):
            try:
                keys = ast.literal_eval(msg[len("unet missing:"):].strip())
            except Exception:
                return True
            if keys and all(str(k).startswith("visual.") for k in keys):
                return False
        return True


def _install_filter():
    if os.environ.get("PIXELMATTE_KEEP_VISUAL", "") not in ("", "0", "false", "False"):
        return                       # tower kept on purpose: keep its warnings too
    root = logging.getLogger()
    if not any(isinstance(f, _UnusedVisualFilter) for f in root.filters):
        root.addFilter(_UnusedVisualFilter())


_install_filter()
