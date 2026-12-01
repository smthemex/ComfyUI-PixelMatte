"""ComfyUI nodes for PixelMatte (HiDream-O1 pixel-space matting).

Typical graph:
  CheckpointLoaderSimple(pixelmatte_hidream8b.safetensors).MODEL
    -> PixelMatteApply(model, aux) -> KSampler.model
  LoadImage -> image -> PixelMatteConditioning(image, trimap, aux) -> KSampler.positive / latent_image
  KSampler(steps=1, cfg=1.0, sampler=euler, scheduler=simple, denoise=1.0)
    -> PixelMatteOutput(latent, image, trimap, aux) -> MASK
"""
import torch

from . import pixelmatte_core as core


class PixelMatteAuxLoader:
    @classmethod
    def INPUT_TYPES(cls):
        names = core.list_aux()
        return {"required": {"aux_name": (names if names else [""],)}}

    RETURN_TYPES = ("PIXELMATTE_AUX",)
    RETURN_NAMES = ("aux",)
    FUNCTION = "load"
    CATEGORY = "PixelMatte/loaders"
    DESCRIPTION = "Loads the small PixelMatte sidecar (LayerShift vectors + High-Pass Refiner + prompt ids)."

    def load(self, aux_name):
        return (core.load_aux(aux_name),)


class PixelMatteApply:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "aux": ("PIXELMATTE_AUX",),
            "layer_shift_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    CATEGORY = "PixelMatte"
    DESCRIPTION = (
        "Attaches the official LayerShift hook to every HiDream-O1 MLP. "
        "Use the native CheckpointLoaderSimple on the converted checkpoint, "
        "then KSampler with steps=1 / cfg=1.0 / euler / simple / denoise=1.0."
    )

    def apply(self, model, aux, layer_shift_strength):
        return (core.apply_layer_shift(model, aux, layer_shift_strength),)


class PixelMatteConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "image": ("IMAGE",),
            "trimap": ("MASK",),
            "aux": ("PIXELMATTE_AUX",),
            "short_side": ("INT", {"default": 2048, "min": 32, "max": 4096, "step": 32}),
            "max_long_side": ("INT", {"default": 0, "min": 0, "max": 8192, "step": 32}),
        }}

    RETURN_TYPES = ("CONDITIONING", "LATENT")
    RETURN_NAMES = ("conditioning", "latent")
    FUNCTION = "build"
    CATEGORY = "PixelMatte"
    DESCRIPTION = (
        "Builds the 3-segment pixel-space sequence [prompt+tms | noisy matte | image | trimap] "
        "and a zero latent at the working size. "
        "Connect the same conditioning to positive (negative is ignored at cfg=1.0). "
        "NOTE: the official demo feeds randn*noise_scale(=8) as the 1-step input; comfy's KSampler "
        "feeds randn*sigma_max(=1). Measured on this checkpoint the matte is almost noise-independent "
        "(seed 42 vs 43: alpha corr 0.99998, mean |d| 0.0004), so the difference is cosmetic."
    )

    def build(self, image, trimap, aux, short_side, max_long_side):
        conditioning, latent, _, _ = core.build_conditioning(
            image, trimap, aux, short_side, max_long_side)
        return conditioning, latent


class PixelMatteOutput:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "latent": ("LATENT",),
            "image": ("IMAGE",),
            "trimap": ("MASK",),
            "aux": ("PIXELMATTE_AUX",),
            "refine": ("BOOLEAN", {"default": True}),
            "fg_radius": ("INT", {"default": 90, "min": 0, "max": 511, "step": 2,
                                  "tooltip": "Radius of the official foreground colour estimation "
                                             "(default 90, as in app.py). 0 = skip decontamination and "
                                             "keep the original photo colours in the cut-out."}),
        }}

    RETURN_TYPES = ("MASK", "IMAGE")
    RETURN_NAMES = ("alpha", "image")
    FUNCTION = "convert"
    CATEGORY = "PixelMatte"
    DESCRIPTION = (
        "Averages the 3 predicted RGB channels into alpha, resizes to the original "
        "image size, applies the High-Pass Refiner and pins known trimap regions "
        "to 0/1. "
        "alpha = final alpha matte (MASK). "
        "image = straight RGBA cut-out (decontaminated foreground + that alpha), the "
        "official app.py post-step 'Approximate Fast Foreground Colour Estimation' "
        "(ICIP 2021): it subtracts the OLD background colour from semi-transparent "
        "pixels, so the unknown band no longer shows a coloured halo (green foliage, "
        "grey wall, ...) when the cut-out lands on a new background. Save it directly. "
        "Do NOT use 'Join Image with Alpha' on the alpha output: that node flips the "
        "mask (1 - mask) and would invert the matte."
    )

    def convert(self, latent, image, trimap, aux, refine=True, fg_radius=90):
        return core.latent_to_alpha(latent, image, trimap, aux, refine, int(fg_radius))


class PixelMatteTrimap:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "low": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.01,
                                  "tooltip": "Official default 0.2. mask <= low counts as background seed."}),
                "high": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.0, "step": 0.01,
                                   "tooltip": "Official default 0.8. mask >= high counts as foreground seed."}),
                "fg_margin": ("FLOAT", {"default": 0.025, "min": 0.0, "max": 0.5, "step": 0.005,
                                        "tooltip": "Fraction of the SHORTER image side (official default 0.025 = 2.5%). Foreground seed must be this far inside to become 255."}),
                "bg_margin": ("FLOAT", {"default": 0.025, "min": 0.0, "max": 0.5, "step": 0.005,
                                        "tooltip": "Fraction of the SHORTER image side (official default 0.025 = 2.5%). Background seed must be this far outside to become 0. Everything else is 128 unknown."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "0/128/255 trimap PNG loaded via LoadImage. Use this path for hand-made trimaps."}),
                "mask": ("MASK", {"tooltip": "Segmentation foreground PROBABILITY [0,1] (SAM3/RMBG soft mask). Converted with the official distance-transform algorithm."}),
            },
        }

    RETURN_TYPES = ("MASK",)
    FUNCTION = "convert"
    CATEGORY = "PixelMatte"
    DESCRIPTION = (
        "Two modes. With 'image': normalize a 0/128/255 trimap PNG into MASK. "
        "With 'mask': the OFFICIAL PixelMatte demo algorithm (auto_trimap.py). "
        "Uses distance transforms on the soft segmentation probability: pixels well inside "
        "mask>=high become 255, well outside mask<=low become 0, everything else (including "
        "soft 0.2~0.8 values and the margin band) is 128 unknown. Margins are fractions of "
        "the shorter image side. Better than binary dilation for hair/fur/soft edges."
    )

    def convert(self, low=0.2, high=0.8, fg_margin=0.025, bg_margin=0.025, image=None, mask=None):
        if mask is not None:
            return (core.trimap_from_mask(mask, float(low), float(high),
                                          float(fg_margin), float(bg_margin)),)
        if image is not None:
            return (core._normalize_trimap(image[:, :, :, 0].float()).float() / 255.0,)
        raise ValueError("PixelMatteTrimap: connect either the 'image' (trimap PNG) or the 'mask' input")


NODE_CLASS_MAPPINGS = {
    "PixelMatteAuxLoader": PixelMatteAuxLoader,
    "PixelMatteApply": PixelMatteApply,
    "PixelMatteConditioning": PixelMatteConditioning,
    "PixelMatteOutput": PixelMatteOutput,
    "PixelMatteTrimap": PixelMatteTrimap,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelMatteAuxLoader": "Load PixelMatte Aux",
    "PixelMatteApply": "Apply PixelMatte LayerShift",
    "PixelMatteConditioning": "PixelMatte Conditioning",
    "PixelMatteOutput": "PixelMatte Alpha Output",
    "PixelMatteTrimap": "PixelMatte Trimap to Mask",
}
