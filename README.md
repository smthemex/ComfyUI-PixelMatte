# ComfyUI-PixelMatte

[Pixelmatte](https://github.com/White-YC/pixelmatte)：High-Fidelity Image Matting with Pixel-Space Diffusion Transformers

## 1. Installation/安装

`ComfyUI/custom_nodes/` ：

```
git clone https://github.com/smthemex/ComfyUI-PixelMatte.git
```

## 2. Checkpoints/权重
[PixelMatte-comfy-hidream](https://huggingface.co/smthem/PixelMatte-comfy) # change key from orginal   
[Comfy-Org-sam3.1](https://huggingface.co/Comfy-Org/sam3.1)  
```
ComfyUI/models/
├── diffusion_models/
    ├── pixelmatte_hidream8b.safetensors # or fp8 int8
├── pixelmatte/
    ├── pixelmatte_hidream8b_aux.safetensors # 8M
├── checkpoints/
    ├── sam3.1_multiplex_fp16.safetensors
```

# 3 .Example
![](https://github.com/smthemex/ComfyUI-PixelMatte/blob/main/example_workflows/example.png)

## 4. Citation

```
@misc{yang2026pixelmatte,
  title         = {High-Fidelity Image Matting with Pixel-Space Diffusion Transformers},
  author        = {Baihan Yang and Xin Lin and Yufan Wei and Baiang Li and Yuheng Liu and Juanxi Tian and Xiaohui Xie and Truong Nguyen},
  year          = {2026},
  eprint        = {2611.34929},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2611.34929}
}
```
