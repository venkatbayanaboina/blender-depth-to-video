"""Guide an LTX-2.x video with a depth map exported from Blender (blender/export_depth.py).

Uses Lightricks' Union Control add-on, a small file that teaches the model to follow a depth
video. The model's own weights stay compressed: the add-on's part is added as each layer runs.
"""
import io
import json
import zipfile

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from safetensors import safe_open

from ltx_core.conditioning import VideoConditionByReferenceLatent
from ltx_pipelines.utils.media_io import video_preprocess


def read_depth(path, max_frames=121):
    """Read a zip from export_depth.py. Returns (frames x height x width, 0-255 numbers; frames per second)."""
    with zipfile.ZipFile(path) as z:
        names = [n for n in z.namelist() if not n.startswith("__MACOSX") and "/._" not in f"/{n}"]
        metas = [n for n in names if n.split("/")[-1] == "meta.json"]
        images = sorted(n for n in names if n.lower().endswith(".png") and "depth" in n.split("/")[:-1])
        if len(metas) != 1 or not images:
            raise ValueError(f"{path} isn't a depth export: it needs one meta.json and a depth folder of .png files")
        fps = float(json.loads(z.read(metas[0]))["fps"])
        count = (min(len(images), max_frames) - 1) // 8 * 8 + 1   # the model needs 8n+1 frames
        frames = [np.asarray(Image.open(io.BytesIO(z.read(n))).convert("L")) for n in images[:count]]
    if count < 9:
        raise ValueError(f"{path} has {len(images)} frames; at least 9 are needed")
    if len({f.shape for f in frames}) != 1:
        raise ValueError(f"the images in {path} have different sizes")
    frames = np.stack(frames)
    if frames.max() == frames.min():
        raise ValueError(f"the depth images in {path} are all one shade, so there is nothing to follow")
    return frames, fps


def video_size(depth, pixels=768 * 448):
    """Width and height for the video: the shape of the depth map, in steps of 64, at about `pixels`."""
    height, width = depth.shape[1:]
    scale = (pixels / (width * height)) ** 0.5
    return tuple(max(64, round(side * scale / 64) * 64) for side in (width, height))


def read_scale(adapter):
    """How many times smaller than the video this add-on expects its guide to be."""
    with safe_open(str(adapter), framework="pt") as f:
        return int((f.metadata() or {}).get("reference_downscale_factor", 1))


@torch.inference_mode()
def make_guide(depth, encode_with, *, width, height, scale, device, dtype=torch.float32):
    """Turn depth frames into a guide for ltx_gguf.generate.

    `encode_with` is LTX's ImageConditioner, which loads the video encoder and frees it again.
    """
    if width % (32 * scale) or height % (32 * scale):
        raise ValueError(f"width and height must be multiples of {32 * scale}, not {width}x{height}")
    frames = (torch.from_numpy(np.repeat(f[None, :, :, None], 3, axis=3)) for f in depth)
    pixels = video_preprocess(frames, height // scale, width // scale, dtype, torch.device(device))
    latent = encode_with(lambda encoder: encoder(pixels)).to(torch.bfloat16)   # the video model's format
    return VideoConditionByReferenceLatent(latent=latent, downscale_factor=scale, strength=1.0)


def add_adapter(model, path, strength=1.0):
    """Add a LoRA file to a model from ltx_gguf.load_transformer. Call the result to take it off again."""
    hooks, pairs = [], {}

    def remove():
        for hook in hooks:
            hook.remove()

    with safe_open(str(path), framework="pt") as f:
        for name in f.keys():
            layer, part = name.removeprefix("diffusion_model.").rsplit(".lora_", 1)
            pairs.setdefault(layer, {})[part[0]] = name
        place = next(model.parameters())
        for layer, names in pairs.items():
            down, up = (f.get_tensor(names[part]).to(place.device, place.dtype) for part in "AB")
            try:
                module = model.get_submodule(layer)
                fits = (module.in_features, module.out_features) == (down.shape[1], up.shape[0])
            except AttributeError:
                fits = False
            if not fits:
                remove()
                raise ValueError(f"{path} doesn't fit this model: problem at {layer}")

            def add(_module, inputs, output, down=down, up=up):
                return output + F.linear(F.linear(inputs[0], down), up) * strength

            hooks.append(module.register_forward_hook(add))
    remove.layers = len(hooks)
    return remove
