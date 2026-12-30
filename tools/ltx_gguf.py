"""Run a compressed (.gguf) LTX-2.x transformer inside LTX's own pipeline code.

LTX's code only loads .safetensors. This keeps the weights compressed on the GPU and
unpacks each one just before it is used, so memory stays close to the file size.
Works with the original audio+video files and with the output of remove_audio.py.

Needs: ltx-core and ltx-pipelines (github.com/Lightricks/LTX-2), gguf, diffusers.
"""
import re
from contextlib import contextmanager, nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import gguf
import torch
import torch.nn.functional as F
from diffusers.quantizers.gguf.utils import dequantize_functions

from ltx_core.components.noisers import GaussianNoiser
from ltx_core.model.transformer import X0Model
from ltx_core.model.transformer.attention import PytorchAttention
from ltx_core.model.transformer.model_configurator import LTXModelConfigurator, LTXVideoOnlyModelConfigurator
from ltx_core.types import VideoPixelShape
from ltx_pipelines.utils.blocks import DiffusionStage
from ltx_pipelines.utils.constants import DISTILLED_SIGMAS
from ltx_pipelines.utils.denoisers import SimpleDenoiser
from ltx_pipelines.utils.helpers import create_initial_av_latents
from ltx_pipelines.utils.samplers import euler_ancestral_denoising_loop
from ltx_pipelines.utils.types import ModalitySpec, VideoAudio

Q = gguf.GGMLQuantizationType
PLAIN = {Q.F32: torch.float32, Q.F16: torch.float16, Q.BF16: torch.bfloat16}
# Used only while turning the prompt into conditioning, not by the video model itself
NOT_IN_TRANSFORMER = re.compile(r"^(video|audio)_embeddings_connector\.")


def dequantize(raw, qtype, dtype, values_at_once=2**23):
    """Unpack compressed rows (uint8, rows x bytes) into a weight matrix.

    Works on a few rows at a time: unpacking needs several times the memory of its result.
    """
    block, size = gguf.GGML_QUANT_SIZES[qtype]
    columns = raw.shape[1] // size * block
    out = torch.empty(raw.shape[0], columns, dtype=dtype, device=raw.device)
    rows = max(1, values_at_once // columns)
    for start in range(0, raw.shape[0], rows):
        part = raw[start:start + rows]
        values = dequantize_functions[qtype](part.reshape(-1, size), block, size, torch.float32)
        out[start:start + rows] = values.reshape(part.shape[0], columns)
    return out


def _use_low_memory_attention():
    """Let GPUs older than Ampere (such as the T4) use PyTorch's low-memory attention.

    That attention doesn't take bfloat16 on those GPUs. PyTorch then silently falls back to a
    version that stores a tokens x tokens table for every head, several GB for one clip.
    Converting to float32 just for the attention step avoids this.
    """
    original = PytorchAttention.__call__
    if getattr(original, "converts", False):
        return

    def attention(self, q, k, v, heads, mask=None):
        old_gpu = q.device.type == "cuda" and torch.cuda.get_device_capability(q.device)[0] < 8
        if not (old_gpu and q.dtype == torch.bfloat16):
            return original(self, q, k, v, heads, mask)
        if mask is not None and mask.is_floating_point():
            mask = mask.float()
        return original(self, q.float(), k.float(), v.float(), heads, mask).to(q.dtype)

    attention.converts = True
    PytorchAttention.__call__ = attention


class GGUFLinear(torch.nn.Module):
    """A Linear layer whose weight stays compressed until the moment it is used."""

    def __init__(self, raw, qtype, dtype):
        super().__init__()
        self.register_buffer("raw", raw, persistent=False)
        self.register_parameter("bias", None)
        self.qtype, self.dtype = qtype, dtype
        self.unpacked = None  # set by unpack() while this layer is needed many times in a row
        self.out_features = raw.shape[0]
        block, size = gguf.GGML_QUANT_SIZES[qtype]
        self.in_features = raw.shape[1] // size * block

    def forward(self, x):
        weight = self.unpacked if self.unpacked is not None else dequantize(self.raw, self.qtype, self.dtype)
        return F.linear(x, weight, self.bias)


@contextmanager
def unpack(module):
    """Keep the weights inside `module` unpacked for a while: more memory, but no repeated work."""
    layers = [m for m in module.modules() if isinstance(m, GGUFLinear)]
    try:
        for layer in layers:
            layer.unpacked = dequantize(layer.raw, layer.qtype, layer.dtype)
        yield
    finally:
        for layer in layers:
            layer.unpacked = None


def _plain_tensor(t):
    shape = [int(n) for n in reversed(t.shape)]
    data = torch.from_numpy(t.data.copy())
    if t.tensor_type == Q.BF16:
        data = data.contiguous().view(torch.uint8).view(torch.bfloat16)
    return data.reshape(shape)


def load_transformer(path, config, device="cuda", dtype=torch.bfloat16):
    """Load an LTX-2.x .gguf transformer. Audio is left out if the file has none.

    `config` is the "config" metadata of the matching LTX .safetensors file.
    """
    tensors = {t.name.removeprefix("model.diffusion_model."): t for t in gguf.GGUFReader(str(path)).tensors}
    tensors = {n: t for n, t in tensors.items() if not NOT_IN_TRANSFORMER.match(n)}
    has_audio = "audio_patchify_proj.weight" in tensors
    with torch.device("meta"):
        model = (LTXModelConfigurator if has_audio else LTXVideoOnlyModelConfigurator).from_metadata({"config": config})

    expected = {n: tuple(p.shape) for n, p in model.state_dict().items()}
    if expected.keys() != tensors.keys():
        missing, extra = sorted(expected.keys() - tensors.keys()), sorted(tensors.keys() - expected.keys())
        raise ValueError(f"{path} doesn't match this LTX model. Missing: {missing[:3]}  Unexpected: {extra[:3]}")

    # Compressed layers first: swapping a layer drops its placeholder bias, filled in below.
    for name in sorted(tensors, key=lambda n: tensors[n].tensor_type in PLAIN):
        t = tensors[name]
        shape = tuple(int(n) for n in reversed(t.shape))
        if shape != expected[name]:
            raise ValueError(f"{name} has shape {shape}, expected {expected[name]}")
        parent_name, _, leaf = name.rpartition(".")
        parent = model.get_submodule(parent_name)
        if t.tensor_type in PLAIN:
            value = _plain_tensor(t).to(device=device, dtype=dtype)
            if leaf in parent._buffers:
                parent._buffers[leaf] = value
            else:
                parent.register_parameter(leaf, torch.nn.Parameter(value, requires_grad=False))
        else:
            if not isinstance(parent, torch.nn.Linear) or leaf != "weight":
                raise ValueError(f"{name} is compressed, but it isn't a Linear weight")
            raw = torch.from_numpy(t.data.copy()).to(device)
            owner_name, _, attr = parent_name.rpartition(".")
            setattr(model.get_submodule(owner_name), attr, GGUFLinear(raw, t.tensor_type, dtype))

    left = [n for n, x in (*model.named_parameters(), *model.named_buffers()) if x.is_meta]
    if left:
        raise ValueError(f"these weights were never loaded: {left[:3]}")
    model.has_audio = has_audio
    return model.eval()


def weight_gb(model):
    return sum(x.numel() * x.element_size() for x in (*model.parameters(), *model.buffers())) / 1e9


class LoadedStage(DiffusionStage):
    """LTX's diffusion stage, using a model that is already loaded instead of building one."""

    def __init__(self, model, config, dtype, device):
        source = SimpleNamespace(base=SimpleNamespace(paths=("already loaded",)))
        super().__init__(source, dtype, torch.device(device))
        self._model, self._config = model, config

    def _model_config(self):
        return self._config

    def _transformer_ctx(self, **_):
        return nullcontext(X0Model(self._model).eval())


def separate_noise(seed):
    """Random noise with one stream per latent shape.

    LTX draws video and audio noise from a single stream, so switching audio off would also
    change the video's noise. Separate streams make the on/off comparison fair.
    """
    streams = {}

    def draw(latent, _generator):
        key = tuple(latent.shape)
        if key not in streams:
            streams[key] = torch.Generator(latent.device).manual_seed(seed + key[1])
        return torch.randn(latent.shape, generator=streams[key], device=latent.device, dtype=latent.dtype)

    return draw


@torch.inference_mode()
def generate(model, config, text, *, seed, width, height, frames, fps, audio=True,
             guides=(), sigmas=DISTILLED_SIGMAS, device="cuda", dtype=torch.bfloat16):
    """Make one clip with the fast (distilled) model. Returns (video latent, audio latent or None).

    `text` is {"video": tensor, "audio": tensor} from LTX's PromptEncoder. `guides` are LTX
    conditioning items for the video, such as the depth guide from depth_guide.py.
    """
    if audio and not model.has_audio:
        raise ValueError("this model has no audio part; use audio=False")
    _use_low_memory_attention()
    device = torch.device(device)
    stage = LoadedStage(model, config, dtype, device)
    video_latent, audio_latent = create_initial_av_latents(
        pixel_shape=VideoPixelShape(batch=1, frames=frames, height=height, width=width, fps=fps),
        device=device, dtype=dtype, video_scale_factors=stage.video_scale_factors)

    def spec(latent, context, guides=()):
        return ModalitySpec(latent=latent, conditioning_fps=fps, context=context.to(device, dtype),
                            conditionings=list(guides))

    video, sound = stage(
        denoiser=SimpleDenoiser(),
        sigmas=sigmas.to(device, torch.float32),
        noiser=GaussianNoiser(generator=torch.Generator(device).manual_seed(seed)),
        modalities=VideoAudio(video=spec(video_latent, text["video"], guides),
                              audio=spec(audio_latent, text["audio"]) if audio else None),
        loop=partial(euler_ancestral_denoising_loop, noise_seed=seed + 10000,
                     new_noise_fn=separate_noise(seed + 10000), model_dtype=dtype),
    )
    return video.latent, sound.latent if sound is not None else None


__all__ = ["dequantize", "generate", "load_transformer", "unpack", "weight_gb"]
