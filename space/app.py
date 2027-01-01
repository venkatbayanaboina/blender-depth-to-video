"""Web page for the smaller LTX-2.5: text, and optionally a Blender depth map, to a silent clip.

Made for a free Hugging Face Space on ZeroGPU. The video model waits on the GPU side all the time.
The text encoder is three times bigger, so it is loaded only for a prompt that wasn't used before.
"""
import os

# ZeroGPU gives out a slice of a GPU, where PyTorch's usual memory manager can crash
os.environ.setdefault("PYTORCH_ALLOC_CONF", "backend:cudaMallocAsync")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "backend:cudaMallocAsync")

import spaces   # must come before torch

import hashlib
import json
import random
import tempfile
import time
from pathlib import Path

import gradio as gr
import torch
from huggingface_hub import hf_hub_download

import ltx_gguf   # before depth_guide: its imports must come first
import depth_guide
import remove_audio
from ltx_core.tiling import DimensionSizeConfig, TileSizeConfig
from ltx_core.types import VideoPixelShape
from ltx_pipelines.utils.blocks import ImageConditioner, PromptEncoder, VideoDecoder
from ltx_pipelines.utils.helpers import ensure_tiling_config
from ltx_pipelines.utils.media_io import encode_video
from ltx_pipelines.utils.model_paths import ModelPaths

SMALL_REPO = "venkatnani2750/LTX-2.5-video-only-GGUF"
SMALL_MODEL = "ltx-2.5-video-only-UD-Q3_K_XL.gguf"
REPO = "unsloth/LTX-2.5-GGUF"
TEXT_ENCODER = "text_encoders/gemma4-12b-with-proj-ltx-2.5-bf16.safetensors"
VIDEO_VAE = "vae/ltx-2.5-video-vae-conv-bf16.safetensors"
BIG_FILE = f"https://huggingface.co/{REPO}/resolve/main/diffusion_models/ltx-2.5-22b-distilled-transformer-bf16.safetensors"
ADAPTER_REPO = "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control"
ADAPTER = "ltx-2.3-22b-ic-lora-union-control-ref0.5.safetensors"

WIDTH, HEIGHT, FPS = 768, 448, 24.0   # without a depth map; with one, the video takes its shape and speed
MAX_FRAMES = 97                       # 4 seconds: the longest clip this project has tested
MAX_SEED = 2**31 - 1

# GPU seconds to ask for. ZeroGPU stops a clip that runs over, and refuses one that asks for more than
# the visitor has left today (it counts these 1.5 times). Lower them once the real times are known.
START_SECONDS, NEW_PROMPT_SECONDS, DEPTH_SECONDS, SECONDS_PER_FRAME = 25, 40, 15, 0.55

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
WORK = Path(tempfile.gettempdir()) / "ltx_space"
PROMPTS = WORK / "prompts"
PROMPTS.mkdir(parents=True, exist_ok=True)


def fetch_weights(source, out, keep):
    """Download only the weights whose name passes `keep` from a large .safetensors file."""
    src = remove_audio.Source(source)
    meta, tensors = remove_audio.read_safetensors(src)
    kept = [t for t in tensors if keep(t[0])]
    header, offset = {"__metadata__": meta}, 0
    for name, info, _, length in kept:
        header[name] = {**info, "data_offsets": [offset, offset + length]}
        offset += length
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    part = out.with_suffix(".part")
    with open(part, "wb") as f:
        f.write(len(raw).to_bytes(8, "little") + raw)
        for _, _, start, length in kept:
            for data in src.stream(start, length):
                f.write(data)
    part.rename(out)
    return meta


print("downloading the models (about 40 GB, only when the page starts)", flush=True)
small_file = hf_hub_download(SMALL_REPO, SMALL_MODEL)
encoder_file = hf_hub_download(REPO, TEXT_ENCODER)
video_vae = hf_hub_download(REPO, VIDEO_VAE)
adapter = hf_hub_download(ADAPTER_REPO, ADAPTER)
prompt_part = WORK / "prompt_part.safetensors"
config = json.loads(fetch_weights(BIG_FILE, prompt_part, keep=lambda name: "embeddings_connector" in name)["config"])

model = ltx_gguf.load_transformer(small_file, config, DEVICE)
print(f"ready: video model {ltx_gguf.weight_gb(model):.2f} GB", flush=True)


def prompt_file(prompt):
    return PROMPTS / f"{hashlib.sha256(prompt.encode()).hexdigest()}.pt"


def encode_prompt(prompt):
    """Turn the prompt into numbers for the video model, or reuse them if this prompt was used before."""
    path = prompt_file(prompt)
    if path.exists():
        return torch.load(path)
    with torch.inference_mode():
        encode = PromptEncoder(ModelPaths.from_split(transformer_path=str(prompt_part), text_encoder_path=encoder_file),
                               torch.bfloat16, torch.device(DEVICE))
        text = {"video": encode([prompt])[0].video_encoding.cpu().clone()}
    part = path.with_suffix(f".{os.getpid()}.part")
    torch.save(text, part)
    part.rename(path)
    return text


def gpu_seconds(prompt, depth, frames, *_):
    seconds = START_SECONDS + SECONDS_PER_FRAME * frames
    return round(seconds + NEW_PROMPT_SECONDS * (not prompt_file(prompt).exists()) + DEPTH_SECONDS * (depth is not None))


@spaces.GPU(duration=gpu_seconds)
def generate(prompt, depth, frames, width, height, fps, strength, seed):
    """The part that uses GPU time. Returns the clip and how long each step took."""
    times, last = {}, time.time()

    def done(step):
        nonlocal last
        times[step], last = time.time() - last, time.time()

    text = encode_prompt(prompt)
    done("reading the prompt")
    guides, take_off = [], lambda: None
    if depth is not None:
        encoder = ImageConditioner(video_vae, torch.float32, torch.device(DEVICE))
        guides = [depth_guide.make_guide(depth, encoder, width=width, height=height,
                                         scale=depth_guide.read_scale(adapter), device=DEVICE)]
        take_off = depth_guide.add_adapter(model, adapter, strength)
        done("depth map")
    try:
        with ltx_gguf.unpack(model):   # more memory than a T4 has, but much less repeated work
            video, _ = ltx_gguf.generate(model, config, text, audio=False, guides=guides, seed=seed, width=width,
                                         height=height, frames=frames, fps=fps, device=DEVICE)
    finally:
        take_off()   # the next visitor may not use a depth map
    if not torch.isfinite(video).all():
        raise gr.Error("The model gave invalid numbers. Try another seed.")
    done("making the video")

    tiles = ensure_tiling_config(
        TileSizeConfig(frames=DimensionSizeConfig(48, 24), height=DimensionSizeConfig(384, 64), width=DimensionSizeConfig(384, 64)),
        vae_checkpoint_path=video_vae,
        video_shape=VideoPixelShape(batch=1, frames=frames, height=height, width=width, fps=fps))
    with torch.inference_mode():
        parts = VideoDecoder(video_vae, torch.float32, torch.device(DEVICE))(
            video, tiles, torch.Generator(DEVICE).manual_seed(seed))
        pixels = torch.cat([part.float().cpu() for part in parts]).clamp(0, 1)
    done("decoding")
    return pixels, times


def make_clip(prompt, depth_zip, seconds, strength, seed, new_seed):
    """Check everything before any GPU time is used, then make the clip."""
    prompt = (prompt or "").strip()
    if not prompt:
        raise gr.Error("Write what the video should show.")
    depth, width, height, fps = None, WIDTH, HEIGHT, FPS
    frames = min(MAX_FRAMES, int(seconds * FPS) // 8 * 8 + 1)
    if depth_zip:
        try:
            fps = depth_guide.read_depth(depth_zip, 9)[1]
            depth, fps = depth_guide.read_depth(depth_zip, min(MAX_FRAMES, round(seconds * fps) + 1))
        except Exception as error:
            raise gr.Error(f"This depth file can't be used. Upload the .zip that export_depth.py made. ({error})")
        frames, (width, height) = len(depth), depth_guide.video_size(depth, WIDTH * HEIGHT)
    seed = random.randint(0, MAX_SEED) if new_seed or seed is None else int(seed)

    pixels, times = generate(prompt, depth, frames, width, height, fps, strength, seed)
    path = Path(tempfile.mkdtemp(dir=WORK)) / f"clip_{seed}.mp4"
    encode_video(pixels, fps, None, path, None)
    steps = ", ".join(f"{step} {t:.0f} s" for step, t in times.items())
    note = f"{width}x{height}, {frames / fps:.1f} seconds, seed {seed}. GPU time: {sum(times.values()):.0f} s ({steps})."
    print(note, flush=True)
    return str(path), note, seed


with gr.Blocks(title="Text + Blender depth to video", delete_cache=(3600, 86400)) as demo:
    gr.Markdown("""
# Text + Blender depth map → video

Makes silent clips of up to 4 seconds with a [smaller LTX-2.5](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF).
Code and experiments: [GitHub](https://github.com/venkatbayanaboina/blender-depth-to-video).

**Sign in to Hugging Face first.** Free accounts get 5 minutes of GPU time a day; without signing in it is too little for a full clip.
""")
    with gr.Row():
        with gr.Column():
            prompt = gr.Textbox(label="What should the video show?", lines=4, max_length=2000, placeholder=(
                "A red vintage car drives down a narrow city street between tall brick buildings at golden hour, "
                "wet asphalt with warm reflections, realistic, cinematic, highly detailed."))
            depth_zip = gr.File(label="Blender depth map (optional): the .zip from export_depth.py", file_types=[".zip"], type="filepath")
            seconds = gr.Slider(1, 4, value=4, step=1, label="Seconds")
            with gr.Accordion("More settings", open=False):
                strength = gr.Slider(0.3, 1.0, value=1.0, step=0.1, label="How closely to follow the depth map")
                new_seed = gr.Checkbox(True, label="A new version every time")
                seed = gr.Number(42, label="Seed (the same seed gives the same clip)", precision=0, minimum=0, maximum=MAX_SEED)
            button = gr.Button("Make the clip", variant="primary")
        with gr.Column():
            clip = gr.Video(label="Your clip", autoplay=True, loop=True)
            note = gr.Markdown()
    gr.Markdown("""
---
**These clips are AI-generated and carry no hidden AI mark, so say that they are AI-made when you share them.** Education and research project.
The model is a changed version of LTX-2.5 by Lightricks. By using this page you accept the
[LTX-2.x Community License](https://huggingface.co/venkatnani2750/LTX-2.5-video-only-GGUF/blob/main/LICENSE), including the use
restrictions in Section 4 and Attachment A. Companies with $10 million or more in yearly revenue need a paid licence from Lightricks.
Don't imitate real people without their consent. Not an official Lightricks page.
""")
    button.click(make_clip, [prompt, depth_zip, seconds, strength, seed, new_seed], [clip, note, seed])

if __name__ == "__main__":
    demo.launch(max_file_size="100mb")
