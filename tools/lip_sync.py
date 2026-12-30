"""Make the lips in a video match a voice recording, and add the voice to the video.

    setup(folder)                                   once per machine: about 11 GB of downloads
    sync(folder, "clip.mp4", "voice.wav", "out.mp4")

Uses LatentSync 1.5 (https://github.com/bytedance/LatentSync), which redraws only the mouth area. It needs older
package versions than LTX-2.5, so it gets its own Python in `folder` and runs as a separate program. That also means
all its GPU memory is free again when it ends.

Licences: LatentSync's code is Apache 2.0 and its model OpenRAIL++. The face finder's models (InsightFace) are for
non-commercial research only.
"""
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

COMMIT = "a229c3948406bc2cf6eaf4873e662e70c6a04746"
FPS = 25   # the speed LatentSync works at
PACKAGES = """
accelerate==0.26.1 albucore==0.0.24 albumentations==2.0.8 annotated-types==0.7.0 antlr4-python3-runtime==4.9.3
certifi==2025.6.15 cffi==1.17.1 charset-normalizer==3.4.2 coloredlogs==15.0.1 contourpy==1.3.2 cycler==0.12.1
cython==3.1.2 decord==0.6.0 deepcache==0.1.1 diffusers==0.32.2 easydict==1.13 einops==0.7.0 ffmpeg-python==0.2.0
filelock==3.18.0 flatbuffers==25.2.10 fonttools==4.58.4 fsspec==2025.5.1 future==1.0.0 huggingface-hub==0.30.2
humanfriendly==10.0 idna==3.10 imageio==2.31.1 imageio-ffmpeg==0.5.1 importlib-metadata==8.7.0 insightface==0.7.3
jinja2==3.1.6 joblib==1.5.1 kiwisolver==1.4.8 kornia==0.8.0 kornia-rs==0.1.9 lazy-loader==0.4 markupsafe==3.0.2
matplotlib==3.10.3 mpmath==1.3.0 networkx==3.4.2 numpy==1.26.4 nvidia-cublas-cu12==12.4.5.8
nvidia-cuda-cupti-cu12==12.4.127 nvidia-cuda-nvrtc-cu12==12.4.127 nvidia-cuda-runtime-cu12==12.4.127
nvidia-cudnn-cu12==9.1.0.70 nvidia-cufft-cu12==11.2.1.3 nvidia-curand-cu12==10.3.5.147 nvidia-cusolver-cu12==11.6.1.9
nvidia-cusparse-cu12==12.3.1.170 nvidia-nccl-cu12==2.21.5 nvidia-nvjitlink-cu12==12.4.127 nvidia-nvtx-cu12==12.4.127
omegaconf==2.3.0 onnx==1.18.0 onnxruntime==1.21.0 opencv-python-headless==4.9.0.80 packaging==25.0 pillow==11.2.1
prettytable==3.16.0 protobuf==6.31.1 psutil==7.0.0 pycparser==2.22 pydantic==2.11.7 pydantic-core==2.33.2
pyparsing==3.2.3 python-dateutil==2.9.0.post0 pyyaml==6.0.2 regex==2024.11.6 requests==2.32.4 safetensors==0.5.3
scikit-image==0.22.0 scikit-learn==1.7.0 scipy==1.15.3 setuptools==80.9.0 simsimd==6.4.9 six==1.17.0 soundfile==0.13.1
stringzilla==3.12.5 sympy==1.13.1 threadpoolctl==3.6.0 tifffile==2025.5.10 tokenizers==0.21.2 torch==2.5.1
torchvision==0.20.1 tqdm==4.67.1 transformers==4.48.0 triton==3.1.0 typing-extensions==4.14.0 typing-inspection==0.4.1
urllib3==2.5.0 wcwidth==0.2.13 zipp==3.23.0
""".split()


def setup(folder):
    """Install LatentSync and download its models, unless that is already done."""
    folder = Path(folder).resolve()
    assert " " not in str(folder), "LatentSync can't work in a folder with a space in its name"
    if (folder / "ready").exists():
        return
    folder.mkdir(parents=True, exist_ok=True)

    def run(*command, cwd=folder):
        done = subprocess.run([str(c) for c in command], cwd=cwd, text=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if done.returncode:
            raise RuntimeError(f"This step failed: {' '.join(map(str, command[:4]))}\n{done.stdout[-3000:]}")

    print("lip sync 1/3: code")
    code = folder / "LatentSync"
    if not code.exists():
        shutil.rmtree(folder / "partial", ignore_errors=True)
        run("git", "init", "-q", "partial")
        run("git", "fetch", "-q", "--depth", "1", "https://github.com/bytedance/LatentSync.git", COMMIT, cwd=folder / "partial")
        run("git", "checkout", "-q", COMMIT, cwd=folder / "partial")
        (folder / "partial").rename(code)
    print("lip sync 2/3: packages")
    if shutil.which("uv") is None:
        run(sys.executable, "-m", "pip", "install", "-q", "uv")
    uv = [shutil.which("uv")] if shutil.which("uv") else [sys.executable, "-m", "uv"]
    (folder / "packages.txt").write_text("\n".join(PACKAGES))
    shutil.rmtree(folder / "python", ignore_errors=True)
    run(*uv, "venv", "-q", "--python", "3.10", folder / "python")
    run(*uv, "pip", "install", "-q", "--python", folder / "python/bin/python", "-r", folder / "packages.txt")
    print("lip sync 3/3: models")
    from huggingface_hub import hf_hub_download
    for name in ("latentsync_unet.pt", "whisper/tiny.pt"):
        hf_hub_download("ByteDance/LatentSync-1.5", name, local_dir=code / "checkpoints")
    (folder / "ready").touch()


def probe(path, stream, field):
    done = subprocess.run(["ffprobe", "-v", "error", "-select_streams", stream, "-count_packets", "-show_entries",
                           f"stream={field}:format=duration", "-of", "json", str(path)], capture_output=True, text=True)
    info = json.loads(done.stdout or "{}")
    assert info.get("streams"), f"{path} has no {'sound' if stream == 'a:0' else 'picture'} in it, or can't be read"
    return info["streams"][0].get(field), float(info["format"]["duration"])


def ffmpeg(*args):
    done = subprocess.run(["ffmpeg", "-y", "-nostdin", "-loglevel", "error", *map(str, args)], capture_output=True, text=True)
    assert done.returncode == 0, f"ffmpeg failed: {done.stderr[-1500:]}"


def watch_gpu(stop, used):
    """Note the most GPU memory in use, by all programs together."""
    while not stop.wait(0.5):
        try:
            text = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                  capture_output=True, text=True).stdout
            used.append(int(text.split()[0]) * 1.048576e6 / 1e9)
        except (OSError, IndexError, ValueError):
            return


def sync(folder, video, voice, out, seed=1247):
    """Write `out`: the video with matching lips and the voice as its sound. Returns the time and memory it took."""
    folder, video, voice, out = (Path(p).resolve() for p in (folder, video, voice, out))
    work = folder / "work"
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir()

    _, length = probe(video, "v:0", "nb_read_packets")
    _, voice_length = probe(voice, "a:0", "sample_rate")
    if voice_length > length + 0.05:
        print(f"NOTE: the voice is {voice_length:.1f} s but the video is {length:.1f} s, so the end of the voice is cut off")
    ffmpeg("-i", video, "-r", FPS, "-an", "-crf", 12, "-pix_fmt", "yuv420p", work / "in.mp4")
    frames = int(probe(work / "in.mp4", "v:0", "nb_read_packets")[0])
    # Silence after the voice, so that every video frame has sound to go with it
    ffmpeg("-i", voice, "-af", "apad", "-t", frames / FPS + 0.2, "-ac", 1, "-ar", 16000, work / "voice.wav")

    stop, used, start = threading.Event(), [], time.time()
    watcher = threading.Thread(target=watch_gpu, args=(stop, used), daemon=True)
    watcher.start()
    log = work / "log.txt"
    env = {**os.environ, "PYTHONPATH": str(folder / "LatentSync"), "MPLBACKEND": "agg"}   # Colab's own setting breaks matplotlib here
    try:
        with log.open("w") as f:
            code = subprocess.run([str(folder / "python/bin/python"), str(Path(__file__).resolve()), str(work), str(seed)],
                                  cwd=folder / "LatentSync", env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    finally:
        stop.set()
        watcher.join()
    text = log.read_text(errors="replace")
    if "Face not detected" in text:
        raise RuntimeError(f"No face was found in part of {video.name}. The face must be large, facing the camera, and visible in every frame.")
    if code or not (work / "synced.mp4").exists():
        raise RuntimeError(f"The lip-sync program stopped (code {code}). The end of its messages:\n{text[-3000:]}")

    out.parent.mkdir(parents=True, exist_ok=True)
    # LatentSync loses the note that says how the colours are stored. Without it, players show them slightly wrong.
    label = ["-bsf:v", "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1"]
    hd_colours = probe(video, "v:0", "color_space")[0] == "bt709"
    ffmpeg("-i", work / "synced.mp4", "-i", voice, "-map", "0:v", "-map", "1:a", "-af", "apad", "-frames:v", frames, "-t", frames / FPS,
           "-c:v", "libx264", "-crf", 14, "-pix_fmt", "yuv420p", *(label if hd_colours else []), "-c:a", "aac", "-b:a", "192k", work / "done.mp4")
    made = int(probe(work / "done.mp4", "v:0", "nb_read_packets")[0])
    assert made == frames, f"The lip-sync program made {made} frames instead of {frames}"
    shutil.copy(work / "done.mp4", out)
    return {"seconds": round(time.time() - start), "peak_gpu_gb": round(max(used, default=0), 2)}


def worker(work, seed):
    """Runs inside LatentSync's own Python. Same steps as its scripts/inference.py, with two changes to suit a free T4:
    the model goes from disk straight to the GPU (the original needs 10 GB of ordinary memory), and it runs in half
    precision, as it does on newer GPUs."""
    import torch
    from accelerate.utils import set_seed
    from DeepCache import DeepCacheSDHelper
    from diffusers import AutoencoderKL, DDIMScheduler
    from latentsync.models.unet import UNet3DConditionModel
    from latentsync.pipelines.lipsync_pipeline import LipsyncPipeline
    from latentsync.whisper.audio2feature import Audio2Feature
    from omegaconf import OmegaConf

    config = OmegaConf.load("configs/unet/stage2.yaml")   # the 256-pixel settings LatentSync 1.5 was trained with
    data, half = config.data, torch.float16
    with torch.device("meta"):
        unet = UNet3DConditionModel.from_config(OmegaConf.to_container(config.model))
    weights = torch.load("checkpoints/latentsync_unet.pt", map_location="cpu", mmap=True, weights_only=True)["state_dict"]
    torch.nn.Module.load_state_dict(unet, weights, strict=True, assign=True)
    for module in unet.modules():   # one piece at a time, so ordinary memory stays low
        for name, value in list(module._parameters.items()):
            if value is not None:
                module._parameters[name] = torch.nn.Parameter(value.to("cuda", half), requires_grad=False)
        for name, value in list(module._buffers.items()):
            if value is not None:
                module._buffers[name] = value.to("cuda", half if value.is_floating_point() else value.dtype)
    del weights

    vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-mse", torch_dtype=half)
    vae.config.scaling_factor, vae.config.shift_factor = 0.18215, 0
    listen = Audio2Feature(model_path="checkpoints/whisper/tiny.pt", device="cuda", num_frames=data.num_frames,
                           audio_feat_length=data.audio_feat_length)
    pipeline = LipsyncPipeline(vae=vae, audio_encoder=listen, unet=unet, scheduler=DDIMScheduler.from_pretrained("configs")).to("cuda")
    decode = pipeline.decode_latents

    def checked_decode(latents):
        assert torch.isfinite(latents).all(), "The lip-sync model gave invalid numbers"
        return decode(latents)

    pipeline.decode_latents = checked_decode
    faster = DeepCacheSDHelper(pipe=pipeline)
    faster.set_params(cache_interval=3, cache_branch_id=0)
    faster.enable()
    set_seed(seed)
    pipeline(video_path=f"{work}/in.mp4", audio_path=f"{work}/voice.wav", video_out_path=f"{work}/synced.mp4",
             num_frames=data.num_frames, num_inference_steps=20, guidance_scale=1.5, weight_dtype=half,
             width=data.resolution, height=data.resolution, mask_image_path=data.mask_image_path, temp_dir=f"{work}/temp")


if __name__ == "__main__":
    worker(sys.argv[1], int(sys.argv[2]))
