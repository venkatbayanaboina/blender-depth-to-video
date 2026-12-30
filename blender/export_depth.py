"""Export a depth video from a .blend file, ready for LTX-2.5 with depth control.

    blender -b scene.blend --python blender/export_depth.py -- --out out/my_clip

Writes  <out>/depth/0000.png ...  8-bit grey, near = white, far/background = black
        <out>/meta.json           frame rate, size and the near/far range used
        <out>.zip                 both of the above, to upload to Colab or Kaggle
        <out>.mp4                 preview (only if ffmpeg is installed)

One near/far range is used for the whole clip. Scaling each frame on its own
would make a still object change brightness, which shows up as flicker.

The .blend file is never saved, so your scene is not modified.
Known limit: transparent (alpha cut-out) materials are treated as solid.
"""
import argparse
import json
import math
import shutil
import struct
import subprocess
import sys
import tempfile
import zipfile
import zlib
from pathlib import Path

import bpy
import numpy as np


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser(prog="export_depth.py")
    p.add_argument("--out", required=True, help="output folder for this clip")
    p.add_argument("--frames", type=int, default=97, help="must be 8n+1 (49, 97, 121...); 97 is 4 seconds")
    p.add_argument("--fps", type=float, default=24.0, help="the model works best at 24 fps")
    p.add_argument("--width", type=int, default=768)
    p.add_argument("--height", type=int, default=448)
    p.add_argument("--start", type=int, help="first scene frame (default: scene start)")
    p.add_argument("--near", type=float, help="fix the near distance, in scene units")
    p.add_argument("--far", type=float, help="fix the far distance, in scene units")
    a = p.parse_args(argv)
    if a.frames < 1 or a.frames % 8 != 1:
        p.error("--frames must be 8n+1, for example 49, 97 or 121")
    if a.width % 64 or a.height % 64:
        p.error("--width and --height must be divisible by 64")
    if a.near is not None and a.near <= 0:
        p.error("--near must be above 0")
    if a.near is not None and a.far is not None and a.far <= a.near:
        p.error("--far must be greater than --near")
    return a


def depth_material():
    """A material that shines with brightness = distance along the camera axis."""
    mat = bpy.data.materials.new("__depth__")
    if mat.node_tree is None:  # always present from Blender 5 on
        mat.use_nodes = True
    nodes, links = mat.node_tree.nodes, mat.node_tree.links
    nodes.clear()
    cam = nodes.new("ShaderNodeCameraData")
    emit = nodes.new("ShaderNodeEmission")
    out = nodes.new("ShaderNodeOutputMaterial")
    links.new(cam.outputs["View Z Depth"], emit.inputs["Color"])
    links.new(emit.outputs["Emission"], out.inputs["Surface"])
    return mat


def setup(scene, args):
    """Change the in-memory scene so a render gives raw depth, with 0 = background."""
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y, r.resolution_percentage = args.width, args.height, 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1.0
    r.use_border = r.use_motion_blur = r.use_freestyle = False
    r.use_compositing = r.use_sequencer = False
    r.film_transparent = False
    r.image_settings.file_format = "OPEN_EXR"
    r.image_settings.color_mode = "RGB"
    r.image_settings.color_depth = "32"

    c = scene.cycles
    # One unfiltered sample per pixel: averaging near and far samples at an edge
    # would invent a depth where there is no surface.
    c.samples = 1
    c.use_adaptive_sampling = c.use_denoising = c.use_animated_seed = False
    c.pixel_filter_type = "BOX"
    c.max_bounces = 0
    c.sample_clamp_direct = c.sample_clamp_indirect = 0.0

    world = bpy.data.worlds.new("__black__")
    if world.node_tree is None:
        world.use_nodes = True
    world.node_tree.nodes.clear()
    scene.world = world

    mat = depth_material()
    for layer in scene.view_layers:
        layer.material_override = mat
    for ob in scene.objects:
        if ob.type == "LIGHT":
            ob.hide_render = True
        elif ob.type == "CAMERA":
            ob.data.dof.use_dof = False


def frame_times(scene, args):
    """Sample the animation in real time, so a 24 fps scene keeps its speed at 25 fps."""
    start = scene.frame_start if args.start is None else args.start
    step = scene.render.fps / scene.render.fps_base / args.fps
    available = int((scene.frame_end - start) / step + 1e-6) + 1
    count = args.frames
    if available < count:
        count = (available - 1) // 8 * 8 + 1
        if count < 1:
            sys.exit(f"ERROR: --start {start} is after the scene's last frame {scene.frame_end}")
        print(f"NOTE: the scene only covers {available} frames at {args.fps:g} fps; exporting {count}")
    return [start + i * step for i in range(count)]


def render_depth(scene, times, tmp):
    clip = []
    for i, t in enumerate(times):
        whole = math.floor(t)
        scene.frame_set(whole, subframe=t - whole)
        scene.render.filepath = str(tmp / f"{i:04d}.exr")
        bpy.ops.render.render(write_still=True)
        img = bpy.data.images.load(scene.render.filepath)
        w, h = img.size
        px = np.empty(w * h * img.channels, dtype=np.float32)
        img.pixels.foreach_get(px)
        clip.append(px.reshape(h, w, img.channels)[::-1, :, 0].copy())
        bpy.data.images.remove(img)
        Path(scene.render.filepath).unlink()
        print(f"depth frame {i + 1}/{len(times)}", flush=True)
    return np.stack(clip)


def normalise(z, near, far):
    """Inverse depth scaled to 0..1 over the whole clip. Background stays 0."""
    hit = z > 0
    if not hit.any():
        sys.exit("ERROR: the camera sees no objects in this clip")
    seen = z[hit]
    # Ignore the extreme 0.5% so one stray surface can't squash the contrast.
    near = float(np.percentile(seen, 0.5)) if near is None else near
    far = float(np.percentile(seen, 99.5)) if far is None else far
    if far - near < 1e-6 * max(near, 1e-6):
        far = near * 2  # everything is at one distance: show it as white
    inv = np.zeros_like(z)
    inv[hit] = (1 / seen - 1 / far) / (1 / near - 1 / far)
    # Keep real surfaces at 1/255 or above, so they differ from empty background.
    inv[hit] = np.clip(inv[hit], 1 / 255, 1)
    return np.rint(inv * 255).astype(np.uint8), near, far


def write_png(path, grey):
    """Minimal 8-bit grey PNG writer; avoids Blender's colour management."""
    h, w = grey.shape
    raw = np.hstack([np.zeros((h, 1), np.uint8), grey]).tobytes()

    def chunk(tag, data):
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    path.write_bytes(b"\x89PNG\r\n\x1a\n"
                     + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def main():
    args = parse_args()
    scene = bpy.context.scene
    if scene.camera is None:
        sys.exit("ERROR: the scene has no active camera")
    out = Path(args.out).resolve()
    depth_dir = out / "depth"
    if depth_dir.exists() and any(depth_dir.iterdir()):
        sys.exit(f"ERROR: {depth_dir} already has files in it; choose another --out")

    times = frame_times(scene, args)
    setup(scene, args)
    with tempfile.TemporaryDirectory() as tmp:
        z = render_depth(scene, times, Path(tmp))
    grey, near, far = normalise(z, args.near, args.far)

    depth_dir.mkdir(parents=True, exist_ok=True)
    for i, frame in enumerate(grey):
        write_png(depth_dir / f"{i:04d}.png", frame)
    meta = {"frames": len(grey), "fps": args.fps, "width": args.width, "height": args.height,
            "near": near, "far": far, "encoding": "inverse depth, near=255, background=0",
            "scene_frames": [times[0], times[-1]]}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))

    archive = out.with_name(out.name + ".zip")
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_STORED) as zf:
        zf.write(out / "meta.json", "meta.json")
        for p in sorted(depth_dir.glob("*.png")):
            zf.write(p, f"depth/{p.name}")

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(args.fps),
                        "-i", str(depth_dir / "%04d.png"), "-pix_fmt", "yuv420p",
                        str(out.with_name(out.name + ".mp4"))], check=False)
    print(f"DONE: {len(grey)} frames, near={near:.3f} far={far:.3f} -> {archive}")


try:
    main()
except Exception:
    # Blender exits with 0 after a Python error unless told otherwise.
    import traceback
    traceback.print_exc()
    sys.exit(1)
