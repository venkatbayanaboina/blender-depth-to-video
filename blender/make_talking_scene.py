"""Build a simple talking person whose mouth opens with a voice recording.

    blender -b --factory-startup --python blender/make_talking_scene.py -- scenes/talking.blend voice/hello.wav

The voice must be a .wav file. To make one from any recording: ffmpeg -i my_voice.m4a voice/my_voice.wav
Export it at 25 fps, the speed the lip-sync step works at:

    blender -b scenes/talking.blend --python blender/export_depth.py -- --out out/talking --fps 25 --far 1.2
"""
import math
import sys
import wave
from pathlib import Path

import bpy
import numpy as np

FPS, FRAMES = 25, 97
STEPS = 5              # head shapes from closed mouth to open mouth
CENTRE = np.array([0.0, 0.0, 1.60])

out, voice = (Path(p).resolve() for p in sys.argv[sys.argv.index("--") + 1:][:2])


def loudness(path):
    """How loud the voice is in each video frame, from 0 to 1."""
    with wave.open(str(path)) as w:
        if w.getsampwidth() != 2:
            sys.exit("ERROR: the .wav must be 16-bit. Convert it with: ffmpeg -i voice.wav -c:a pcm_s16le voice16.wav")
        rate = w.getframerate()
        sound = np.frombuffer(w.readframes(w.getnframes()), "<i2").reshape(-1, w.getnchannels()).mean(1) / 32768
    window = rate / FPS
    level = np.array([np.sqrt(np.mean(part ** 2)) if len(part := sound[int(i * window):int((i + 1) * window)]) else 0
                      for i in range(FRAMES)])
    level = np.clip(level / (np.percentile(level[level > level.max() * 0.05], 90) + 1e-9), 0, 1) ** 0.7
    return np.convolve(np.pad(level, 1, mode="edge"), [0.25, 0.5, 0.25], mode="valid")


# The head is a set of rounded shapes melted together. d(p) < 0 means "inside".
def ball(p, centre, radii):
    radii = np.broadcast_to(np.asarray(radii, float), 3)
    q = (p - np.asarray(centre)) / radii
    n = np.linalg.norm(q, axis=1)
    return n * (n - 1) / np.maximum(np.linalg.norm(q / radii, axis=1), 1e-9)


def rod(p, a, b, ra, rb):
    a, b = np.asarray(a, float), np.asarray(b, float)
    t = np.clip((p - a) @ (b - a) / ((b - a) @ (b - a)), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * (b - a), axis=1) - (ra + (rb - ra) * t)


def join(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b + (a - b) * h - k * h * (1 - h)


def cut(a, b, k):
    return -join(-a, b, k)


def face(p, mouth):
    """Front of the face is -Y. `mouth` is 0 closed to 1 open."""
    drop = 0.020 * mouth
    d = ball(p, (0, 0.012, 0.040), (0.074, 0.094, 0.090))                                # skull
    d = join(d, ball(p, (0, -0.022, -0.040 - drop * 0.4), (0.063, 0.066, 0.080)), 0.03)  # face and jaw
    d = join(d, ball(p, (0, -0.070, -0.098 - drop), (0.020, 0.015, 0.014)), 0.03)        # chin
    for s in (-1, 1):
        d = join(d, ball(p, (s * 0.036, -0.062, -0.012), 0.020), 0.03)                   # cheek
        d = join(d, ball(p, (s * 0.027, -0.076, 0.034), (0.021, 0.011, 0.007)), 0.018)   # brow
        d = cut(d, ball(p, (s * 0.031, -0.105, 0.013), (0.018, 0.026, 0.012)), 0.012)    # eye socket
        d = join(d, ball(p, (s * 0.031, -0.0700, 0.012), (0.0135, 0.0125, 0.0105)), 0.003)  # eye
    d = join(d, rod(p, (0, -0.086, 0.022), (0, -0.110, -0.020), 0.006, 0.0095), 0.012)  # nose
    for s in (-1, 1):
        d = join(d, ball(p, (s * 0.011, -0.099, -0.023), 0.0075), 0.006)
    d = join(d, ball(p, (0, -0.089, -0.0515 + 0.002 * mouth), (0.023, 0.0105, 0.0055)), 0.006)   # upper lip
    d = join(d, ball(p, (0, -0.087, -0.0635 - drop), (0.020, 0.0110, 0.0065)), 0.006)            # lower lip
    gap = 0.0010 + 0.5 * drop
    return cut(d, ball(p, (0, -0.100, -0.0575 - 0.5 * drop), (0.019, 0.034 * min(1, 0.3 + mouth), gap)), 0.002)


def hair(p):
    """Hair to the jaw line, with an opening for the face."""
    d = ball(p, (0, 0.026, 0.045), (0.090, 0.106, 0.104))
    d = join(d, ball(p, (0, 0.030, -0.050), (0.094, 0.075, 0.085)), 0.05)
    return cut(d, ball(p, (0, -0.110, -0.040), (0.066, 0.120, 0.108)), 0.015)


def surface(directions, shape):
    """Distance from the head's centre to the outermost skin along each direction."""
    r = np.linspace(0.19, 0.03, 65)
    outside = np.full(len(directions), 0.0)
    found = np.zeros(len(directions), bool)
    for far, near in zip(r[:-1], r[1:]):
        todo = np.where(~found)[0]
        if not len(todo):
            break
        hit = todo[shape(directions[todo] * near) < 0]
        lo, hi = np.full(len(hit), near), np.full(len(hit), far)
        for _ in range(12):
            mid = (lo + hi) / 2
            inside = shape(directions[hit] * mid[:, None]) < 0
            lo, hi = np.where(inside, mid, lo), np.where(inside, hi, mid)
        outside[hit], found[hit] = lo, True
    return outside


def new_object(name, verts, faces):
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(verts, [], faces)
    mesh.polygons.foreach_set("use_smooth", np.ones(len(mesh.polygons), bool))
    ob = bpy.data.objects.new(name, mesh)
    bpy.context.scene.collection.objects.link(ob)
    return ob


def dome(rows=300, cols=480):
    """Directions covering a ball, packed more tightly around the front of the face."""
    u = np.linspace(-1, 1, cols, endpoint=False)
    turn = np.pi * (0.45 * u + 0.55 * u ** 3)
    tilt = np.linspace(-np.pi / 2 + 0.01, np.pi / 2 - 0.01, rows)
    turn, tilt = np.meshgrid(turn, tilt)
    points = np.stack([np.sin(turn) * np.cos(tilt), -np.cos(turn) * np.cos(tilt), np.sin(tilt)], -1).reshape(-1, 3)
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(cols), indexing="ij")
    k = (j + 1) % cols
    faces = np.stack([i * cols + j, i * cols + k, (i + 1) * cols + k, (i + 1) * cols + j], -1).reshape(-1, 4)
    return points, faces


bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.frame_start, scene.frame_end = FPS, 1, FRAMES

neck_joint = bpy.data.objects.new("head control", None)   # turns the whole head
neck_joint.location = CENTRE + (0, 0.02, -0.09)
scene.collection.objects.link(neck_joint)

points, faces = dome()
poses = [points * surface(points, lambda p, m=m: face(p, m))[:, None] for m in np.linspace(0, 1, STEPS)]
head = new_object("head", poses[0], faces)
head.shape_key_add(name="closed")
for i, pose in enumerate(poses[1:], 1):
    head.shape_key_add(name=f"open {i}").data.foreach_set("co", pose.astype(np.float32).ravel())

r = surface(points, hair)
keep = (r > 0)[faces].all(1)
top = new_object("hair", points * r[:, None], faces[keep])
for ob in (head, top):
    ob.parent = neck_joint
    ob.location = CENTRE - np.array(neck_joint.location)

bpy.ops.mesh.primitive_cylinder_add(vertices=64, radius=0.050, depth=0.20, location=CENTRE + (0, 0.022, -0.14))
bpy.ops.object.shade_smooth()
for name, where, size in (("chest", (0, 0.04, -0.385), (0.17, 0.105, 0.24)), ("left shoulder", (0.105, 0.04, -0.262), (0.115, 0.07, 0.075)),
                          ("right shoulder", (-0.105, 0.04, -0.262), (0.115, 0.07, 0.075)), ("collar", (0, 0.035, -0.190), (0.12, 0.065, 0.045))):
    bpy.ops.mesh.primitive_uv_sphere_add(segments=64, ring_count=48, location=CENTRE + where)
    bpy.context.object.name, bpy.context.object.scale = name, size
    bpy.ops.object.shade_smooth()

# The mouth follows the voice; every frame blends the two nearest head shapes
level = loudness(voice)
for frame, value in enumerate(level, 1):
    place = value * (STEPS - 1)
    for i in range(1, STEPS):
        block = head.data.shape_keys.key_blocks[f"open {i}"]
        block.value = max(0.0, 1 - abs(place - i))
        block.keyframe_insert("value", frame=frame)
for frame, (nod, lean, turn) in ((1, (0, 0, -7)), (30, (3, 1, -2)), (60, (-1, -1, 4)), (FRAMES, (2, 0, 7))):
    neck_joint.rotation_euler = [math.radians(a) for a in (nod, lean, turn)]
    neck_joint.keyframe_insert("rotation_euler", frame=frame)

camera = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
camera.data.lens, camera.data.clip_start = 50, 0.01
scene.collection.objects.link(camera)
scene.camera = camera
target = bpy.data.objects.new("target", None)
target.location = CENTRE + (0, 0, -0.012)
scene.collection.objects.link(target)
track = camera.constraints.new("TRACK_TO")
track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
for frame, x, y in ((1, 0.05, -0.88), (FRAMES, -0.02, -0.82)):
    camera.location = CENTRE + (x, y, 0.0)
    camera.keyframe_insert("location", frame=frame)

out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out), compress=True)
print("saved", out, "| mouth open per frame:", " ".join(f"{v:.1f}" for v in level[::4]))
