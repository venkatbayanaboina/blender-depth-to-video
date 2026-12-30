"""Build a small animated scene for trying the pipeline.

    blender -b --factory-startup --python blender/make_demo_scene.py -- scenes/demo.blend
"""
import math
import sys
from pathlib import Path

import bpy

out = Path(sys.argv[sys.argv.index("--") + 1]).resolve()
bpy.ops.wm.read_factory_settings(use_empty=True)
scene = bpy.context.scene
scene.render.fps, scene.frame_start, scene.frame_end = 24, 1, 121  # 5 seconds


def key(ob, path, *pairs):
    for frame, value in pairs:
        setattr(ob, path, value)
        ob.keyframe_insert(path, frame=frame)


bpy.ops.mesh.primitive_plane_add(size=40)
for i in range(6):  # a street: blocks of different heights on both sides
    for side in (-1, 1):
        h = 2.5 + (i * 7 + side * 3) % 4
        bpy.ops.mesh.primitive_cube_add(size=1, location=(side * 4.5, i * 3.5, h / 2))
        bpy.context.object.scale = (2.5, 2.6, h)

# A simple car driving down the street, away from the camera
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, 0, 0.55))
car = bpy.context.object
car.scale = (1.5, 3.0, 0.7)
bpy.ops.mesh.primitive_cube_add(size=1, location=(0, -0.1, 1.15))
cabin = bpy.context.object
cabin.scale = (1.25, 1.6, 0.6)
for x in (-0.75, 0.75):
    for y in (-0.95, 0.95):
        bpy.ops.mesh.primitive_cylinder_add(radius=0.36, depth=0.25, location=(x, y, 0.36),
                                            rotation=(0, math.pi / 2, 0))
        wheel = bpy.context.object
        wheel.parent = car
        wheel.matrix_parent_inverse = car.matrix_world.inverted()
cabin.parent = car
bpy.context.view_layer.update()
cabin.matrix_parent_inverse = car.matrix_world.inverted()
for w in car.children:
    w.matrix_parent_inverse = car.matrix_world.inverted()
key(car, "location", (1, (0, 0, 0.55)), (121, (0, 10, 0.55)))

target = bpy.data.objects.new("target", None)
scene.collection.objects.link(target)
key(target, "location", (1, (0, 1, 0.8)), (121, (0, 10, 0.8)))
cam = bpy.data.objects.new("camera", bpy.data.cameras.new("camera"))
cam.data.lens = 32
scene.collection.objects.link(cam)
key(cam, "location", (1, (1.8, -8, 2.2)), (121, (-1.2, 0, 2.6)))
track = cam.constraints.new("TRACK_TO")
track.target, track.track_axis, track.up_axis = target, "TRACK_NEGATIVE_Z", "UP_Y"
scene.camera = cam

out.parent.mkdir(parents=True, exist_ok=True)
bpy.ops.wm.save_as_mainfile(filepath=str(out))
print("saved", out)
