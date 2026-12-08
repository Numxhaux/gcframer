"""Runs inside Blender (see tests/test_blender_addon.py):
blender -b --factory-startup --python-exit-code 1 --python addon_check.py -- ADDON_PARENT WORKDIR
Builds a small scene, checks the projection and the timeline, renders stills and a video through gcframer."""
import json
import math
import os
import subprocess
import sys

import bpy

parent, work = sys.argv[sys.argv.index("--") + 1:][:2]
sys.path.insert(0, parent)
import gcframer_addon  # noqa: E402

gcframer_addon.register()

sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising = "CPU", 2, False
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 320, 180, 100
sc.render.fps, sc.render.fps_base = 24, 1.0
sc.frame_start, sc.frame_end = 1, 24
cam = bpy.data.objects["Camera"]
cam.location, cam.rotation_euler = (0, -10, 1), (math.radians(90), 0, 0)      # looking along +y
cam.data.lens, cam.data.sensor_width, cam.data.sensor_fit = 50, 36, "AUTO"
bpy.ops.object.camera_add(location=(0, -10, 1), rotation=(math.radians(90), 0, math.radians(180)))   # looking along -y
cam2 = bpy.context.active_object
bpy.ops.object.empty_add(location=(0, -5, 1))
fire = bpy.context.active_object
fire.empty_display_size = 1.0
fire.gcframer.fire = fire.gcframer.embers = True
fire.gcframer.frames = os.path.join(work, "fire")
bpy.ops.object.empty_add(location=(0, -12, 1))      # behind the first camera: must be skipped
behind = bpy.context.active_object
behind.gcframer.fire = True
behind.gcframer.frames = os.path.join(work, "fire")
a = sc.timeline_markers.new("A", frame=1)
a.camera = cam
b = sc.timeline_markers.new("B", frame=13)
b.camera = cam2
b.gcframer.move, b.gcframer.transition, b.gcframer.caption = "PAN_RIGHT", 0.25, "Second shot"
sc.view_layers[0].name = "Plate"
sc.view_layers.new("Foreground")
g = sc.gcframer
g.output_dir, g.width, g.height, g.backend = os.path.join(work, "out"), 320, 180, "CPU"

# projection: straight ahead at distance 5 -> centre; 1 unit tall vs a 36/50*5*9/16 = 2.025 unit tall view
sc.frame_set(1)
(ax, ay), h = gcframer_addon.project(sc, cam, fire)
assert abs(ax - 0.5) < 1e-4 and abs(ay - 0.5) < 1e-4, (ax, ay)
assert abs(h - 1 / 2.025) < 1e-3, h
assert gcframer_addon.project(sc, cam, behind) is None

tl = gcframer_addon.build_timeline(sc)
assert [s["id"] for s in tl["shots"]] == ["A", "B"]
assert [s["duration"] for s in tl["shots"]] == [0.5, 0.5]
la, lb = tl["shots"][0]["layers"], tl["shots"][1]["layers"]
assert [x["type"] for x in la] == ["image", "sprite", "particles", "image"], la
assert la[0]["flicker"]["depth"] > 0 and la[3]["name"] == "Foreground"
# the second camera looks the other way: the first fire is behind it, the second one 2 units in front
assert [(x["type"], x["name"]) for x in lb[1:3]] == [("sprite", behind.name), ("image", "Foreground")], lb
assert abs(lb[1]["height"] - 1 / (36 / 50 * 2 * 9 / 16)) < 1e-3 and lb[3]["type"] == "text"
assert tl["shots"][1]["transition"] == 0.25 and tl["shots"][1]["move"]["pan"][0][0] < 0
assert sc.camera == cam and sc.frame_current == 1                          # restored

assert bpy.ops.gcframer.render_stills() == {"FINISHED"}
stills = sorted(os.listdir(os.path.join(work, "out", "stills")))
assert stills == ["A__Foreground.png", "A__Plate.png", "B__Foreground.png", "B__Plate.png"], stills
with open(os.path.join(work, "out", "stills", "A__Foreground.png"), "rb") as f:
    head = f.read(26)
assert (head[24], head[25]) == (16, 6), (head[24], head[25])                 # PNG IHDR: 16 bits, RGBA
assert [v.use for v in sc.view_layers] == [True, True] and not sc.render.film_transparent

assert bpy.ops.gcframer.render_video(blocking=True) == {"FINISHED"}
video = os.path.join(work, "out", "video.mp4")
n = subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                    "stream=nb_read_frames", "-of", "csv=p=0", video], capture_output=True, text=True).stdout.strip()
assert n == "24", n
gcframer_addon.unregister()
print("ADDON CHECK OK")
