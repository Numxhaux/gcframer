"""Runs inside Blender (see tests/test_blender_addon.py):
blender -b --factory-startup --python-exit-code 1 --python vse_check.py -- ADDON_PARENT WORKDIR
Builds a sequencer edit, checks the converted timeline and writes Blender's own renders of some frames
(bl_NNNN.png) for the test to compare with gcframer's."""
import json
import math
import os
import sys

import bpy

parent, work = sys.argv[sys.argv.index("--") + 1:][:2]
sys.path.insert(0, parent)
import gcframer_addon  # noqa: E402

gcframer_addon.register()
NEW = bpy.app.version >= (4, 4)
sc = bpy.context.scene
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 320, 180, 100
sc.render.fps, sc.frame_start, sc.frame_end = 24, 1, 120
sc.view_settings.view_transform = "Standard"
ed = sc.sequence_editor_create()
col = ed.strips if hasattr(ed, "strips") else ed.sequences


def effect(name, kind, channel, start, length, **inputs):
    if inputs and not NEW:
        inputs = {"seq1": inputs["input1"], "seq2": inputs["input2"]}
    try:                                    # Blender 5: length; earlier: frame_end
        return col.new_effect(name, kind, channel=channel, frame_start=start, length=length, **inputs)
    except TypeError:
        return col.new_effect(name, kind, channel=channel, frame_start=start, frame_end=start + length, **inputs)


a = col.new_image("A", os.path.join(work, "a.png"), channel=1, frame_start=1)
a.frame_final_duration = 47                               # frames 1..47
mov = col.new_movie("Clip", os.path.join(work, "clip.mp4"), channel=2, frame_start=37)   # 72 frames: 37..108
cross = effect("X", "CROSS", 3, 37, 11, input1=a, input2=mov)       # 37..47 -> cut at 42
tr = a.transform
tr.scale_x = tr.scale_y = 1.0
for f, sv, ox in ((1, 1.0, 0.0), (42, 1.3, 32.0)):
    tr.scale_x, tr.scale_y, tr.offset_x = sv, sv, ox
    for p in ("scale_x", "scale_y", "offset_x"):
        tr.keyframe_insert(p, frame=f)
txt = effect("Title", "TEXT", 4, 10, 50)                    # 10..59
txt.text, txt.font_size, txt.location = "Hello", 24, (0.5, 0.2)
txt.blend_alpha = 0.0
txt.keyframe_insert("blend_alpha", frame=10)
txt.blend_alpha = 1.0
txt.keyframe_insert("blend_alpha", frame=20)
black = effect("Black", "COLOR", 5, 100, 9)                 # 100..108: fade to black over the clip
black.color = (0, 0, 0)
black.blend_alpha = 0.0
black.keyframe_insert("blend_alpha", frame=100)
black.blend_alpha = 1.0
black.keyframe_insert("blend_alpha", frame=108)
music = col.new_sound("Music", os.path.join(work, "music.wav"), channel=6, frame_start=1)
music.gcframer.role = "DUCK"
voice = col.new_sound("Voice", os.path.join(work, "voice.wav"), channel=7, frame_start=30)
voice.gcframer.role = "VOICE"
cam_scene = bpy.data.scenes.new("Shot")
cam_scene.render.resolution_x, cam_scene.render.resolution_y = 320, 180
cam_scene.render.engine = "CYCLES"
cam_scene.cycles.samples, cam_scene.cycles.use_denoising = 2, False
cd = bpy.data.cameras.new("cam")
cam = bpy.data.objects.new("cam", cd)
cam_scene.collection.objects.link(cam)
cam.location, cam.rotation_euler = (0, -6, 0), (math.radians(90), 0, 0)
cam_scene.camera = cam
me = bpy.data.meshes.new("box")
me.from_pydata([(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1), (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)], [],
               [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)])
cam_scene.collection.objects.link(bpy.data.objects.new("box", me))
scn = col.new_scene("SceneStrip", cam_scene, channel=1, frame_start=109)
scn.frame_final_duration = 12                              # 109..120
g = sc.gcframer
g.source, g.output_dir, g.width, g.height, g.backend, g.grain = "SEQUENCER", os.path.join(work, "out"), 320, 180, "CPU", 0.0

tl = gcframer_addon.build_timeline(sc)
shots = tl["shots"]
print("SHOTS", [(s["id"], round(s["duration"] * 24), [L.get("name") for L in s["layers"]]) for s in shots])
assert [round(s["duration"] * 24) for s in shots] == [41, 58, 9, 12], shots
assert [L["name"] for L in shots[0]["layers"]] == ["A", "Title"]
assert abs(shots[1]["transition"] - 11 / 24) < 1e-6 and shots[1]["layers"][0]["name"] == "Clip"
assert abs(shots[1]["layers"][0]["video_start"] - 5 / 24) < 1e-6           # the clip starts at 37, the shot at 42
m = shots[0]["layers"][0]["move"]
assert m["zoom"][0] == 1.0 and abs(m["zoom"][1] - 1.3) < 1e-4 and abs(m["offset"][1][0] - 0.1) < 1e-4, m
ttl = shots[0]["layers"][1]
assert abs(ttl["start"] - 9 / 24) < 1e-6 and ttl["opacity"]["keys"][0][1] == 0.0, ttl
assert shots[2]["wash"]["color"] == [0, 0, 0] and "keys" in shots[2]["wash"]["amount"]
assert shots[3]["layers"][0]["src"].endswith("scene__SceneStrip.png")
au = {t["name"]: t for t in tl["audio"]}
assert au["Music"].get("duck") and au["Voice"].get("voice") and abs(au["Voice"]["start"] - 29 / 24) < 1e-6, au

assert bpy.ops.gcframer.render_stills() == {"FINISHED"}                    # the scene strip's still
assert os.path.exists(os.path.join(work, "out", "stills", "scene__SceneStrip.png"))
assert bpy.ops.gcframer.write_timeline() == {"FINISHED"}
for f in (5, 30, 70, 104, 115):                                            # Blender's own render of the edit
    sc.frame_set(f)
    sc.render.filepath = os.path.join(work, f"bl_{f:04d}.png")
    sc.render.image_settings.file_format, sc.render.image_settings.color_mode = "PNG", "RGB"
    sc.render.image_settings.color_depth = "8"
    bpy.ops.render.render(write_still=True)
gcframer_addon.unregister()
print("VSE CHECK OK")
