"""Runs inside Blender (see tests/test_blender_addon.py):
blender -b --factory-startup --python-exit-code 1 --python exr_check.py -- ADDON_PARENT WORKDIR
Renders the same shot's stills as PNG and as EXR (with a view LUT baked from the scene) and writes both timelines."""
import math
import os
import sys

import bpy

parent, work = sys.argv[sys.argv.index("--") + 1:][:2]
sys.path.insert(0, parent)
import gcframer_addon  # noqa: E402

gcframer_addon.register()
sc = bpy.context.scene
sc.render.engine = "CYCLES"
sc.cycles.device, sc.cycles.samples, sc.cycles.use_denoising, sc.cycles.seed = "CPU", 8, False, 1
sc.render.resolution_x, sc.render.resolution_y, sc.render.resolution_percentage = 320, 180, 100
sc.render.dither_intensity = 0.0
sc.view_settings.view_transform, sc.view_settings.look, sc.view_settings.exposure = "AgX", "AgX - Punchy", 0.4
bpy.data.objects["Light"].data.energy = 2500                       # highlights above 1.0
cam = bpy.data.objects["Camera"]
sc.timeline_markers.new("A", frame=1).camera = cam
sc.frame_start, sc.frame_end = 1, 12
fg = sc.view_layers.new("Foreground")                               # the cube alone, over the plate
bpy.ops.mesh.primitive_plane_add(size=20, location=(0, 0, -1))
ground = bpy.context.active_object
coll = bpy.data.collections.new("Ground")
sc.collection.children.link(coll)
for c in ground.users_collection:
    c.objects.unlink(ground)
coll.objects.link(ground)
fg.layer_collection.children["Ground"].holdout = True
g = sc.gcframer
g.width, g.height, g.backend, g.grain, g.fade_in, g.fade_out = 320, 180, "CPU", 0.0, 0.0, 0.0
for fmt in ("PNG", "EXR"):
    g.still_format, g.output_dir = fmt, os.path.join(work, fmt.lower())
    assert bpy.ops.gcframer.render_stills() == {"FINISHED"}
    assert bpy.ops.gcframer.write_timeline() == {"FINISHED"}
assert sorted(os.listdir(os.path.join(work, "exr", "stills"))) == ["A__Foreground.exr", "A__ViewLayer.exr"]
assert os.path.exists(os.path.join(work, "exr", "view_lut.npz"))
assert sc.render.image_settings.file_format == "PNG" and not sc.view_layers[0].use_pass_z     # restored
gcframer_addon.unregister()
print("EXR CHECK OK")
