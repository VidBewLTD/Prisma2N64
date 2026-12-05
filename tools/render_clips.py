"""Render contact-sheet frames of Prisma clips on the exported fighter (for previewing).

  blender -b work/Adorabat/model.blend --python tools/render_clips.py -- \
      --clips "C:/Users/Bluey/Downloads/adorabat_animation" \
      --out "C:/Users/Bluey/Downloads/PrismaToN64/work/renders" \
      --export-dir "C:/Users/Bluey/Downloads/PrismaToN64/work/Adorabat" --frames 6

Writes <clip>_<n>.png (one per sample) plus a <clip>.png strip.
"""
import argparse
import glob
import math
import os
import sys

import bpy
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prisma_retarget as PR          # noqa: E402
from prisma_gltf import Gltf          # noqa: E402

# ---------------------------------------------------------------- scene setup
def setup_scene(size=320):
    sc = bpy.context.scene
    sc.render.engine = 'BLENDER_WORKBENCH'
    try:
        sc.display.shading.light = 'STUDIO'
        sc.display.shading.color_type = 'MATERIAL'
        sc.display.shading.show_shadows = True
        sc.display.shading.show_cavity = True
    except Exception:                       # noqa: BLE001
        pass
    sc.render.resolution_x = size
    sc.render.resolution_y = size
    sc.render.resolution_percentage = 100
    sc.render.film_transparent = False
    sc.world = sc.world or bpy.data.worlds.new('W')
    sc.world.use_nodes = False
    sc.world.color = (0.08, 0.09, 0.12)

    # drop every other object from the exporter scene (ground, helpers, second fighter...)
    keep_arm = None
    for o in list(bpy.data.objects):
        if o.type == 'ARMATURE':
            keep_arm = o
            break
    # camera
    cam = bpy.data.cameras.new('PreviewCam')
    co = bpy.data.objects.new('PreviewCam', cam)
    bpy.context.collection.objects.link(co)
    cam.lens = 50
    cam.clip_end = 10000
    sc.camera = co
    target = Vector((0, 0, 130))
    co.location = target + Vector((0, -950, 40))
    co.rotation_euler = (target - co.location).to_track_quat('-Z', 'Y').to_euler()
    return co


def frame_bounds(arm):
    """Aim/zoom the camera at the posed character's bounding box."""
    deps = bpy.context.evaluated_depsgraph_get()
    pts = []
    for o in bpy.data.objects:
        if o.type != 'MESH':
            continue
        ev = o.evaluated_get(deps)
        try:
            me = ev.to_mesh()
        except Exception:                   # noqa: BLE001
            continue
        for v in me.vertices:
            pts.append(ev.matrix_world @ v.co)
        ev.to_mesh_clear()
    if not pts:
        return
    mn = Vector((min(p.x for p in pts), min(p.y for p in pts), min(p.z for p in pts)))
    mx = Vector((max(p.x for p in pts), max(p.y for p in pts), max(p.z for p in pts)))
    ctr = (mn + mx) * 0.5
    span = max((mx - mn).x, (mx - mn).y, (mx - mn).z, 20.0)
    cam = bpy.context.scene.camera
    cam.data.lens = 50
    cam.location = ctr + Vector((0, -span * 2.4, span * 0.10))
    cam.rotation_euler = (ctr - cam.location).to_track_quat('-Z', 'Y').to_euler()
    cam.data.clip_start = max(0.1, span * 0.01)


# ---------------------------------------------------------------- per clip
def render_clip(rt, g, stem, out_dir, nframes):
    act, frames, _ = rt.build(g, "R_" + stem, loop=False, flags=0)
    rt.gs.use(act)
    bpy.context.scene.frame_set(0)
    frame_bounds(rt.arm)
    files = []
    for k in range(nframes):
        fr = round((frames - 1) * k / max(1, nframes - 1))
        bpy.context.scene.frame_set(fr)
        bpy.context.view_layer.update()
        frame_bounds(rt.arm)
        path = os.path.join(out_dir, f"{stem}_{k}.png")
        bpy.context.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        files.append(path)
        print(f"[render] {stem} frame {fr}/{frames - 1} -> {path}")
    return files


def strip(files, out):
    try:
        from PIL import Image
    except ImportError:
        print("[render] Pillow not available; leaving individual frames")
        return
    ims = [Image.open(f).convert("RGB") for f in files]
    w, h = ims[0].size
    canvas = Image.new("RGB", (w * len(ims), h))
    for i, im in enumerate(ims):
        canvas.paste(im, (i * w, 0))
    canvas.save(out)
    print("[render] strip", out)


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--frames", type=int, default=6)
    ap.add_argument("--size", type=int, default=320)
    args = ap.parse_args(argv)

    out_dir = os.path.normpath(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    setup_scene(args.size)
    rt = PR.Retargeter(os.path.normpath(os.path.abspath(args.export_dir)))

    for path in sorted(glob.glob(os.path.join(args.clips, "*.gltf"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            files = render_clip(rt, Gltf(path), stem, out_dir, args.frames)
            strip(files, os.path.join(out_dir, stem + ".png"))
        except Exception as e:              # noqa: BLE001
            import traceback
            traceback.print_exc()
            print(f"[render] {stem}: FAILED {e}")


if __name__ == "__main__":
    main()
