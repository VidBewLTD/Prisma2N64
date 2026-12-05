"""Compare two baked animation .fbx files: structure and the motion they carry.

The FBX exporter writes a creation timestamp and a fresh UID per object on every run, so
two exports of the same clip never match byte for byte. Compare what the file means:

  blender -b --python tools/compare_fbx.py -- old.fbx new.fbx

Reports bone/mesh counts, frame ranges, and the largest bone and vertex deviation over
sampled frames. Exits 1 when the structure differs or a deviation exceeds --tolerance,
so it can gate a conversion. --all-frames samples every frame instead of five.
"""
import argparse
import os
import sys

import bpy
import numpy as np


def open_fbx(path):
    """load a file into an empty scene; Blender objects die when the next one loads"""
    if not os.path.exists(path):
        raise SystemExit(f"[compare] no such file: {path}")
    bpy.ops.wm.read_homefile(use_empty=True)
    bpy.ops.import_scene.fbx(filepath=path, use_anim=True, anim_offset=0.0)
    arms = [o for o in bpy.data.objects if o.type == "ARMATURE"]
    if not arms:
        raise SystemExit(f"[compare] {path}: no armature")
    meshes = sorted((o for o in bpy.data.objects if o.type == "MESH"), key=lambda o: o.name)
    return arms[0], meshes


def describe(path):
    """plain data only, so nothing dangles once the other file is loaded"""
    arm, meshes = open_fbx(path)
    rng = arm.animation_data.action.frame_range if arm.animation_data else (0, 0)
    return dict(path=path, bones=[b.name for b in arm.pose.bones],
                meshes=[m.name for m in meshes],
                frames=(int(round(rng[0])), int(round(rng[1]))))


def sample(path, frames):
    """bone world matrices and mesh vertex positions on each frame"""
    arm, meshes = open_fbx(path)
    sc = bpy.context.scene
    poses, verts = {}, {}
    deps = bpy.context.evaluated_depsgraph_get()
    for fr in frames:
        sc.frame_set(fr)
        bpy.context.view_layer.update()
        poses[fr] = {b.name: np.array(arm.matrix_world @ arm.pose.bones[b.name].matrix)
                     for b in arm.pose.bones}
        for m in meshes:
            ev = m.evaluated_get(deps)
            verts[(fr, m.name)] = np.array([np.array(ev.matrix_world @ v.co)
                                            for v in ev.data.vertices])
    return poses, verts


def compare(old, new, frames=5, all_frames=False, tolerance=1e-6):
    """Print the report for two files and return 0 when they match, else 1."""
    a, b = describe(os.path.abspath(old)), describe(os.path.abspath(new))
    problems = []

    if a["bones"] != b["bones"]:
        only_a = sorted(set(a["bones"]) - set(b["bones"]))
        only_b = sorted(set(b["bones"]) - set(a["bones"]))
        problems.append(f"bones differ: {len(a['bones'])} vs {len(b['bones'])}"
                        + (f", only in old: {', '.join(only_a)}" if only_a else "")
                        + (f", only in new: {', '.join(only_b)}" if only_b else ""))
    if a["meshes"] != b["meshes"]:
        problems.append(f"meshes differ: {len(a['meshes'])} vs {len(b['meshes'])}")
    if a["frames"] != b["frames"]:
        problems.append(f"frame range differs: {a['frames']} vs {b['frames']}")

    lo = max(a["frames"][0], b["frames"][0])
    hi = min(a["frames"][1], b["frames"][1])
    if hi < lo:
        sampled = []
    elif all_frames:
        sampled = list(range(lo, hi + 1))
    elif frames <= 1:
        sampled = [lo]
    else:
        sampled = sorted({int(round(lo + (hi - lo) * i / (frames - 1)))
                          for i in range(frames)})

    pa, va = sample(os.path.abspath(old), sampled)
    pb, vb = sample(os.path.abspath(new), sampled)

    bone_dev, bone_where = 0.0, "-"
    vert_dev, vert_where = 0.0, "-"
    shape_bad = {}                  # mesh -> (why, first frame it showed up)
    for fr in sampled:
        for name, M in pa[fr].items():
            if name not in pb[fr]:
                continue
            d = float(np.abs(M - pb[fr][name]).max())
            if d > bone_dev:
                bone_dev, bone_where = d, f"{name} @ {fr}"
        for key, v in va.items():
            if key not in vb:
                shape_bad.setdefault(key[1], ("missing in new", key[0]))
                continue
            # A different vertex count is a different mesh: skipping it would let a wrong
            # costume through, since every vertex comparison on it would be meaningless.
            if v.shape != vb[key].shape:
                shape_bad.setdefault(key[1], (f"{len(v)} vs {len(vb[key])} vertices", key[0]))
                continue
            d = float(np.abs(v - vb[key]).max())
            if d > vert_dev:
                vert_dev, vert_where = d, f"{key[1]} @ {key[0]}"
    for mesh, (why, fr) in sorted(shape_bad.items()):
        problems.append(f"mesh {mesh} (frame {fr}): {why}")

    if bone_dev > tolerance:
        problems.append(f"bone deviation {bone_dev:.3g} at {bone_where}")
    if vert_dev > tolerance:
        problems.append(f"vertex deviation {vert_dev:.3g} at {vert_where}")

    print(f"old: {a['path']}")
    print(f"new: {b['path']}")
    print(f"  {'bones':>7}  {len(a['bones']):>9}  {len(b['bones']):>9}")
    print(f"  {'meshes':>7}  {len(a['meshes']):>9}  {len(b['meshes']):>9}")
    print(f"  {'frames':>7}  {'%d-%d' % a['frames']:>9}  {'%d-%d' % b['frames']:>9}")
    print(f"  {'sampled':>7}  {len(sampled):>9}")
    print(f"  max bone deviation   {bone_dev:.3e}  {bone_where}")
    print(f"  max vertex deviation {vert_dev:.3e}  {vert_where}")
    if problems:
        for p in problems:
            print(f"[compare] FAIL: {p}")
        return 1
    print(f"[compare] PASS: same structure, deviations within {tolerance:g}")
    return 0


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("old", help="reference .fbx")
    ap.add_argument("new", help=".fbx to check against it")
    ap.add_argument("--frames", type=int, default=5, help="frames to sample (default 5)")
    ap.add_argument("--all-frames", action="store_true", help="sample every frame")
    ap.add_argument("--tolerance", type=float, default=1e-6,
                    help="largest allowed deviation in scene units (default 1e-6)")
    args = ap.parse_args(argv)
    return compare(args.old, args.new, frames=args.frames, all_frames=args.all_frames,
                   tolerance=args.tolerance)


if __name__ == "__main__":
    raise SystemExit(main())
