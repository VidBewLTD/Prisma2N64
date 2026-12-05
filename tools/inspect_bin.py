"""Inspect a fighter .bin: per-frame joint_00 local translation/rotation ranges."""
import os
import sys

import bpy
from mathutils import Matrix

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SSB = r"C:\Users\Bluey\Videos\smashremix-redux-dev\scripts\ssb64_model"
if SSB not in sys.path:
    sys.path.insert(0, SSB)

import anim_load as AL          # noqa: E402
import blend_gamespace as BGS   # noqa: E402


def run(path, export_dir, flags, bone="joint_00"):
    arm = BGS.fighter_armature()
    act, flags, guessed = AL.load_bin(arm, path, export_dir, flags=flags, name="INSPECT")
    frames = int(round(act.frame_range[1])) + 1
    gs = BGS._GameSpace.make(export_dir)
    gs.use(act)
    ts, angs = [], []
    prev = None
    total = 0.0
    for fr in range(frames):
        bpy.context.scene.frame_set(fr)
        got = gs.sample(fr)
        M = Matrix(got[bone].tolist())
        t = M.to_translation()
        ts.append(t)
        q = M.to_quaternion()
        if prev is not None:
            d = prev.rotation_difference(q)
            total += d.angle
        prev = q
    import math
    xs = [t.x for t in ts]
    ys = [t.y for t in ts]
    zs = [t.z for t in ts]
    print(f"[{os.path.basename(path)}] flags=0x{flags:08X} frames={frames} {bone}: "
          f"T x[{min(xs):.1f},{max(xs):.1f}] y[{min(ys):.1f},{max(ys):.1f}] "
          f"z[{min(zs):.1f},{max(zs):.1f}] path rot {math.degrees(total):.1f} deg")
    return ts


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    export_dir = argv[0]
    for spec in argv[1:]:
        path, flags = spec.split("=")
        run(path, export_dir, int(flags, 16))
