"""Round-trip: Prisma clip -> retargeted action -> .bin -> load_bin action, compare."""
import os
import sys

import bpy

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SSB = r"C:\Users\Bluey\Videos\smashremix-redux-dev\scripts\ssb64_model"
if SSB not in sys.path:
    sys.path.insert(0, SSB)

import prisma_retarget as PR   # noqa: E402
import anim_load as AL         # noqa: E402
import figatree as FT          # noqa: E402
import blend_gamespace as BGS  # noqa: E402
from prisma_gltf import Gltf   # noqa: E402


def max_angle(m):
    from mathutils import Matrix
    q = m.to_quaternion()
    import math
    return math.degrees(2 * math.acos(min(1.0, abs(q.w))))


def run(clip, binpath, export_dir, flags):
    g = Gltf(clip)
    rt = PR.Retargeter(export_dir)
    rt.anim_flags = flags
    nf = max(2, int(round(g.duration() * rt.fps)) + 1)
    intended = [rt.locals_for(g, fr / rt.fps) for fr in range(nf)]

    act, f2, guessed = AL.load_bin(rt.arm, binpath, export_dir, flags=flags, name="ROUNDTRIP")
    gs = rt.gs
    gs.use(act)
    worst_r, worst_t, wrb = 0.0, 0.0, None
    for fr in range(nf):
        bpy.context.scene.frame_set(fr)
        got = gs.sample(fr)
        from mathutils import Matrix
        for b, want in intended[fr].items():
            if b not in got:
                continue
            gmat = Matrix(got[b].tolist())
            diff = gmat @ want.inverted()
            a = max_angle(diff.to_quaternion().to_matrix().to_4x4())
            # translation of local: got vs want
            t = (gmat.to_translation() - want.to_translation()).length
            if a > worst_r:
                worst_r, wrb = a, b
            worst_t = max(worst_t, t)
    print(f"[roundtrip] {os.path.basename(clip)}: frames {nf}, flags 0x{flags:08X}, "
          f"worst rot {worst_r:.3f} deg ({wrb}), worst trans {worst_t:.4f} units")
    return worst_r, worst_t


if __name__ == "__main__":
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    clip, binpath, export_dir, flags = argv[0], argv[1], argv[2], int(argv[3], 16)
    run(clip, binpath, export_dir, flags)
