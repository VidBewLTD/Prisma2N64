"""Compare Prisma clips against existing Adorabat .bin actions by motion signature.

For every bone: rotation path length per frame (degrees) and translation path length
per frame (game units), in the game's joint space. The signature says which bones move
and how much, independent of clip length, so an updated export can be matched back to
the action it replaces.
"""
import glob
import json
import math
import os
import sys

import bpy
from mathutils import Matrix, Quaternion

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SSB = r"C:\Users\Bluey\Videos\smashremix-redux-dev\scripts\ssb64_model"
if SSB not in sys.path:
    sys.path.insert(0, SSB)

import anim_load as AL          # noqa: E402
import blend_gamespace as BGS   # noqa: E402
import prisma_retarget as PR    # noqa: E402
from prisma_gltf import Gltf    # noqa: E402
from convert_prisma_clips import load_manifest, norm  # noqa: E402

BONES = [f"joint_{n:02d}" for n in range(25)]
CLIPS = r"C:\Users\Bluey\Downloads\adorabat_animation"
BINS = r"C:\Users\Bluey\Videos\smashremix-redux-dev\extra_characters\Adorabat\animations"


def signature(mats):
    """mats: list of {bone: 4x4}. -> (rot rate per bone, trans rate per bone, frames)."""
    n = len(mats)
    rots, trans = {}, {}
    for b in BONES:
        ang = 0.0
        dist = 0.0
        prev = None
        for m in mats:
            if b not in m:
                continue
            M = Matrix(m[b].tolist()) if not isinstance(m[b], Matrix) else m[b]
            q = M.to_quaternion()
            t = M.to_translation()
            if prev is not None:
                ang += prev[0].rotation_difference(q).angle
                dist += (prev[1] - t).length
            prev = (q, t)
        rots[b] = math.degrees(ang) / max(1, n - 1)
        trans[b] = dist / max(1, n - 1)
    return rots, trans, n


def weighted_rates(rots, trans, tscale=8.0):
    """Rotation rates plus translation rates expressed on a comparable scale."""
    return [rots[b] for b in BONES] + [trans[b] * tscale for b in BONES]


def cosine(a, b):
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    if not na or not nb:
        return 0.0
    return sum(x * y for x, y in zip(a, b)) / (na * nb)


def main():
    export_dir = r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat"
    manifest = load_manifest(export_dir)
    rt = PR.Retargeter(export_dir)
    rt.anim_flags = 0
    fps = 60

    bins = {}
    arm = rt.arm
    for path in sorted(glob.glob(os.path.join(BINS, "*.bin"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        v = manifest.get(norm(stem))
        flags = int(v["flags"], 16) if v else None
        try:
            act, gotflags, guessed = AL.load_bin(arm, path, export_dir, flags=flags, name="M_" + stem)
        except Exception as e:             # noqa: BLE001
            print("bin fail", stem, e)
            continue
        gs = BGS._GameSpace.make(export_dir)
        gs.use(act)
        n = int(round(act.frame_range[1])) + 1
        mats = []
        for fr in range(n):
            bpy.context.scene.frame_set(fr)
            mats.append(gs.sample(fr))
        rots, trans, _ = signature(mats)
        bins[stem] = (weighted_rates(rots, trans), n, rots, trans, flags)

    results = {}
    for path in sorted(glob.glob(os.path.join(CLIPS, "*.gltf"))):
        stem = os.path.splitext(os.path.basename(path))[0]
        g = Gltf(path)
        n = max(2, int(round(g.duration() * fps)) + 1)
        mats = [rt.locals_for(g, fr / fps) for fr in range(n)]
        rots, trans, _ = signature(mats)
        sig = weighted_rates(rots, trans)
        scored = []
        for name, (bsig, bn, brots, btrans, bflags) in bins.items():
            score = cosine(sig, bsig)
            # rank bones by contribution, compare which bones are the movers
            top_new = sorted(BONES, key=lambda b: -rots[b])[:4]
            top_old = sorted(BONES, key=lambda b: -brots[b])[:4]
            scored.append((score, name, abs(n - bn), top_new, top_old))
        scored.sort(key=lambda x: -x[0])
        results[stem] = dict(frames=n, matches=[
            dict(action=s[1], score=round(s[0], 3), frame_diff=s[2], clip_bones=s[3], old_bones=s[4])
            for s in scored[:5]])
        print(f"\n{stem} ({n}fr):")
        for s in scored[:5]:
            print(f"  {s[0]:.3f}  {s[1]:18} dframes={s[2]:3d}  "
                  f"{','.join(b.replace('joint_','j') for b in s[3])}")

    out = os.path.join(r"C:\Users\Bluey\Downloads\PrismaToN64\work\out", "matches.json")
    json.dump(results, open(out, "w", encoding="utf-8"), indent=1)
    print("\nwrote", out)


if __name__ == "__main__":
    main()
