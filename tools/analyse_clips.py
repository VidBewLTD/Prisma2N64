import glob
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf, quat_to_mat

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"
REST = __import__("json").load(open(
    r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json", encoding="utf-8"))
K = REST["scale"]

NAMES = {0: "root0", 1: "spine/hips", 2: "chest", 3: "rArm", 4: "rForearm", 5: "rHand",
         6: "rHandEnd", 7: "tailA", 8: "tailB", 9: "lArm", 10: "lForearm", 11: "lHand",
         12: "lHandEnd", 13: "lHandTip", 14: "neck", 15: "head", 16: "headEnd",
         17: "rEar", 18: "rEarEnd", 19: "neckL", 20: "headL", 21: "headLEnd",
         22: "lEar", 23: "lEarEnd", 24: "weapon"}


def qang(a, b):
    return np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(a, b))))))


for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    dur = g.duration()
    anim = set()
    for ch in g.anim["channels"]:
        anim.add(ch["target"]["node"])
    # semantic joint -> canonical index
    joints = []
    for n in range(25):
        cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
        if not cands:
            continue
        an = [i for i in cands if g.is_animated(i)]
        if an:
            joints.append(n)
    # motion range per animated joint (rotation angle between all samples)
    tmax = 0.0
    for n in range(25):
        cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
        an = [i for i in cands if g.is_animated(i)] or cands
        if not an:
            continue
        i = an[0]
        qs = []
        for k in range(13):
            _, q, _ = g.local_at(i, dur * k / 12)
            qs.append(q)
        m = max(qang(qs[0], q) for q in qs)
        tmax = max(tmax, m)
    # loop: first vs last frame
    def pose(t):
        out = {}
        for n in range(25):
            cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
            if not cands:
                continue
            out[n] = g.local_at(cands[0], t)
        return out
    p0, p1 = pose(0), pose(dur)
    dq = max(qang(p0[n][1], p1[n][1]) for n in p0)
    dt = max(np.linalg.norm(p0[n][0] - p1[n][0]) * K for n in p0)
    rootmoves = []
    for rn in ("adorabat", "TopJoint", "idp"):
        i = g.by_name.get(rn)
        if i is not None and g.is_animated(i):
            rootmoves.append(rn)
    js = ", ".join(NAMES.get(n, str(n)) for n in joints)
    print(f"{os.path.basename(p):22} {dur:5.2f}s  joints={len(joints):2d}  roots={rootmoves}")
    print(f"    moved: {js}")
    print(f"    max joint rotation {tmax:6.1f} deg   first-vs-last: {dq:5.2f} deg, "
          f"{dt:6.2f} units  -> {'LOOP' if dq < 2 and dt < 2 else 'one-shot'}")
