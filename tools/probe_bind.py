import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

REST = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json", encoding="utf-8"))
K = REST["scale"]


def qang_m(M):
    # angle of a 4x4's rotation part
    R = M[:3, :3]
    t = np.trace(R)
    return np.degrees(np.arccos(np.clip((t - 1) / 2, -1, 1)))


for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\*.gltf")):
    g = Gltf(p)
    world = g.skin_bind_world(0)
    print("=" * 68)
    print(os.path.basename(p), "skin joints:", len(world))
    worst_t = (0, None)
    worst_r = (0, None)
    for n in range(25):
        # find node index for this numeric name (canonical = min rest err; but here first)
        cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
        if not cands:
            continue
        i = cands[0]
        if i not in world:
            print(f"  j{n:<2d}: not skinned")
            continue
        pnode = g.parent.get(i)
        L = (np.linalg.inv(world[pnode]) @ world[i]) if pnode in world else world[i]
        t = L[:3, 3]
        dt = np.linalg.norm(t - np.array(REST["joints"][str(n)]["t"])) * K
        dr = qang_m(L)
        # rest rotation angle is 0? compare quats instead
        if dt > worst_t[0]:
            worst_t = (dt, n)
        if dr > worst_r[0]:
            worst_r = (dr, n)
    print(f"  bind-vs-canonical: worst T {worst_t[0]:8.1f}u (j{worst_t[1]}), "
          f"worst |rot| {worst_r[0]:6.1f} deg (j{worst_r[1]})")
    for n in (0, 3, 4, 7, 13, 15, 24):
        cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
        if not cands:
            continue
        i = cands[0]
        if i not in world:
            continue
        pnode = g.parent.get(i)
        L = (np.linalg.inv(world[pnode]) @ world[i]) if pnode in world else world[i]
        print(f"    j{n:<2d} bind T={np.round(L[:3,3],3)}  canonical={np.round(REST['joints'][str(n)]['t'],3)}")
