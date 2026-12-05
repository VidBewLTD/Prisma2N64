import glob
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf, quat_to_mat

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"
ref = Gltf(os.path.join(BASE, "appear1.gltf"))


def qang(a, b):
    d = abs(float(np.dot(a, b)))
    d = min(1.0, d)
    return np.degrees(2 * np.arccos(d))


# canonical ref node per name (first occurrence)
refnode = {}
for i in range(25):
    c = [j for j, n in enumerate(ref.names) if n == str(i)]
    refnode[i] = c[0] if c else None

for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    tmax = 0.0
    rmax = 0.0
    which_r = None
    which_t = None
    for i in range(25):
        cand = [j for j, n in enumerate(g.names) if n == str(i)]
        if not cand or refnode[i] is None:
            continue
        j = cand[0]
        tr = np.array(g.nodes[j].get("translation", [0, 0, 0]), float)
        rr = np.array(g.nodes[j].get("rotation", [0, 0, 0, 1]), float)
        rt = np.array(ref.nodes[refnode[i]].get("translation", [0, 0, 0]), float)
        rq = np.array(ref.nodes[refnode[i]].get("rotation", [0, 0, 0, 1]), float)
        dt = np.linalg.norm(tr - rt) * 257.6
        dr = qang(rr, rq)
        if dt > tmax:
            tmax, which_t = dt, i
        if dr > rmax:
            rmax, which_r = dr, i
    print(f"{os.path.basename(p):22} max base T diff vs appear1 = {tmax:8.1f}u (j{which_t})   "
          f"max base R diff = {rmax:6.1f} deg (j{which_r})")
