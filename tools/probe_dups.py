import glob
import json
import os

import numpy as np

import sys
sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf, quat_to_mat

REST = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json", encoding="utf-8"))
K = REST["scale"]


def qang(a, b):
    d = min(1.0, abs(float(np.dot(a, b))))
    return np.degrees(2 * np.arccos(d))


for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\*.gltf")):
    g = Gltf(p)
    by = {}
    for i, n in enumerate(g.names):
        by.setdefault(n, []).append(i)
    dup = {n: v for n, v in by.items() if n and n.isdigit() and int(n) < 25 and len(v) > 1}
    if not dup:
        continue
    print("=" * 66)
    print(os.path.basename(p))
    for n, idxs in dup.items():
        pr = REST["joints"][n]
        pt = np.array(pr["t"])
        pq = np.array(pr["q"])
        print(f"  joint {n}: {len(idxs)} nodes")
        for i in idxs:
            t, q, s = g.rest_local(i)
            dt = np.linalg.norm(t - pt) * K
            dq = qang(q, pq)
            par = g.names[g.parent[i]] if i in g.parent else "ROOT"
            print(f"    idx {i:3d} parent={par:10} anim={g.is_animated(i)!s:5} "
                  f"t={np.round(t,3)} resterr={dt:7.1f}u rot={dq:7.1f}deg")
