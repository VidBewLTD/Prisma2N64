"""Are a Prisma clip's animated locals absolute poses, or deltas from the node base?

For each animated joint, compare the value at t=0 to (a) the node's own base and
(b) the canonical rest (appear1), in the joint's parent frame.
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf, quat_to_mat

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"
REST = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json",
                      encoding="utf-8"))


def qmul(a, b):
    x1, y1, z1, w1 = a
    x2, y2, z2, w2 = b
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ])


def qinv(q):
    return np.array([-q[0], -q[1], -q[2], q[3]])


def qang(a, b):
    d = min(1.0, abs(float(np.dot(a, b))))
    return np.degrees(2 * np.arccos(d))


def local_m(t, q, s):
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q) @ np.diag(s)
    M[:3, 3] = t
    return M


def world(g, i, t):
    L = g.local_at(i, t)
    M = local_m(*L)
    p = g.parent.get(i)
    return world(g, p, t) @ M if p is not None else M


# canonical rest: node index by first occurrence of each numeric name
ref = Gltf(os.path.join(BASE, "appear1.gltf"))
refidx = {}
for i, n in enumerate(ref.names):
    if n and n.isdigit():
        refidx.setdefault(int(n), i)

print("file                    joint   q0-vs-base  q0-vs-rest   T0-vs-rest(u)  verdict")
for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    rows = []
    for i in range(25):
        cand = [j for j, n in enumerate(g.names) if n == str(i)]
        if not cand:
            continue
        j = cand[0]
        ch = g.channels_for_node(j)
        if "rotation" not in ch:
            continue
        t0, q0, s0 = g.local_at(j, 0.0)
        _, qbase, _ = g.rest_local(j)
        n = int(g.names[j])
        qrest = np.array(REST["joints"][str(n)]["q"], float)
        trest = np.array(REST["joints"][str(n)]["t"], float)
        # compare in world (parent frame differences cancel only if parent rest equal, it is)
        abase = qang(q0, qbase)
        arest = qang(q0, qrest)
        dt = np.linalg.norm(t0 - trest) * REST["scale"]
        rows.append((i, abase, arest, dt))
    if not rows:
        continue
    n_base = sum(1 for r in rows if r[1] < r[2])
    n_rest = len(rows) - n_base
    print(f"{os.path.basename(p):22} {len(rows):3d} animated rot joints: closer to base={n_base:3d} rest={n_rest:3d}")
    # show worst 3
    for i, ab, ar, dt in sorted(rows, key=lambda r: -r[3])[:4]:
        verdict = "base" if ab < ar else "rest"
        print(f"    j{i:<2d}  {ab:8.2f}    {ar:8.2f}    {dt:9.1f}      {verdict}")
