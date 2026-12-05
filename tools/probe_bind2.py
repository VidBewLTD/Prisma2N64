"""Check the true bind pose from inverseBindMatrices, accounting for the mesh node transform.

glTF skinning: jointMatrix = inv(global(meshNode)) @ global(joint) @ invBind(joint).
At bind time global(joint) @ invBind = global(meshNode), so the bind world
of a joint is global(meshNode) @ inv(invBind).
"""
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf, quat_to_mat

REST = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json", encoding="utf-8"))
K = REST["scale"]


def node_matrix(n):
    t = np.array(n.get("translation", [0, 0, 0]), float)
    q = np.array(n.get("rotation", [0, 0, 0, 1]), float)
    s = np.array(n.get("scale", [1, 1, 1]), float)
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q) @ np.diag(s)
    M[:3, 3] = t
    return M


def world(g, i):
    M = node_matrix(g.nodes[i])
    if i in g.parent:
        return world(g, g.parent[i]) @ M
    return M


def qang_m(M):
    R = M[:3, :3]
    # orthonormalize-ish
    t = np.trace(R)
    return np.degrees(np.arccos(np.clip((t - 1) / 2, -1, 1)))


for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\*.gltf")):
    g = Gltf(p)
    # mesh node that uses skin 0
    meshnode = next(i for i, n in enumerate(g.nodes) if n.get("skin") == 0)
    MW = world(g, meshnode)
    sk = g.j["skins"][0]
    ibm = g.accessor(sk["inverseBindMatrices"])
    bindw = {}
    for k, node in enumerate(sk["joints"]):
        IB = ibm[k].reshape(4, 4).T
        bindw[node] = MW @ np.linalg.inv(IB)

    print("=" * 70)
    print(os.path.basename(p), "mesh", g.names[meshnode], "t=", np.round(MW[:3, 3], 3))
    worst = []
    for n in range(25):
        cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
        if not cands:
            continue
        i = min(cands)
        if i not in bindw:
            continue
        pn = g.parent.get(i)
        L = np.linalg.inv(bindw[pn]) @ bindw[i] if pn in bindw else bindw[i]
        t = L[:3, 3]
        dt = np.linalg.norm(t - np.array(REST["joints"][str(n)]["t"])) * K
        worst.append((dt, n, t, L))
    worst.sort(reverse=True)
    for dt, n, t, L in worst[:4]:
        print(f"  j{n:<2d} t={np.round(t,3)} canonical={np.round(REST['joints'][str(n)]['t'],3)} "
              f"err={dt:7.1f}u rot={qang_m(L):6.1f}")
    print(f"  worst T err {worst[0][0]:.3f} units (j{worst[0][1]})")
