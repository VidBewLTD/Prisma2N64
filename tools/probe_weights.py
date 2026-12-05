"""Which skeleton nodes the mesh is actually skinned to (weights sum per joint index)."""
import glob
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf, _NC, _CT
import struct

for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf")):
    g = Gltf(p)
    print(os.path.basename(p))
    tot = defaultdict(float)
    for si, sk in enumerate(g.j["skins"]):
        jl = sk["joints"]
        # meshes/nodes that use this skin
        users = [i for i, n in enumerate(g.nodes) if n.get("skin") == si]
        for un in users:
            mesh = g.j["meshes"][g.nodes[un]["mesh"]]
            for prim in mesh["primitives"]:
                at = prim["attributes"]
                if "JOINTS_0" not in at:
                    continue
                J = g.accessor(at["JOINTS_0"]).astype(int)
                W = g.accessor(at["WEIGHTS_0"])
                for k in range(J.shape[1]):
                    vals = J[:, k]
                    for v in np.unique(vals):
                        if v < 0 or v >= len(jl):
                            continue
                        w = float(W[vals == v, k].sum())
                        if w:
                            tot[jl[int(v)]] += w
    for node, w in sorted(tot.items(), key=lambda kv: -kv[1]):
        print(f"  node {node:3d} name={g.names[node]!r:12} weights={w:8.1f}")
