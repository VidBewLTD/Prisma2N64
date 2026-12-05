"""Build the canonical Adorabat (Prisma) rest pose + the fighter<->Prisma scale.

Run once against a clean Prisma export whose node transforms ARE the bind pose
(appear1.gltf does: its base matches the fighter's rest).
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

REF = r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf"
FIGHT = r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf"
OUT = r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json"

ref = Gltf(REF)
fg = Gltf(FIGHT)


def first(name):
    for i, n in enumerate(ref.names):
        if n == name:
            return i
    return None


joints = {}
ratio = []
for n in range(25):
    i = first(str(n))
    if i is None:
        continue
    t, q, s = ref.rest_local(i)
    joints[str(n)] = {"t": [float(x) for x in t], "q": [float(x) for x in q],
                      "s": [float(x) for x in s]}
    fi = fg.by_name.get(f"joint_{n:02d}")
    if fi is not None:
        ft = np.array(fg.nodes[fi].get("translation", [0, 0, 0]), float)
        if np.linalg.norm(t) > 1e-4:
            ratio.append(np.linalg.norm(ft) / np.linalg.norm(t))
K = float(np.median(ratio))

roots = {}
for nm in ("adorabat", "idp", "TopJoint"):
    i = first(nm)
    if i is not None:
        t, q, s = ref.rest_local(i)
        roots[nm] = {"t": [float(x) for x in t], "q": [float(x) for x in q],
                     "s": [float(x) for x in s]}

fighter = {}
for n in range(25):
    fi = fg.by_name.get(f"joint_{n:02d}")
    if fi is not None:
        t, q, s = fg.rest_local(fi)
        fighter[str(n)] = {"t": [float(x) for x in t], "q": [float(x) for x in q],
                           "s": [float(x) for x in s]}

data = {"scale": K, "source": os.path.basename(REF), "joints": joints,
        "roots": roots, "fighter": fighter}
json.dump(data, open(OUT, "w", encoding="utf-8"), indent=1)
print("wrote", OUT, "scale", round(K, 4), "joints", len(joints), "roots", list(roots))
