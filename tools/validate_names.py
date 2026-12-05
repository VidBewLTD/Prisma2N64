import glob
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

FIGHT = r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf"
BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"

fg = Gltf(FIGHT)
fight_rest = {}
for i in range(25):
    nm = f"joint_{i:02d}"
    ni = fg.by_name[nm]
    fight_rest[i] = np.array(fg.nodes[ni].get("translation", [0, 0, 0]), float)

# scale from all nonzero joints, comparing against one Prisma file's canonical nodes
ref = Gltf(os.path.join(BASE, "appear1.gltf"))
rat = []
for i, t in fight_rest.items():
    cand = [j for j, n in enumerate(ref.names) if n == str(i)]
    if not cand:
        continue
    pt = np.array(ref.nodes[cand[0]].get("translation", [0, 0, 0]), float)
    if np.linalg.norm(pt) > 1e-3:
        rat.append(np.linalg.norm(t) / np.linalg.norm(pt))
K = float(np.median(rat))
print("scale K =", K, "from", len(rat), "joints\n")

for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    print("=" * 70)
    print(os.path.basename(p))
    bad = 0
    for i in range(25):
        cand = [j for j, n in enumerate(g.names) if n == str(i)]
        if not cand:
            print(f"  joint_{i:02d}: MISSING")
            bad += 1
            continue
        f = fight_rest[i] / K
        best = min(cand, key=lambda j: np.linalg.norm(
            np.array(g.nodes[j].get("translation", [0, 0, 0]), float) - f))
        pt = np.array(g.nodes[best].get("translation", [0, 0, 0]), float)
        err = np.linalg.norm(pt - f)
        err_u = err * K
        note = "" if err_u < 6 else "   <-- MISMATCH"
        if err_u >= 6:
            bad += 1
        if len(cand) > 1 or err_u >= 6:
            print(f"  joint_{i:02d}: candidates={cand} best(idx {best}) t={np.round(pt,3)} "
                  f"want={np.round(f,3)} err={err_u:.1f}u{note}")
    print(f"  -> {bad} joints missing/mismatched")
