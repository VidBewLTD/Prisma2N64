import glob
import os
import sys

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"

for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    a = g.anim
    tgt = {}
    for ch in a["channels"]:
        ni = ch["target"]["node"]
        tgt.setdefault(ni, set()).add(ch["target"]["path"])
    print("=" * 60)
    print(os.path.basename(p), f"dur={g.duration():.3f}s", "animated nodes:", len(tgt))
    for ni in sorted(tgt):
        par = g.names[g.parent[ni]] if ni in g.parent else "ROOT"
        print(f"  idx={ni:3d} name={g.names[ni]!r:14} parent={par!r:14} paths={sorted(tgt[ni])}")
