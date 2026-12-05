import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\*.gltf")):
    g = Gltf(p)
    print("=" * 70)
    print(os.path.basename(p), "dur", round(g.duration(), 3))
    # hierarchy of roots
    def line(i, d=0):
        if d > 3:
            return
        n = g.names[i]
        ch = g.channels_for_node(i)
        extra = f" ANIM{list(ch)}" if ch else ""
        print("  " * d + f"[{i}] {n}{extra}")
        for c in g.nodes[i].get("children", [])[:3]:
            line(c, d + 1)
        if len(g.nodes[i].get("children", [])) > 3:
            print("  " * (d + 1) + f"... {len(g.nodes[i]['children'])} children")
    seen = set()
    for i, n in enumerate(g.nodes):
        if i in g.parent:
            continue
        line(i)
        seen.add(i)
    # print animated roots full samples
    for rn in ("idp", "adorabat", "TopJoint"):
        for i, n in enumerate(g.names):
            if n != rn:
                continue
            ch = g.channels_for_node(i)
            if not ch:
                continue
            print(f"  ROOT {rn} idx={i} parent={g.names[g.parent[i]] if i in g.parent else '-'}")
            for path in ("translation", "rotation"):
                if path not in ch:
                    continue
                s = ch[path]
                tin = g.accessor(s["input"])[:, 0]
                vo = g.accessor(s["output"])
                for k in range(len(tin)):
                    print(f"    {path:11} t={tin[k]:.3f} v={np.round(vo[k],4)}")
