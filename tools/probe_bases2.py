import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"
REST = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\tools\adorabat_rest.json", encoding="utf-8"))
K = REST["scale"]


def qang(a, b):
    return np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(a, b))))))


for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    dur = g.duration()
    print("=" * 70)
    print(os.path.basename(p), f"dur={dur:.2f}")
    for n in range(25):
        cands = [i for i, nm in enumerate(g.names) if nm == str(n)]
        if not cands:
            continue
        i = cands[0]
        ch = g.channels_for_node(i)
        t0, qb, _ = g.rest_local(i)
        _, qr, _ = (np.array(REST["joints"][str(n)]["t"]),
                    np.array(REST["joints"][str(n)]["q"]), None)
        trest = np.array(REST["joints"][str(n)]["t"])
        dbase_rest = qang(qb, qr)
        dtbase_rest = np.linalg.norm(t0 - trest) * K
        if not ch:
            if dbase_rest > 5 or dtbase_rest > 5:
                print(f"  UNANIM j{n:<2d} base-vs-rest: {dbase_rest:6.1f} deg, {dtbase_rest:6.1f}u "
                      f"t={np.round(t0,3)} q={np.round(qb,3)}")
            continue
        # min distance from base to any sampled animation frame
        best = min(((qang(qb, g.local_at(i, dur * k / 24)[1]), dur * k / 24) for k in range(25)))
        print(f"  anim   j{n:<2d} base-vs-rest: {dbase_rest:6.1f} deg, {dtbase_rest:6.1f}u  "
              f"closest anim frame {best[0]:5.1f} deg @ {best[1]:.2f}s")
