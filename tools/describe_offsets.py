"""Max pose offset of each animated joint vs the canonical Prisma rest (no Blender)."""
import glob
import json
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prisma_gltf import Gltf  # noqa: E402

CLIPS = r"C:\Users\Bluey\Downloads\adorabat_animation"
REST = json.load(open(os.path.join(os.path.dirname(__file__), "adorabat_rest.json"),
                     encoding="utf-8"))
K = REST["scale"]


def main():
    for path in sorted(glob.glob(os.path.join(CLIPS, "*.gltf"))):
        g = Gltf(path)
        dur = g.duration()
        n = max(2, int(round(dur * 60)) + 1)
        print("=" * 64)
        print(os.path.basename(path), f"dur={dur:.2f}s frames={n}")
        names = ["adorabat", "TopJoint"] + [str(i) for i in range(25)]
        for name in names:
            idx = next((i for i, x in enumerate(g.names) if x == name), None)
            if idx is None or not g.is_animated(idx):
                continue
            r = REST["roots"].get(name) or REST["joints"].get(name)
            if r is None:
                continue
            qr = np.array(r["q"], dtype=float)
            tr = np.array(r["t"], dtype=float)
            worst_q, worst_t = 0.0, 0.0
            first_q = first_t = 0.0
            for fr in range(n):
                t, q, s = g.local_at(idx, fr / 60.0)
                q = np.array(q, dtype=float)
                dot = min(1.0, abs(float(np.dot(q, qr))))
                ang = 2 * math.degrees(math.acos(dot))
                worst_q = max(worst_q, ang)
                worst_t = max(worst_t, float(np.linalg.norm(np.array(t) - tr)) * K)
                if fr == 0:
                    first_q, first_t = ang, float(np.linalg.norm(np.array(t) - tr)) * K
            print(f"  {name:10} off-rest: first={first_q:6.1f}deg/{first_t:6.2f}u "
                  f"max={worst_q:6.1f}deg/{worst_t:6.2f}u")


if __name__ == "__main__":
    main()
