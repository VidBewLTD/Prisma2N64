"""Describe each Prisma clip: which joints move, how far, on what axis (no Blender)."""
import glob
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from prisma_gltf import Gltf  # noqa: E402

CLIPS = r"C:\Users\Bluey\Downloads\adorabat_animation"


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
            qs, ts = [], []
            for fr in range(n):
                t, q, s = g.local_at(idx, fr / 60.0)
                qs.append(np.array(q, dtype=float))
                ts.append(np.array(t, dtype=float))
            q0 = qs[0]
            axis = None
            best = 0.0
            for q in qs:
                qq = q if np.dot(q0, q) >= 0 else -q
                dot = min(1.0, abs(float(np.dot(q0, q))))
                ang = 2 * math.degrees(math.acos(dot))
                if ang > best:
                    best = ang
                    axis = qq
            jt = 0.0
            for a, b in zip(qs, qs[1:]):
                d = min(1.0, abs(float(np.dot(a, b))))
                jt += 2 * math.degrees(math.acos(d))
            tt = float(max(np.linalg.norm(t - ts[0]) for t in ts))
            ax = ""
            if axis is not None and np.linalg.norm(axis) > 1e-6:
                axis = axis / np.linalg.norm(axis)
                ax = "axis=(%5.2f,%5.2f,%5.2f)" % (axis[0], axis[1], axis[2])
            print(f"  {name:10} rotpath={jt:7.1f} max={best:6.1f} {ax} tmax={tt:.3f}")


if __name__ == "__main__":
    main()
