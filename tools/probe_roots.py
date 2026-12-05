import glob
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf


def euler(q):
    x, y, z, w = q
    r = np.degrees(np.arctan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y)))
    p = np.degrees(np.arcsin(np.clip(2 * (w * y - z * x), -1, 1)))
    yw = np.degrees(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
    return np.array([r, p, yw])


for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\*.gltf")):
    g = Gltf(p)
    print("=" * 70)
    print(os.path.basename(p), f"dur={g.duration():.3f}")
    for nm in ("adorabat", "TopJoint", "idp", "0"):
        i = g.by_name.get(nm)
        if i is None:
            continue
        ch = g.channels_for_node(i)
        if not ch:
            continue
        print(f"  {nm} (idx {i}) channels={sorted(ch)}")
        for t in (0, g.duration() / 2, g.duration()):
            tt, q, ss = g.local_at(i, t)
            print(f"    t={t:5.2f} T={np.round(tt,3)} euler={np.round(euler(q),1)}")
