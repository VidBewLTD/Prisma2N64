import glob
import os
import sys

import numpy as np

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"


def euler_deg(q):
    x, y, z, w = q
    # roll (x), pitch (y), yaw (z) Tait-Bryan XYZ
    sinr = 2 * (w * x + y * z)
    cosr = 1 - 2 * (x * x + y * y)
    roll = np.degrees(np.arctan2(sinr, cosr))
    sinp = 2 * (w * y - z * x)
    pitch = np.degrees(np.arcsin(np.clip(sinp, -1, 1)))
    siny = 2 * (w * z + x * y)
    cosy = 1 - 2 * (y * y + z * z)
    yaw = np.degrees(np.arctan2(siny, cosy))
    return np.array([roll, pitch, yaw])


for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    g = Gltf(p)
    print("=" * 64)
    print(os.path.basename(p), f"dur={g.duration():.3f}")
    for rootname in ("idp", "adorabat", "TopJoint"):
        if rootname not in g.by_name:
            continue
        i = g.by_name[rootname]
        ch = g.channels(rootname)
        if not ch:
            continue
        ts = g.accessor(ch["translation"]["input"])[:, 0] if "translation" in ch else [0]
        tr = g.accessor(ch["translation"]["output"]) if "translation" in ch else None
        ro = g.accessor(ch["rotation"]["output"]) if "rotation" in ch else None
        print(f"  {rootname} (idx {i}) keys={len(ts)}")
        if tr is not None:
            print(f"    T x[{tr[:,0].min():+.3f},{tr[:,0].max():+.3f}] "
                  f"y[{tr[:,1].min():+.3f},{tr[:,1].max():+.3f}] "
                  f"z[{tr[:,2].min():+.3f},{tr[:,2].max():+.3f}]  (units*K ~ "
                  f"{np.ptp(tr,axis=0)*257.6})")
        if ro is not None:
            eul = np.array([euler_deg(q) for q in ro])
            print(f"    R euler range x[{eul[:,0].min():+.1f},{eul[:,0].max():+.1f}] "
                  f"y[{eul[:,1].min():+.1f},{eul[:,1].max():+.1f}] "
                  f"z[{eul[:,2].min():+.1f},{eul[:,2].max():+.1f}] deg")
