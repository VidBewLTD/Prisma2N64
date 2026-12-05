import json
import numpy as np


def world_positions(path, keep):
    j = json.load(open(path, encoding="utf-8"))
    nodes = j["nodes"]
    names = [n.get("name") for n in nodes]
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    cache = {}

    def local(i):
        n = nodes[i]
        t = np.array(n.get("translation", [0, 0, 0]), float)
        q = n.get("rotation", [0, 0, 0, 1])
        x, y, z, w = q
        R = np.array([
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ])
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = t
        return M

    def world(i):
        if i not in cache:
            M = local(i)
            if i in parent:
                M = world(parent[i]) @ M
            cache[i] = M
        return cache[i]

    out = {}
    for i, n in enumerate(names):
        if n in keep:
            out.setdefault(n, []).append(world(i)[:3, 3])
    return out, names


keeper = {f"joint_{i:02d}" for i in range(25)} | {"TransN", "XRotN", "YRotN"}
fight, fnames = world_positions(r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf", keeper)

pk = {str(i) for i in range(25)} | {"TopJoint"}
pris, pnames = world_positions(r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf", pk)

print(f"{'fighter':12} {'position':28} -> nearest prisma node")
for i in range(25):
    fn = f"joint_{i:02d}"
    fp = fight[fn][0]
    best = None
    for pn, ps in pris.items():
        for p in ps:
            d = np.linalg.norm(fp - p)
            if best is None or d < best[0]:
                best = (d, pn, p)
    extra = ""
    if best[1] != str(i):
        extra = f"   <-- MISMATCH (nearest {best[1]})"
    print(f"{fn:12} {np.round(fp,2)} -> {best[1]:>10} d={best[0]:.3f}{extra}")
