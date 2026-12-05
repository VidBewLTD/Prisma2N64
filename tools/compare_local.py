import json

import numpy as np

mp = r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf"
pp = r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf"


def load(path):
    j = json.load(open(path, encoding="utf-8"))
    nodes = j["nodes"]
    names = [n.get("name") for n in nodes]
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    return nodes, names, parent


fn, fnames, fpar = load(mp)
pn, pnames, ppar = load(pp)

print("== fighter local translations ==")
fmap = {}
for i, n in enumerate(fnames):
    if n and n.startswith("joint_"):
        fmap[int(n.split("_")[1])] = tuple(round(x, 3) for x in fn[i].get("translation", [0, 0, 0]))
for k in sorted(fmap):
    print(f"  joint_{k:02d} {fmap[k]}")

print("== prisma local translations ==")
pmap = {}
for i, n in enumerate(pnames):
    if n and n.isdigit():
        pmap.setdefault(int(n), []).append((i, tuple(round(x, 3) for x in pn[i].get("translation", [0, 0, 0]))))
for k in sorted(pmap):
    print(f"  {k:2d} {pmap[k]}")
