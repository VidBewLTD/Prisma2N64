import json
import re

p = r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf"
j = json.load(open(p, encoding="utf-8"))
nodes = j["nodes"]
names = [n.get("name") for n in nodes]
parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
joint_names = [n for n in names if re.match(r"joint_\d+$|TransN$|XRotN$|YRotN$", n or "")]
print("total nodes", len(nodes), "joints", len(joint_names))
print("joint nodes:", joint_names)
print("armatures?", [n for n in names if n and ("arm" in n.lower() or "fighter" in n.lower())])
print("\n-- hierarchy (only joint-ish) --")
parentname = {names[i]: (names[parent[i]] if i in parent else None) for i in range(len(nodes))}
for i, n in enumerate(names):
    if n in joint_names:
        t = nodes[i].get("translation", [0, 0, 0])
        print(f"  {n:12} parent={str(parentname[n]):12} t={[round(x, 4) for x in t]}")
print("\n-- animations --")
for a in j.get("animations", []):
    ch = a["channels"]
    tg = []
    for c in ch:
        ni = c["target"].get("node")
        tg.append(names[ni] if ni is not None else None)
    print(f"  {a.get('name')!r}: {len(ch)} channels; targets {sorted(set(x for x in tg if x))[:10]}")
