import json
import os

p = r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf"
j = json.load(open(p, encoding="utf-8"))
nodes = j["nodes"]
names = [n.get("name") for n in nodes]
print("index -> name / translation")
for i, n in enumerate(names):
    if n and (n.isdigit() or n in ("idp", "adorabat", "TopJoint")):
        print(f"  {i:3d} {n:12} t={nodes[i].get('translation')} children={nodes[i].get('children')}")

print("\nchannels:")
for a in j.get("animations", []):
    for ch in a["channels"]:
        s = a["samplers"][ch["sampler"]]
        ni = ch["target"]["node"]
        print(f"  target node {ni:3d} name={names[ni]!r:12} path={ch['target']['path']}")
