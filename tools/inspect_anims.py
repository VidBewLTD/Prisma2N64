import glob
import json
import os

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"


def inspect(path):
    j = json.load(open(path, encoding="utf-8"))
    nodes = j["nodes"]
    names = [n.get("name") for n in nodes]
    print("=" * 70)
    print(os.path.basename(path), "| nodes", len(nodes), "| anims", len(j.get("animations", [])))
    for a in j.get("animations", []):
        paths = {}
        per_node = {}
        duration = 0.0
        for ch in a["channels"]:
            s = a["samplers"][ch["sampler"]]
            acc = j["accessors"][s["input"]]
            duration = max(duration, (acc.get("max") or [0])[0])
            p = ch["target"]["path"]
            ni = ch["target"].get("node")
            nm = names[ni] if ni is not None else None
            paths[p] = paths.get(p, 0) + 1
            per_node.setdefault(nm, set()).add(p)
        fps = 60.0
        print(f"  anim {a.get('name')!r}: dur={duration:.3f}s (~{round(duration*60)+1} f@60), paths={paths}")
        # which of the joint nodes are animated
        joint_nodes = [nm for nm in per_node if nm is not None and (nm.isdigit() or nm in ("TopJoint", "idp", "adorabat"))]
        joint_nodes.sort(key=lambda x: (0, int(x)) if x.isdigit() else (1, x))
        for nm in joint_nodes:
            print(f"      {nm:>10}: {sorted(per_node[nm])}")
    print("  node names (joints):", [n for n in names if n and n.isdigit()][:30])


for p in sorted(glob.glob(os.path.join(BASE, "*.gltf"))):
    try:
        inspect(p)
    except Exception as e:
        print("FAILED", p, e)
