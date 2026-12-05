import json

j = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf", encoding="utf-8"))
ns = j["nodes"]
par = {c: i for i, n in enumerate(ns) for c in n.get("children", [])}
for i in range(len(ns)):
    nm = ns[i].get("name") or ""
    if nm.startswith(("joint", "Trans", "XRot", "YRot", "Top", "TransN")):
        p = ns[par[i]].get("name") if i in par else None
        print(f"{i:3d} {nm:12} parent={str(p):10} t={ns[i].get('translation')} "
              f"children={ns[i].get('children')}")
