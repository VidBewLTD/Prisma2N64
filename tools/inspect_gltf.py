import json
import os
import sys

BASE = r"C:\Users\Bluey\Downloads\adorabat_animation"


def dump(fn):
    p = os.path.join(BASE, fn)
    j = json.load(open(p, encoding="utf-8"))
    nodes = j["nodes"]
    names = [n.get("name") for n in nodes]
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    print("=" * 25, fn)
    print("nodes", len(nodes), "meshes", len(j.get("meshes", [])), "skins", len(j.get("skins", [])))

    def walk(i, d=0):
        extra = ""
        if "mesh" in nodes[i]:
            extra += "  MESH"
        if "skin" in nodes[i]:
            extra += "  SKIN"
        if "translation" in nodes[i] or "rotation" in nodes[i]:
            extra += "  restT/R"
        print("  " * d + f"[{i}] {names[i]}{extra}")
        for c in nodes[i].get("children", []):
            walk(c, d + 1)

    roots = [i for i in range(len(nodes)) if i not in parent]
    for r in roots:
        walk(r)
    print("-- animation channels --")
    for a in j.get("animations", []):
        for ch in a["channels"]:
            s = a["samplers"][ch["sampler"]]
            acc = j["accessors"][s["input"]]
            oacc = j["accessors"][s["output"]]
            t = ch["target"]
            ni = t.get("node")
            nm = names[ni] if ni is not None and ni < len(names) else ni
            dur = acc.get("max")
            print(f"  {str(nm):22} {t.get('path'):12} keys={acc.get('count')} tmax={dur} interp={s.get('interpolation')} out={oacc.get('type')}")


if __name__ == "__main__":
    for f in sys.argv[1:] or ["appear1.gltf", "css.gltf", "New Project 9.gltf"]:
        dump(f)
