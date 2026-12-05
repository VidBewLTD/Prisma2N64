import glob
import json
import os

for p in sorted(glob.glob(r"C:\Users\Bluey\Downloads\adorabat_animation\*.gltf")):
    j = json.load(open(p, encoding="utf-8"))
    print("=" * 60)
    print(os.path.basename(p))
    print("  skins:", len(j.get("skins", [])), " meshes:", len(j.get("meshes", [])),
          " nodes:", len(j.get("nodes", [])))
    for si, sk in enumerate(j.get("skins", [])):
        print(f"  skin {si}: joints={len(sk.get('joints', []))} "
              f"ibm={sk.get('inverseBindMatrices')} skeleton={sk.get('skeleton')}")
        if si == 0:
            print("    joint indices:", sk.get("joints"))
    # any nodes with skin
    print("  nodes with skin:", [(i, n.get("name"), n.get("skin")) for i, n in enumerate(j.get("nodes", []))
                                if "skin" in n][:5])
