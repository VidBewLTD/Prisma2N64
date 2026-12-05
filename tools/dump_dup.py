import sys

sys.path.insert(0, r"C:\Users\Bluey\Downloads\PrismaToN64\tools")
from prisma_gltf import Gltf

g = Gltf(r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf")


def walk(i, d=0):
    n = g.nodes[i]
    par = g.names[g.parent[i]] if i in g.parent else "ROOT"
    print("  " * d + f"[{i}] {g.names[i]!r} parent={par!r} t={[round(x,3) for x in n.get('translation',[0,0,0])]} "
          f"mesh={n.get('mesh')} skin={n.get('skin')} kids={n.get('children')}")
    for c in n.get("children", []):
        walk(c, d + 1)


print("--- from TopJoint (3) ---")
walk(3)
print("\n--- second '7' (24) ---")
walk(24)
print("\n--- first '7' (11) ---")
walk(11)
