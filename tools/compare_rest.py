import json

FIGHT = r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\model.gltf"
PRISMA = r"C:\Users\Bluey\Downloads\adorabat_animation\appear1.gltf"


def load(path):
    j = json.load(open(path, encoding="utf-8"))
    nodes = j["nodes"]
    names = [n.get("name") for n in nodes]
    parent = {c: i for i, nd in enumerate(nodes) for c in nd.get("children", [])}
    return nodes, names, parent


def local(n):
    t = n.get("translation", [0, 0, 0])
    q = n.get("rotation", [0, 0, 0, 1])
    s = n.get("scale", [1, 1, 1])
    return t, q, s


fn, fnames, fpar = load(FIGHT)
pn, pnames, ppar = load(PRISMA)

# fighter joint name -> index, and parent joint name
fidx = {n: i for i, n in enumerate(fnames)}
pidx = {n: i for i, n in enumerate(pnames)}

print("== hierarchy parent names ==")
print(f"{'joint':10} {'fighter parent':>16}   {'prisma node':>12} {'prisma parent':>16}")
for i in range(25):
    fnm = f"joint_{i:02d}"
    fi = fidx.get(fnm)
    fp = fnames[fpar[fi]] if fi is not None and fi in fpar else None
    pi = pidx.get(str(i))
    pp = pnames[ppar[pi]] if pi is not None and pi in ppar else None
    flag = "" if (fp or "").replace("joint_0", "j") == (pp or "").replace("joint_0", "j") else "  <-- parent diff"
    # normalize comparison: fighter joint_NN parent vs prisma numeric parent
    print(f"{fnm:10} {str(fp):>16}   {str(i):>12} {str(pp):>16}{flag}")

print("\n== rest local translation: fighter vs prisma*257 ==")
# estimate scale from joint_03
print(f"{'joint':10} {'fighter t':>28} {'prisma t':>28} {'ratio':>10}")
ratios = []
for i in range(25):
    fnm = f"joint_{i:02d}"
    fi = fidx.get(fnm)
    pi = pidx.get(str(i))
    if fi is None or pi is None:
        print(f"{fnm:10} MISSING (fighter {fi}, prisma {pi})")
        continue
    ft = local(fn[fi])[0]
    pt = local(pn[pi])[0]
    rs = []
    for a, b in zip(ft, pt):
        if abs(b) > 1e-4:
            rs.append(a / b)
    ratio = sum(rs) / len(rs) if rs else None
    if ratio:
        ratios.append(ratio)
    fmt = lambda v: "[" + ",".join(f"{x:8.3f}" for x in v) + "]"
    print(f"{fnm:10} {fmt(ft):>28} {fmt(pt):>28} {('%.2f' % ratio) if ratio else '     -':>10}")
print("mean scale ratio:", sum(ratios) / len(ratios), "n=", len(ratios))

print("\n== rest local rotation (quat xyzw): fighter vs prisma ==")
print(f"{'joint':10} {'fighter q':>34} {'prisma q':>34} {'maxdiff':>8}")
for i in range(25):
    fnm = f"joint_{i:02d}"
    fi = fidx.get(fnm)
    pi = pidx.get(str(i))
    if fi is None or pi is None:
        continue
    fq = local(fn[fi])[1]
    pq = local(pn[pi])[1]
    # account for q and -q
    d1 = max(abs(a - b) for a, b in zip(fq, pq))
    d2 = max(abs(a + b) for a, b in zip(fq, pq))
    d = min(d1, d2)
    flag = "" if d < 1e-3 else "  <-- diff"
    fmt = lambda v: "[" + ",".join(f"{x:7.4f}" for x in v) + "]"
    print(f"{fnm:10} {fmt(fq):>34} {fmt(pq):>34} {d:8.4f}{flag}")
