import collections
import json
import re

m = json.load(open(r"C:\Users\Bluey\Downloads\PrismaToN64\work\Adorabat\manifest.json", encoding="utf-8"))
fa = m["fighter_animations"]
c = collections.Counter(v.get("flags") for v in fa.values())
print("flag counts:")
for k, n in sorted(c.items()):
    names = [k2 for k2, v in fa.items() if v.get("flags") == k][:4]
    print(f"  {k}  x{n}   e.g. {names}")

print("\nactions with nonzero flags:")
for k, v in fa.items():
    if int(v.get("flags", "0"), 16) != 0:
        print(f"  {k:40} flags={v['flags']} loop={v.get('loop')} gltf={v.get('gltf')}")

print("\nany with hidden joints in 'joints'?")
for k, v in list(fa.items())[:3]:
    print(" ", k, "->", v.get("joints"))
