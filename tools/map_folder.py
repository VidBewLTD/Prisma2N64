"""Map every Prisma clip in a folder onto the fighter rig, without Blender.

Only needs Python 3 and numpy, so the mapping half of the pipeline runs on a phone:

  pkg install python numpy                     # Termux
  python tools/map_folder.py --clips ~/clips --out ~/maps

Writes <out>/<clip stem>.json for every clip (pass to prisma_retarget.py --map) and
<out>/mapping.json for the folder (pass to convert_prisma_clips.py --map, which maps a
whole batch with one map). The .bin/.fbx export still needs desktop Blender.
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bone_map as BM          # noqa: E402


def mapped_count(map_obj):
    return sum(1 for v in map_obj["bones"].values()
               if v and v.get("node") is not None and not v.get("hidden"))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--clips", required=True, help="folder of Prisma .gltf/.glb clips")
    ap.add_argument("--out", default=os.path.join(HERE, "..", "work", "maps"),
                    help="folder for the map JSON files (default: work/maps)")
    ap.add_argument("--target", default=os.path.join(HERE, "..", "work", "Adorabat",
                                                     "model.gltf"),
                    help="fighter model.gltf holding the rig to map onto")
    ap.add_argument("--report", action="store_true", help="print every bone of every map")
    args = ap.parse_args(argv)

    clips = sorted(glob.glob(os.path.join(args.clips, "*.gltf")) +
                   glob.glob(os.path.join(args.clips, "*.glb")))
    if not clips:
        raise SystemExit(f"[map] no .gltf/.glb clips in {args.clips}")
    if not os.path.exists(args.target):
        raise SystemExit(f"[map] target rig not found: {args.target}")
    os.makedirs(args.out, exist_ok=True)

    best, fails, warns = None, 0, 0
    for path in clips:
        stem = os.path.splitext(os.path.basename(path))[0]
        try:
            m = BM.build_map(path, args.target)
        except Exception as e:                       # noqa: BLE001 - report and keep going
            print(f"[map] {stem}: FAILED: {e}")
            fails += 1
            continue
        out = os.path.join(args.out, stem + ".json")
        with open(out, "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=1)
        n = mapped_count(m)
        missing = m.get("unmapped") or []
        if missing:
            warns += 1
        print(f"[map] {stem:22} {n:2d}/25 joints  -> {out}")
        if missing:
            print(f"[map] {'':22} unmapped: {', '.join(missing)}")
        if args.report:
            BM.report(m)
        if best is None or n > best[0]:
            best = (n, stem, m)

    if best is not None:
        folder = os.path.join(args.out, "mapping.json")
        with open(folder, "w", encoding="utf-8") as fh:
            json.dump(best[2], fh, indent=1)
        print(f"[map] folder map from {best[1]} ({best[0]}/25 joints) -> {folder}")

    print(f"[map] {len(clips) - fails} mapped, {fails} failed, {warns} with unmapped joints")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
