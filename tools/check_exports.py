"""Rebuild the FBX from the committed bone maps and check them against work/out/fbx.

Run inside Blender with the fighter scene open, from the repo root:

  blender -b work/Adorabat/model.blend --python tools/check_exports.py

Drift shows up here: a map edited or deleted, a retarget change that moves the pose, or a
committed .fbx that no longer comes from the maps next to it. Each clip is baked with the
same flags the batch driver resolves, then compared with compare_fbx.py. Exits 1 on any
difference. The .bin files need the ssb64_model scripts, so they are not covered.
"""
import argparse
import glob
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import compare_fbx as CF                    # noqa: E402
import convert_prisma_clips as CC           # noqa: E402
import prisma_retarget as PR                # noqa: E402
from prisma_gltf import Gltf                # noqa: E402


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    work = os.path.join(HERE, "..", "work")
    ap.add_argument("--clips", default=os.path.join(work, "clips", "adorabat_animation"))
    ap.add_argument("--maps", default=os.path.join(work, "maps"))
    ap.add_argument("--fbx", default=os.path.join(work, "out", "fbx"))
    ap.add_argument("--export-dir", default=os.path.join(work, "Adorabat"))
    ap.add_argument("--tolerance", type=float, default=1e-6,
                    help="largest allowed deviation in scene units (default 1e-6)")
    args = ap.parse_args(argv)

    export_dir = os.path.normpath(os.path.abspath(args.export_dir))
    maps_dir = os.path.normpath(os.path.abspath(args.maps))
    fbx_dir = os.path.normpath(os.path.abspath(args.fbx))
    clips = sorted(glob.glob(os.path.join(args.clips, "*.gltf")) +
                   glob.glob(os.path.join(args.clips, "*.glb")))
    if not clips:
        raise SystemExit(f"[check] no clips in {args.clips}")

    manifest = CC.load_manifest(export_dir)
    tmp = tempfile.mkdtemp(prefix="check_exports_")
    built, nomap, fails = [], [], 0
    try:
        for path in clips:
            stem = os.path.splitext(os.path.basename(path))[0]
            mapfile = os.path.join(maps_dir, stem + ".json")
            if not os.path.isfile(mapfile):
                nomap.append(stem)
                continue
            _, flags, loop = CC.resolve(stem, manifest, {}, 0)
            with open(mapfile, encoding="utf-8") as fh:
                rt = PR.Retargeter(export_dir, mapping=json.load(fh))
            act, nframes, intended = rt.build(Gltf(path), stem, loop=bool(loop), flags=flags)
            # Verify before exporting, exactly as the CLI and the batch driver do: the
            # export depends on the scene having been walked, and a bake taken straight
            # after build() lands a float32 step away from the committed file.
            err, _, rel = rt.verify(act, intended)
            out = os.path.join(tmp, stem + ".fbx")
            rt.export_fbx(act, out, nframes)
            built.append((stem, out, err, rel))

        # Compare only once every clip is baked: opening an FBX empties the scene, and the
        # baking above needs the fighter armature.
        for stem, new, err, rel in built:
            ref = os.path.join(fbx_dir, stem + ".fbx")
            print(f"[check] {stem} (baked pose {err:.2g} from intent, {rel:.1g} of scale)")
            if not os.path.isfile(ref):
                print(f"[check] FAIL: no committed file {ref}")
                fails += 1
                continue
            fails += CF.compare(ref, new, tolerance=args.tolerance)
        for stem in nomap:
            print(f"[check] FAIL: no map {os.path.join(maps_dir, stem + '.json')}")
        fails += len(nomap)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"[check] {len(built)} baked from {maps_dir}, {fails} failed")
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
