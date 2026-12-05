"""Batch-convert Prisma clip .gltf files to Smash Remix fighter .bin files.

Run inside Blender with the exported Adorabat scene open:

  blender -b work/Adorabat/model.blend --python tools/convert_prisma_clips.py -- \
      --clips "C:/Users/Bluey/Downloads/adorabat_animation" \
      --out   "C:/Users/Bluey/Downloads/PrismaToN64/work/out" \
      --export-dir "C:/Users/Bluey/Downloads/PrismaToN64/work/Adorabat" \
      --fbx-dir "C:/Users/Bluey/Downloads/PrismaToN64/work/out/fbx"

Each clip is matched onto the fighter rig by tools/bone_map.py (geometry + topology,
not joint names or order) and baked in world space, so clips from a rig that does not
match the original Adorabat export still convert. The map is built from the first clip
and written to <out>/mapping.json; pass --map to reuse one vetted map, --maps to bake
each clip with its own from a folder (<dir>/<clip>.json, as map_folder.py writes them),
or --retarget local for the original Adorabat-only path.

Each clip's motion flags normally have to match the action that will play it.
Clips whose stem names an existing action (appear1, appear2, css, ...) take that
action's flags/loop from the manifest. Everything else defaults to flags 0x0
(the most common action flags); pass --mapping to override:

  {"New Project 2": {"action": "VICTORY1"},
   "idp":          {"action": "IDLE"},
   "New Project 6": {"flags": "0x40000000", "loop": true}}
"""
import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prisma_retarget as PR          # noqa: E402
from prisma_gltf import Gltf          # noqa: E402


def norm(s):
    return "".join(c for c in s.lower() if c.isalnum())


def detect_loop(g, fps):
    """Compare the pose at the first and last sampled frame (same test as analyse_clips)."""
    import math
    dur = g.duration()
    if dur <= 0:
        return False

    def pose(t):
        out = {}
        for n in range(25):
            idx = PR_RETARGETER.node_of(g, str(n))
            if idx is None:
                continue
            out[n] = g.local_at(idx, t)
        for name in ("adorabat", "TopJoint", "idp"):
            idx = PR_RETARGETER.node_of(g, name)
            if idx is not None:
                out[name] = g.local_at(idx, t)
        return out

    a, b = pose(0.0), pose(dur)
    worst_q, worst_t = 0.0, 0.0
    for k in a:
        q0, q1 = a[k][1], b[k][1]
        dot = max(-1.0, min(1.0, abs(float(sum(x * y for x, y in zip(q0, q1))))))
        worst_q = max(worst_q, math.degrees(2 * math.acos(dot)))
        worst_t = max(worst_t, float(sum((x - y) ** 2 for x, y in zip(a[k][0], b[k][0]))) ** 0.5 * PR.K)
    return worst_q < 2.0 and worst_t < 2.0


def load_manifest(export_dir):
    path = os.path.join(export_dir, "manifest.json")
    data = json.load(open(path, encoding="utf-8"))
    lookup = {}
    for key, v in data["fighter_animations"].items():
        names = [x.strip() for x in key.split("|")] + list(v.get("actions") or [])
        for nm in names:
            lookup.setdefault(norm(nm), v)
    return lookup


def resolve(stem, manifest, mapping, default_flags):
    entry = mapping.get(stem) or mapping.get(os.path.basename(stem)) or {}
    action = entry.get("action")
    if action:
        v = manifest.get(norm(action))
        if v is None:
            raise SystemExit(f"action {action!r} not in the manifest (clip {stem!r})")
        flags = int(entry.get("flags", v["flags"]), 16)
        loop = bool(entry.get("loop", v.get("loop", False)))
        return action, flags, loop
    if "flags" in entry:
        return None, int(entry["flags"], 16), bool(entry.get("loop", False))
    v = manifest.get(norm(stem))
    if v is not None:
        return stem, int(v["flags"], 16), bool(v.get("loop", False))
    return None, default_flags, None       # loop: detect from the clip


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--export-dir", required=True)
    ap.add_argument("--mapping", help="JSON file {clip stem: {action|flags, loop}}")
    ap.add_argument("--default-flags", default="0x00000000")
    ap.add_argument("--fps", type=int, default=60)
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--fbx-dir", help="also bake each clip to <dir>/<clip>.fbx")
    mg = ap.add_mutually_exclusive_group()
    mg.add_argument("--map", help="one bone map JSON for every clip (default: auto-build)")
    mg.add_argument("--maps", metavar="DIR",
                    help="folder of per-clip maps, <clip>.json (map_folder.py output)")
    ap.add_argument("--map-source", help="clip used to build the bone map (default: first clip)")
    ap.add_argument("--target-model", help="fighter model.gltf (default: <export-dir>/model.gltf)")
    ap.add_argument("--retarget", choices=("world", "local"), default="world")
    args = ap.parse_args(argv)

    global PR_RETARGETER
    export_dir = os.path.normpath(os.path.abspath(args.export_dir))
    out_dir = os.path.normpath(os.path.abspath(args.out))
    os.makedirs(out_dir, exist_ok=True)
    manifest = load_manifest(export_dir)
    mapping = json.load(open(args.mapping, encoding="utf-8")) if args.mapping else {}
    default_flags = int(args.default_flags, 16)

    clips = sorted(glob.glob(os.path.join(args.clips, "*.gltf")) +
                   glob.glob(os.path.join(args.clips, "*.glb")))

    bone_map_obj = None
    per_clip_maps = None
    stems = [os.path.splitext(os.path.basename(p))[0] for p in clips]

    if args.retarget == "world":
        if args.maps:
            maps_dir = os.path.normpath(os.path.abspath(args.maps))
            missing = [s for s in stems
                       if not os.path.isfile(os.path.join(maps_dir, s + ".json"))]
            if missing:
                raise SystemExit(f"[convert] no map in {maps_dir} for {len(missing)} "
                                 f"clip(s): {', '.join(missing)}")
            per_clip_maps = {s: os.path.join(maps_dir, s + ".json") for s in stems}
            print(f"[convert] {len(per_clip_maps)} per-clip maps from {maps_dir}")
        elif args.map:
            bone_map_obj = json.load(open(args.map, encoding="utf-8"))
        else:
            source = args.map_source or (clips[0] if clips else None)
            if source is None:
                raise SystemExit(f"no clips in {args.clips}")
            target = args.target_model or os.path.join(export_dir, "model.gltf")
            bone_map_obj = PR.BM.build_map(source, target)
            with open(os.path.join(out_dir, "mapping.json"), "w", encoding="utf-8") as fh:
                json.dump(bone_map_obj, fh, indent=1)
            mapped = sum(1 for v in bone_map_obj["bones"].values()
                         if v and v.get("node") is not None and not v.get("hidden"))
            print(f"[convert] bone map from {os.path.basename(source)}: {mapped}/25 joints, "
                  f"scale {bone_map_obj['scale']:.4f} -> {os.path.join(out_dir, 'mapping.json')}")
            if bone_map_obj["unmapped"]:
                print(f"[convert] WARNING unmapped fighter joints: "
                      f"{', '.join(bone_map_obj['unmapped'])}")

    PR_RETARGETER = PR.Retargeter(export_dir, fps=args.fps, mapping=bone_map_obj)
    retargeters = {}

    def retargeter_for(stem):
        """The map this clip is baked with: its own under --maps, else the shared one."""
        if per_clip_maps is None:
            return PR_RETARGETER
        mpath = per_clip_maps[stem]
        if mpath not in retargeters:
            retargeters[mpath] = PR.Retargeter(
                export_dir, fps=args.fps,
                mapping=json.load(open(mpath, encoding="utf-8")))
        return retargeters[mpath]

    rows = []
    for path in clips:
        stem = os.path.splitext(os.path.basename(path))[0]
        target, flags, loop = resolve(stem, manifest, mapping, default_flags)
        if loop is None:
            loop = detect_loop(Gltf(path), args.fps)
        rt = retargeter_for(stem)
        g = Gltf(path)
        try:
            act, nframes, intended = rt.build(g, f"prisma_{norm(stem)}", loop=loop,
                                              flags=flags)
        except Exception as e:                       # noqa: BLE001 - report and keep going
            print(f"[convert] {stem}: FAILED to build: {e}")
            rows.append(dict(clip=stem, error=str(e)))
            continue
        err = None
        rel = None
        if not args.no_verify:
            err, bad, rel = rt.verify(act, intended)
        out = os.path.join(out_dir, stem + ".bin")
        written, frames, size = PR.AS.save_bin(act, out, export_dir, flags, loop=loop)
        fbx = None
        if args.fbx_dir:
            fbx = os.path.join(os.path.normpath(os.path.abspath(args.fbx_dir)), stem + ".fbx")
            try:
                rt.export_fbx(act, fbx, nframes)
            except SystemExit as exc:
                print(f"[convert] {stem}: FBX export failed: {exc}")
                fbx = None
        row = dict(clip=stem, source=path, out=out, target=target, action=act.name,
                   bone_map=(per_clip_maps[stem] if per_clip_maps else args.map),
                   frames=nframes, flags=f"0x{flags:08X}", play_flags=f"0x{written:08X}",
                   loop=bool(loop), bytes=size, saved_frames=frames, fbx=fbx,
                   verify=None if err is None else round(float(err), 8))
        rows.append(row)
        print(f"[convert] {stem:16} -> {os.path.basename(out):22} "
              f"{nframes:3d}fr flags=0x{flags:08X} loop={str(bool(loop)):5} "
              f"{size:5d}B target={target or 'candidate'}"
              + (f" verify={err:.2g} ({rel:.1g} of scale)" if err is not None else ""))

    with open(os.path.join(out_dir, "converted.json"), "w", encoding="utf-8") as fh:
        json.dump(rows, fh, indent=1)
    print(f"[convert] wrote {len([r for r in rows if 'error' not in r])}/{len(clips)} clips "
          f"to {out_dir}")


if __name__ == "__main__":
    main()
