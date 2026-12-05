"""Prisma 3D glTF clip -> Smash Remix (SSB64) fighter animation .bin.

Run inside Blender with the exported fighter scene open, e.g.:

  blender -b work/Adorabat/model.blend --python tools/prisma_retarget.py -- \
      --input "C:/.../clip.gltf" --out "C:/.../animations/IDLE.bin" \
      --export-dir "C:/.../work/Adorabat" --flags 0x00000000

The Prisma clip's locals are absolute (the node bases are not a reliable rest:
some exports save a posed scene). We therefore rebuild each animated joint as a
delta from the canonical Adorabat rest (appear1.gltf, see adorabat_rest.json) and
apply it on top of the fighter's own rest. Unanimated joints stay at fighter rest.
Translations are scaled by the Prisma->fighter ratio in adorabat_rest.json.
"""
import argparse
import json
import os
import sys

import bpy
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SSB = r"C:\Users\Bluey\Videos\smashremix-redux-dev\scripts\ssb64_model"
if SSB not in sys.path:
    sys.path.insert(0, SSB)

import blend_gamespace as BGS          # noqa: E402
import anim_save as AS                 # noqa: E402
import figatree as FT                  # noqa: E402
from prisma_gltf import Gltf           # noqa: E402

A = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # glTF Y up -> Blender
Ai = A.inverted()

REST_FILE = os.path.join(HERE, "adorabat_rest.json")
REST = json.load(open(REST_FILE, encoding="utf-8"))
K = float(REST["scale"])

# Prisma skeleton root -> fighter hidden root
ROOT_MAP = (("adorabat", "TransN"), ("TopJoint", "XRotN"))
JOINTS = [f"joint_{n:02d}" for n in range(25)]

# hidden-part flags (figatree.py: bit 31 is TransN, bit 30 XRotN, bit 29 YRotN)
FLAG_TRANSN = 0x80000000
FLAG_XROTN = 0x40000000
FLAG_YROTN = 0x20000000


def vec(v):
    return Vector(v)


def quat(q):
    q = Quaternion((q[3], q[0], q[1], q[2]))
    q.normalize()
    return q


def rest_tuple(d):
    return vec(d["t"]), quat(d["q"]), vec(d["s"])


PR_REST = {n: rest_tuple(REST["joints"][str(n)]) for n in range(25)}
FG_REST = {n: rest_tuple(REST["fighter"][str(n)]) for n in range(25)}
PR_ROOT = {name: rest_tuple(d) for name, d in REST["roots"].items()}


def qang(a, b):
    return abs(a.dot(b))


class Retargeter:
    def __init__(self, export_dir, fps=60):
        self.export_dir = export_dir
        self.fps = fps
        self.arm = BGS.fighter_armature()
        if self.arm is None:
            raise RuntimeError("no fighter armature (open the exported model.blend)")
        self.gs = BGS._GameSpace.make(export_dir)
        if self.gs is None:
            raise RuntimeError("could not build the game space (need model.gltf)")

        gl = json.load(open(os.path.join(export_dir, "model.gltf"), encoding="utf-8"))
        nodes = gl["nodes"]
        parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
        by_name = {n.get("name"): i for i, n in enumerate(nodes)}

        def node_rest(name):
            i = by_name.get(name)
            if i is None:
                return Vector((0, 0, 0)), Quaternion((1, 0, 0, 0)), Vector((1, 1, 1))
            n = nodes[i]
            return (vec(n.get("translation", [0, 0, 0])), quat(n.get("rotation", [0, 0, 0, 1])),
                    vec(n.get("scale", [1, 1, 1])))

        self.fg_root = {name: node_rest(name) for _, name in ROOT_MAP}
        self.fg_root["YRotN"] = node_rest("YRotN")
        self.anim_flags = None
        self.gparent = {}
        for b in self.gs.bones:
            i = by_name.get(b)
            if i is not None and i in parent:
                self.gparent[b] = nodes[parent[i]].get("name")
        self.order = [b for b in ("TransN", "XRotN", "YRotN") + tuple(JOINTS)
                      if b in self.gs.corr and b in self.arm.pose.bones]

    # -- input mapping ---------------------------------------------------
    def rest_err(self, g, i, name):
        t, q, _ = g.rest_local(i)
        if name.isdigit() and int(name) in PR_REST:
            rt, rq, _ = PR_REST[int(name)]
        else:
            rt, rq, _ = PR_ROOT[name]
        return float((vec(t) - rt).length) * K + 180.0 * (1.0 - qang(quat(q), rq))

    def node_of(self, g, name):
        """Canonical node for a Prisma name; if one of several duplicates is animated,
        prefer it (appear1/2 animate the near-identical duplicate tail branch)."""
        cands = [i for i, n in enumerate(g.names) if n == name]
        if not cands:
            return None
        if len(cands) == 1:
            return cands[0]
        animated = [i for i in cands if g.is_animated(i)]
        pool = animated or cands
        return min(pool, key=lambda i: self.rest_err(g, i, name))

    # -- clip -> intended game-space locals ------------------------------
    def locals_for(self, g, t):
        """{bone: game-space local Matrix} at clip time t."""
        L = {}
        for n in range(25):
            name = str(n)
            idx = self.node_of(g, name)
            pt, pq, ps = PR_REST[n]
            ft, fq, fs = FG_REST[n]
            if idx is not None and g.is_animated(idx):
                at, aq, as_ = g.local_at(idx, t)
                at, aq, as_ = vec(at), quat(aq), vec(as_)
                L[f"joint_{n:02d}"] = make_local(
                    ft + (at - pt) * K,
                    fq @ (pq.inverted() @ aq),
                    Vector((fs[i] * (as_[i] / ps[i] if ps[i] else 1.0) for i in range(3))))
            else:
                L[f"joint_{n:02d}"] = make_local(ft, fq.copy(), fs.copy())
        for pname, fname in ROOT_MAP:
            idx = self.node_of(g, pname)
            pt, pq, ps = PR_ROOT[pname]
            ft, fq, fs = self.fg_root[fname]
            if idx is not None and g.is_animated(idx):
                at, aq, as_ = g.local_at(idx, t)
                at, aq, as_ = vec(at), quat(aq), vec(as_)
                L[fname] = make_local(
                    ft + (at - pt) * K,
                    fq @ (pq.inverted() @ aq),
                    Vector((fs[i] * (as_[i] / ps[i] if ps[i] else 1.0) for i in range(3))))
            else:
                L[fname] = make_local(ft, fq.copy(), fs.copy())
        if "YRotN" in self.gs.corr:
            t, q, s = self.fg_root["YRotN"]
            L["YRotN"] = make_local(t, q, s)

        # A motion that leaves the hidden root out of its joint array keeps the root at
        # its rest; fold the Prisma root motion into joint_00 so CSS-style hops/spins
        # (which the old animation files also carry in joint_00) survive flags 0x0.
        if self.anim_flags is not None:
            tr, qr, sr = self.fg_root["TransN"]
            xr, qx, sx = self.fg_root["XRotN"]
            t_rest = make_local(tr, qr, sr)
            x_rest = make_local(xr, qx, sx)
            T, X = L["TransN"], L["XRotN"]
            T_game = T if self.anim_flags & FLAG_TRANSN else t_rest
            X_game = X if self.anim_flags & FLAG_XROTN else x_rest
            if not (self.anim_flags & FLAG_TRANSN) or not (self.anim_flags & FLAG_XROTN):
                L["joint_00"] = (T_game @ X_game).inverted() @ (T @ X @ L["joint_00"])
                L["TransN"] = t_rest
                L["XRotN"] = x_rest
        return L

    def build(self, g, name, loop=False, flags=None):
        self.anim_flags = flags

        nframes = max(2, int(round(g.duration() * self.fps)) + 1)
        act = bpy.data.actions.new(name)
        ad = self.arm.animation_data or self.arm.animation_data_create()
        ad.action = act
        if hasattr(ad, "action_slot") and getattr(act, "slots", None):
            ad.action_slot = act.slots[0]
        pbs = self.arm.pose.bones
        prev_q = {}
        intended = []
        for fr in range(nframes):
            t = fr / self.fps
            L = self.locals_for(g, t)
            G, M = {}, {}
            for b in self.order:
                p = self.gparent.get(b)
                G[b] = (G[p] @ L[b]) if p in G else L[b]
                M[b] = A @ G[b] @ Ai @ self.gs.corr[b]
                bone = self.arm.data.bones[b]
                if bone.parent is not None and bone.parent.name in M:
                    rel = bone.parent.matrix_local.inverted() @ bone.matrix_local
                    basis = rel.inverted() @ M[bone.parent.name].inverted() @ M[b]
                else:
                    basis = bone.matrix_local.inverted() @ M[b]
                loc, rot, scale = basis.decompose()
                if b in prev_q:
                    rot.make_compatible(prev_q[b])
                prev_q[b] = rot
                pb = pbs[b]
                pb.rotation_mode = "QUATERNION"
                pb.location, pb.rotation_quaternion, pb.scale = loc, rot, scale
                for prop in ("location", "rotation_quaternion", "scale"):
                    pb.keyframe_insert(prop, frame=fr, group=b)
            intended.append(L)
        act.use_fake_user = True
        try:
            act.use_frame_range = True
            act.frame_start, act.frame_end = 0, nframes - 1
        except (AttributeError, TypeError):
            pass
        act["n64_loop"] = bool(loop)
        act["n64_source"] = g.path
        return act, nframes, intended

    def verify(self, act, intended):
        self.gs.use(act)
        worst = 0.0
        worst_b = None
        for fr, want in enumerate(intended):
            bpy.context.scene.frame_set(fr)
            got = self.gs.sample(fr)
            for b in self.order:
                if b not in got or b not in want:
                    continue
                d = max(abs(got[b][r][c] - want[b][r][c]) for r in range(4) for c in range(4))
                if d > worst:
                    worst, worst_b = float(d), b
        return worst, worst_b


def make_local(t, q, s):
    s = Vector(s)
    if max(s) - min(s) < 1e-4 and all(abs(x - 1.0) < 1e-4 for x in s):
        s = Vector((1.0, 1.0, 1.0))          # rest scale noise: keep the game's exact rest
    elif max(s) - min(s) < 1e-6:
        s = Vector((sum(s) / 3.0,) * 3)
    return Matrix.Translation(t) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((*s, 1.0))


def parse_flags(s, manifest, target_action):
    if s is None:
        if not target_action:
            raise SystemExit("need --flags or --target-action")
        fa = json.load(open(os.path.join(os.path.dirname(manifest), "manifest.json"),
                            encoding="utf-8"))["fighter_animations"]
        hit = None
        for key, v in fa.items():
            names = [x.strip() for x in key.split("|")]
            if target_action in names or target_action in (v.get("actions") or []):
                hit = v
                break
        if hit is None:
            raise SystemExit(f"target action {target_action!r} not in the manifest")
        return int(hit["flags"], 16), bool(hit.get("loop"))
    s = str(s).strip()
    return int(s, 16) if not s.lower().startswith("0x") else int(s, 16), None


def main():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="Prisma-exported .gltf/.glb clip")
    ap.add_argument("--out", required=True, help="output .bin path")
    ap.add_argument("--export-dir", required=True, help="ssb64_model export folder (model.blend/manifest.json)")
    ap.add_argument("--flags", help="motion flags (hex), e.g. 0x00000000")
    ap.add_argument("--target-action", help="existing action name: use its flags/loop")
    ap.add_argument("--loop", action="store_true", help="loop the clip")
    ap.add_argument("--name", help="Blender action name (default: output stem)")
    ap.add_argument("--no-verify", action="store_true")
    args = ap.parse_args(argv)

    flags = int(args.flags, 16) if args.flags else None
    loop = bool(args.loop)
    if flags is None:
        flags, man_loop = parse_flags(None, os.path.join(args.export_dir, "manifest.json"),
                                      args.target_action)
        if args.target_action and man_loop is not None and not args.loop:
            loop = bool(man_loop)
    export_dir = os.path.normpath(os.path.abspath(args.export_dir))
    g = Gltf(args.input)
    name = args.name or os.path.splitext(os.path.basename(args.out))[0]

    rt = Retargeter(export_dir)
    act, nf, intended = rt.build(g, name, loop=loop, flags=flags)
    print(f"[retarget] {os.path.basename(args.input)}: {nf} frames @ {rt.fps}fps, "
          f"flags=0x{flags:08X}, loop={loop}")
    if not args.no_verify:
        err, bone = rt.verify(act, intended)
        print(f"[retarget] verify: worst action sample error {err:.6g} ({bone})")
        if err > 1e-3:
            print("[retarget] WARNING: action does not reproduce the intended locals")
    if args.out.lower() == "none":
        return
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    written, frames, size = AS.save_bin(act, os.path.abspath(args.out), export_dir,
                                        flags, loop=loop)
    print(f"[retarget] wrote {args.out}: {size} bytes, {frames} frames, "
          f"play flags=0x{written:08X}")


if __name__ == "__main__":
    main()
