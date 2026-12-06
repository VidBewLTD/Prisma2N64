"""Prisma 3D glTF clip -> Smash Remix (SSB64) fighter animation .bin (+ .fbx).

Run inside Blender with the exported fighter scene open, e.g.:

  blender -b work/Adorabat/model.blend --python tools/prisma_retarget.py -- \
      --input "C:/.../clip.gltf" --out "C:/.../animations/IDLE.bin" \
      --export-dir "C:/.../work/Adorabat" --flags 0x00000000 \
      --fbx "C:/.../animations/IDLE.fbx"

Two things make this work on a rig that is not the original Adorabat export:

* bone_map.py matches the clip's joints to the SSB64 joints (geometry + topology,
  not a name or index convention), so a clip whose bones are named or ordered
  differently still lands on the right limb;
* retarget_math.py transfers each joint's motion as a *world-space* rotation delta,
  so the two rigs may orient their bones however they like. The old local-frame
  delta assumed identical bone axes, which is what mangled foreign rigs.

The map is built from the first clip and can be saved (--save-map) and reused
(--map). Set SSB64_MODEL_DIR if the Smash Remix scripts are not in the default
location. Without those scripts only the FBX can be written
(`--out none --fbx clip.fbx`): the pose is then built straight from model.gltf
and the armature's own rest matrices.
"""
import argparse
import json
import os
import sys

import bpy
import numpy as np
from mathutils import Matrix, Quaternion, Vector

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
SSB = os.environ.get("SSB64_MODEL_DIR",
                     r"C:\Users\Bluey\Videos\smashremix-redux-dev\scripts\ssb64_model")
if SSB not in sys.path:
    sys.path.insert(0, SSB)

try:                                   # ssb64_model: only needed to write .bin files
    import blend_gamespace as BGS      # noqa: E402
except ImportError:
    BGS = None
try:
    import anim_save as AS             # noqa: E402
except ImportError:
    AS = None
import bone_map as BM                  # noqa: E402
import retarget_math as RM             # noqa: E402
from prisma_gltf import Gltf           # noqa: E402

A = Matrix(((1, 0, 0, 0), (0, 0, -1, 0), (0, 1, 0, 0), (0, 0, 0, 1)))   # glTF Y up -> Blender
Ai = A.inverted()

REST_FILE = os.path.join(HERE, "adorabat_rest.json")
REST = json.load(open(REST_FILE, encoding="utf-8"))
K = float(REST["scale"])

# Prisma skeleton root -> fighter hidden root (used by the legacy local retarget)
ROOT_MAP = (("adorabat", "TransN"), ("TopJoint", "XRotN"))
JOINTS = [f"joint_{n:02d}" for n in range(25)]

# hidden-part flags (figatree.py: bit 31 is TransN, bit 30 XRotN, bit 29 YRotN)
FLAG_TRANSN = 0x80000000
FLAG_XROTN = 0x40000000
FLAG_YROTN = 0x20000000

# A correct bake is limited by Blender's single-precision pose maths, which lands about
# 1e-7 of the scale of the values compared. Judge a bake against that ratio: the same
# relative error is 1e-4 on a joint near the origin and 2e-3 on one that swings
# thousands of units out, so an absolute limit flags good clips that reach far.
VERIFY_REL_TOL = 1e-5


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
    def __init__(self, export_dir, fps=60, mapping=None):
        self.export_dir = export_dir
        self.fps = fps
        self.map_obj = None
        self.map_bones = {}
        self.map_scale = 1.0
        self.map_align = None
        self.world_mode = False
        self.chain = []
        self.t_rest_local = {}
        self.t_parent = {}
        self.t_rest_world = {}

        self.arm = BGS.fighter_armature() if BGS is not None else None
        if self.arm is None:
            self.arm = self._find_armature()
        if self.arm is None:
            raise RuntimeError("no fighter armature (open the exported model.blend)")
        self.gs = BGS._GameSpace.make(export_dir) if BGS is not None else None
        if self.gs is None:
            print("[retarget] ssb64_model scripts not found: building the pose "
                  "directly from model.gltf (FBX yes, .bin no)")

        gl = json.load(open(os.path.join(export_dir, "model.gltf"), encoding="utf-8"))
        nodes = gl["nodes"]
        self._nodes = nodes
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
        if self.gs is not None:
            for b in self.gs.bones:
                i = by_name.get(b)
                if i is not None and i in parent:
                    self.gparent[b] = nodes[parent[i]].get("name")
        self.corr = dict(self.gs.corr) if self.gs is not None else {}
        self.order = [b for b in ("TransN", "XRotN", "YRotN") + tuple(JOINTS)
                      if b in self.arm.pose.bones and b in by_name
                      and (self.gs is None or b in self.corr)]

        self._node_rest = node_rest
        self._parent = parent
        self._by_name = by_name
        self._name_parent = {}
        for b in ("TransN", "XRotN", "YRotN") + tuple(JOINTS):
            i = by_name.get(b)
            if i is None:
                continue
            p = parent.get(i)
            self._name_parent[b] = nodes[p].get("name") if p is not None else None
        if self.gs is None:
            self._setup_chain()
            self.gparent = {b: self._name_parent[b] for b in self.chain
                            if self._name_parent.get(b)}
            self.corr = self._standalone_corr()
        if mapping:
            self.set_mapping(mapping)

    # -- rig correspondence ----------------------------------------------
    @staticmethod
    def _find_armature():
        """The fighter rig in the open .blend (blend_gamespace normally finds it)."""
        for name in ("fighter", "Fighter"):
            o = bpy.data.objects.get(name)
            if o is not None and o.type == "ARMATURE":
                return o
        for o in bpy.data.objects:
            if o.type == "ARMATURE" and "joint_00" in o.data.bones and "TransN" in o.data.bones:
                return o
        return None

    def _setup_chain(self):
        """Rest locals/parents for the fighter chain, read from model.gltf."""
        bones = [b for b in ("TransN", "XRotN", "YRotN") + tuple(JOINTS) if b in self._by_name]
        self.t_rest_local, self.t_parent, rest_np = {}, {}, {}
        for b in bones:
            self.t_rest_local[b] = self._node_rest(b)
            self.t_parent[b] = self._name_parent.get(b)
            rest_np[b] = self._rest_np(b)
        order, seen = [], set()

        def visit(b):
            if b in seen:
                return
            p = self.t_parent.get(b)
            if p in self.t_rest_local:
                visit(p)
            seen.add(b)
            order.append(b)

        for b in bones:
            visit(b)
        self.chain = order
        self.t_rest_world = RM.rest_worlds(rest_np, self.t_parent, self.chain)

    def _rest_np(self, name):
        """glTF rest local (t, quaternion xyzw, s): what retarget_math expects.

        t_rest_local holds Blender's wxyz quaternions for the legacy paths, but
        compose() unpacks xyzw, so the matrices must be built from the glTF values.
        """
        i = self._by_name.get(name)
        if i is None:
            return np.zeros(3), np.array([0.0, 0.0, 0.0, 1.0]), np.ones(3)
        n = self._nodes[i]
        return (np.asarray(n.get("translation", [0, 0, 0]), float),
                np.asarray(n.get("rotation", [0, 0, 0, 1]), float),
                np.asarray(n.get("scale", [1, 1, 1]), float))

    def _standalone_corr(self):
        """game-space local -> pose bone matrix, replacing blend_gamespace.corr.

        build() applies `M = A @ G @ Ai @ corr`; at the fighter's rest G is the
        model.gltf rest world and the pose must be exactly the armature rest, so
        corr = (A @ rest_world @ Ai)^-1 @ bone.matrix_local. That also folds in any
        unit difference between model.gltf and the .blend.
        """
        corr = {}
        for b in self.chain:
            if b not in self.t_rest_world or b not in self.arm.data.bones:
                continue
            rest = Matrix(np.asarray(self.t_rest_world[b]).tolist())
            corr[b] = (A @ rest @ Ai).inverted() @ self.arm.data.bones[b].matrix_local
        return corr
    def _sample_locals(self, fr):
        """{bone: game-space local} read back off the posed armature (no blend_gamespace)."""
        bpy.context.view_layer.update()
        world = {}
        for b in self.order:
            if b in self.corr:
                world[b] = Ai @ self.arm.pose.bones[b].matrix @ self.corr[b].inverted() @ A
        out = {}
        for b in self.order:
            if b not in world:
                continue
            p = self.gparent.get(b)
            out[b] = (world[p].inverted() @ world[b]) if p in world else world[b]
        return out
    def set_mapping(self, map_obj):
        """Use a bone_map map: retarget in world space onto the mapped joints."""
        self.map_obj = map_obj
        self.map_bones = BM.mapping_for_retarget(map_obj)
        self.map_scale = float(map_obj.get("scale", 1.0))
        self.map_align = BM.alignment(map_obj)
        self.world_mode = bool(self.map_bones)
        self._setup_chain()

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
    def _fold_flags(self, L):
        """A motion that leaves the hidden root out of its joint array keeps the root at
        its rest; fold the Prisma root motion into joint_00 so CSS-style hops/spins
        (which the old animation files also carry in joint_00) survive flags 0x0."""
        if self.anim_flags is None or "TransN" not in L or "XRotN" not in L or "joint_00" not in L:
            return L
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

    def locals_world(self, g, t):
        """Mapped rig: transfer world-space deltas, independent of bone axes.

        This Blender writer places joints in world space, so it uses
        retarget_frame()'s uniform world factor. That is deliberately outside the
        local three-axis contract of retarget_frame_rotational(), which the glTF
        retarget and check_animations.py verify.
        """
        nodes = {b: m["node"] for b, m in self.map_bones.items()}
        src = RM.source_worlds(g.local_at, g.parent, nodes, t)
        L = RM.retarget_frame(self.t_rest_world, self.t_rest_local, self.t_parent,
                              self.chain, self.map_bones, src, self.map_scale,
                              align=self.map_align)
        out = {b: Matrix(np.asarray(M).tolist()) for b, M in L.items()}
        return self._fold_flags(out)

    def locals_legacy(self, g, t):
        """{bone: game-space local Matrix} at clip time t (original Adorabat mapping)."""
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
        if "YRotN" in self.corr:
            t, q, s = self.fg_root["YRotN"]
            L["YRotN"] = make_local(t, q, s)
        return self._fold_flags(L)

    def locals_for(self, g, t):
        if self.world_mode:
            return self.locals_world(g, t)
        return self.locals_legacy(g, t)

    # -- build -----------------------------------------------------------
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
                M[b] = A @ G[b] @ Ai @ self.corr[b]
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
        """(worst error, its bone, the same error relative to the scale compared).

        The pose is single precision inside Blender, so a correct bake differs from the
        intent by a few float32 steps of whatever magnitude the bone reaches: the same
        bake reads ~1e-4 on a joint near the origin and ~2e-3 on one that swings
        thousands of units out. The relative figure is the one to judge by.
        """
        if self.gs is not None:
            self.gs.use(act)
            sample = self.gs.sample
        else:
            sample = self._sample_locals
        worst = 0.0
        worst_b = None
        worst_rel = 0.0
        for fr, want in enumerate(intended):
            bpy.context.scene.frame_set(fr)
            got = sample(fr)
            # Normalise each bone by how far out its world matrix reaches: the pose is
            # stored and inverted in world space, so that is where the float32 steps
            # that make up a correct bake's error are sized. A bone's own local values
            # say nothing - a joint 135 units out passes its error on to children whose
            # locals are small.
            world = {}
            for b in self.order:
                if b in want:
                    p = self.gparent.get(b)
                    world[b] = (world[p] @ want[b]) if p in world else want[b]
            for b in self.order:
                if b not in got or b not in want:
                    continue
                w, g = want[b], got[b]
                d = max(abs(g[r][c] - w[r][c]) for r in range(4) for c in range(4))
                ref = world[b]
                scale = max(1.0, max(abs(ref[r][c]) for r in range(3) for c in range(4)))
                worst_rel = max(worst_rel, d / scale)
                if d > worst:
                    worst, worst_b = float(d), b
        return worst, worst_b, float(worst_rel)

    # -- FBX -------------------------------------------------------------
    def _fbx_meshes(self):
        """Meshes skinned to the fighter and visible right now (the active costume),
        so the exported FBX shows a body instead of bare bones."""
        out = []
        for o in bpy.data.objects:
            if o.type != "MESH" or o.hide_viewport:
                continue
            if not any(m.type == "ARMATURE" and m.object is self.arm for m in o.modifiers):
                continue
            try:
                if not o.visible_get():
                    continue
            except RuntimeError:
                pass
            out.append(o)
        return out

    def export_fbx(self, act, path, nframes):
        """Bake the action onto the fighter armature and write an FBX."""
        scn = bpy.context.scene
        scn.frame_start, scn.frame_end = 0, nframes - 1
        ad = self.arm.animation_data or self.arm.animation_data_create()
        ad.action = act
        if hasattr(ad, "action_slot") and getattr(act, "slots", None):
            ad.action_slot = act.slots[0]
        prev = bpy.context.view_layer.objects.active
        try:
            bpy.ops.object.mode_set(mode="OBJECT")
        except RuntimeError:
            pass
        bpy.ops.object.select_all(action="DESELECT")
        meshes = self._fbx_meshes()
        for o in meshes:
            o.select_set(True)
        self.arm.select_set(True)
        bpy.context.view_layer.objects.active = self.arm
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        try:
            bpy.ops.export_scene.fbx(
                filepath=path, use_selection=True,
                object_types={"ARMATURE", "MESH"} if meshes else {"ARMATURE"},
                apply_scale_options="FBX_SCALE_NONE", axis_forward="-Z", axis_up="Y",
                add_leaf_bones=False, primary_bone_axis="Y", secondary_bone_axis="X",
                bake_anim=True, bake_anim_use_all_bones=True,
                bake_anim_use_nla_strips=False, bake_anim_use_all_actions=False,
                bake_anim_force_startend_keying=True, bake_anim_step=1.0,
                bake_anim_simplify_factor=0.0)
        except AttributeError as exc:
            raise SystemExit("FBX exporter unavailable: enable the 'FBX format' "
                             "add-on in Blender preferences") from exc
        print(f"[retarget] wrote {path}: {os.path.getsize(path)} bytes (FBX, "
              f"{nframes} frames, {len(meshes)} meshes)")
        if prev is not None:
            bpy.context.view_layer.objects.active = prev
        return path


def make_local(t, q, s):
    s = Vector(s)
    if max(s) - min(s) < 1e-4 and all(abs(x - 1.0) < 1e-4 for x in s):
        s = Vector((1.0, 1.0, 1.0))          # rest scale noise: keep the game's exact rest
    elif max(s) - min(s) < 1e-6:
        s = Vector((sum(s) / 3.0,) * 3)
    return Matrix.Translation(t) @ q.to_matrix().to_4x4() @ Matrix.Diagonal((*s, 1.0))


def get_mapping(args, export_dir, clip_path):
    """--map JSON, else build one from a clip (and save it with --save-map)."""
    if args.map:
        with open(args.map, encoding="utf-8") as fh:
            return json.load(fh)
    target = args.target_model or os.path.join(export_dir, "model.gltf")
    source = args.map_source or clip_path
    m = BM.build_map(source, target)
    mapped = sum(1 for v in m["bones"].values()
                 if v and v.get("node") is not None and not v.get("hidden"))
    print(f"[retarget] built bone map from {os.path.basename(source)}: "
          f"{mapped}/25 joints, scale {m['scale']:.4f}")
    if m["unmapped"]:
        print(f"[retarget] WARNING unmapped fighter joints: {', '.join(m['unmapped'])}")
    if args.save_map:
        os.makedirs(os.path.dirname(os.path.abspath(args.save_map)), exist_ok=True)
        with open(args.save_map, "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=1)
        print(f"[retarget] saved bone map to {args.save_map}")
    return m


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
    ap.add_argument("--out", default="none",
                    help="output .bin path ('none' to skip; needs the ssb64_model scripts)")
    ap.add_argument("--export-dir", required=True, help="ssb64_model export folder (model.blend/manifest.json)")
    ap.add_argument("--flags", help="motion flags (hex), e.g. 0x00000000")
    ap.add_argument("--target-action", help="existing action name: use its flags/loop")
    ap.add_argument("--loop", action="store_true", help="loop the clip")
    ap.add_argument("--name", help="Blender action name (default: output stem)")
    ap.add_argument("--no-verify", action="store_true")
    ap.add_argument("--fbx", help="also write a baked .fbx animation here")
    ap.add_argument("--map", help="bone map JSON from bone_map.py (default: auto-build)")
    ap.add_argument("--map-source", help="clip used to build the bone map (default: --input)")
    ap.add_argument("--save-map", help="write the auto-built bone map here for reuse")
    ap.add_argument("--target-model", help="fighter model.gltf (default: <export-dir>/model.gltf)")
    ap.add_argument("--retarget", choices=("world", "local"), default="world",
                    help="world = bone-map + world-space deltas (default); "
                         "local = original Adorabat-only path")
    args = ap.parse_args(argv)
    if args.out.lower() == "none" and not args.fbx:
        raise SystemExit("nothing to write: pass --out <file.bin> and/or --fbx <file.fbx>")

    flags = int(args.flags, 16) if args.flags else None
    loop = bool(args.loop)
    if flags is None and args.target_action is None and args.out.lower() == "none":
        flags = 0
        print("[retarget] no --flags/--target-action given: using 0x00000000 for the FBX")
    elif flags is None:
        flags, man_loop = parse_flags(None, os.path.join(args.export_dir, "manifest.json"),
                                      args.target_action)
        if args.target_action and man_loop is not None and not args.loop:
            loop = bool(man_loop)
    export_dir = os.path.normpath(os.path.abspath(args.export_dir))
    g = Gltf(args.input)
    stem = (os.path.splitext(os.path.basename(args.out))[0] if args.out.lower() != "none"
            else os.path.splitext(os.path.basename(args.fbx or args.input))[0])
    name = args.name or stem

    mapping = None
    if args.retarget == "world":
        mapping = get_mapping(args, export_dir, os.path.abspath(args.input))

    rt = Retargeter(export_dir, mapping=mapping)
    act, nf, intended = rt.build(g, name, loop=loop, flags=flags)
    print(f"[retarget] {os.path.basename(args.input)}: {nf} frames @ {rt.fps}fps, "
          f"flags=0x{flags:08X}, loop={loop}, mode={args.retarget}")
    if not args.no_verify:
        err, bone, rel = rt.verify(act, intended)
        print(f"[retarget] verify: worst action sample error {err:.6g} ({bone}), "
              f"{rel:.2g} of the coordinate scale")
        if rel > VERIFY_REL_TOL:
            print("[retarget] WARNING: action does not reproduce the intended locals")
    if args.out.lower() != "none":
        if AS is None:
            raise SystemExit("--out needs the ssb64_model scripts; set SSB64_MODEL_DIR, "
                             "or write only an FBX with --out none --fbx clip.fbx")
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        written, frames, size = AS.save_bin(act, os.path.abspath(args.out), export_dir,
                                            flags, loop=loop)
        print(f"[retarget] wrote {args.out}: {size} bytes, {frames} frames, "
              f"play flags=0x{written:08X}")
    if args.fbx:
        rt.export_fbx(act, args.fbx, nf)


if __name__ == "__main__":
    main()
