#!/usr/bin/env python3
"""Translate FBX animations: to a glTF clip, onto another character, or into a .bin.

The Smash Bros rigs committed under "smash bros rigs and models" are ASCII FBX 6.1.
Blender's FBX importer refuses those outright ("ASCII FBX files are not supported"),
which is why nothing in the existing Blender-side pipeline can open the animations.
This reads ASCII FBX (6.x and 7.x) and binary FBX 7.x directly, so an animation can be
translated without Blender, and uses Blender only for the steps that need bpy.

Needs Python 3 with numpy (no Blender for the first two forms). Run it as
`python tools/fbx_translate.py ...`; on Windows that is
`python tools\fbx_translate.py ...`.

  # FBX -> glTF clip: the file's own animation, in a format Blender and bone_map.py read
  python tools/fbx_translate.py --input "MarioWin.fbx" --out work/clips/mario_win.gltf

  # character -> character: Kirby's rig playing Mario's victory animation
  python tools/fbx_translate.py --input "MarioWin.fbx" \
      --rig "Kirby Character Hi Res.fbx" --out work/clips/kirby_win.gltf

  # into the fighter's game animation (needs Blender + the ssb64_model scripts)
  python tools/fbx_translate.py --input "MarioWin.fbx" --fighter work/Adorabat \
      --out work/out/mario_win.bin --fbx-out work/out/fbx/mario_win.fbx

  # what is in a file, without writing anything
  python tools/fbx_translate.py --input "MarioWin.fbx" --list

A character-to-character translation matches bones by the joint number both rigs share
("7" and "joint_07" are the same joint, as bone_map.py already assumes), then by the
container chain above the root (TopJoint here, TransN/XRotN/YRotN on the fighter).
retarget_math.py moves the motion in world space, so bone axes need not agree; the
source's own world frame is kept, which is what a character from the same game needs.
`--align auto` fits a rotation from the two rest poses instead, for a target exported
facing another way (a guess: the rest poses themselves differ). Rotations are
transferred and each character keeps its own bone lengths; the source's displacement
follows on the body chain (so a jump or a body sway still travels) and on any bone the
two rigs give the same offset. `--scale` multiplies that displacement (default 1: the
Smash rigs are all authored in the game's units).

What is translated is the skeleton animation. Mesh models, textures and skins in the
source FBX are ignored; the glTF carries the bones, their bind pose and the animation.
The .bin path writes its own bone map by joint name (the fighter's joint_07 is the
source's "7"), falls back to bone_map.py's geometric match when the names do not
agree, and then lets prisma_retarget.py verify the bake and write the .bin/.fbx.
"""
import argparse
import base64
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import bone_map as BM                      # noqa: E402
import fbx_probe as FP                     # noqa: E402
import retarget_math as RM                 # noqa: E402
from prisma_gltf import Gltf, mat_to_quat, quat_slerp, quat_to_mat  # noqa: E402

TICKS_PER_SECOND = 46186158000.0           # FBX KTime unit
EULER_ORDERS = {0: "XYZ", 1: "XZY", 2: "YZX", 3: "YXZ", 4: "ZXY", 5: "ZYX"}
BONE_TYPES = {"Limb", "LimbNode"}
PROP_NAMES = {"Lcl Translation": "T", "Lcl Rotation": "R", "Lcl Scaling": "S"}
AXIS = {"X": 0, "Y": 1, "Z": 2}
HIDDEN_ROOTS = ("TransN", "XRotN", "YRotN")


# --------------------------------------------------------------------------- maths
def _T(v):
    M = np.eye(4)
    M[:3, 3] = v
    return M


def _Rx(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]], float)


def _Ry(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]], float)


def _Rz(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]], float)


def euler_matrix(degrees, order=0):
    """FBX Euler (degrees, XYZ order 0) -> 3x3; the first named axis is applied first."""
    x, y, z = (math.radians(float(a)) for a in degrees)
    axes = {"X": _Rx(x), "Y": _Ry(y), "Z": _Rz(z)}
    M = np.eye(3)
    for ch in EULER_ORDERS.get(int(order), "XYZ"):
        M = axes[ch] @ M
    return M


def trs(t, q, s):
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(np.asarray(q, float)) @ np.diag(np.asarray(s, float))
    M[:3, 3] = np.asarray(t, float)
    return M


def decompose(M):
    """4x4 -> (translation, xyzw quaternion, scale)."""
    t = np.asarray(M[:3, 3], float)
    R = np.asarray(M[:3, :3], float)
    s = np.linalg.norm(R, axis=0)
    s = np.where(s < 1e-12, 1.0, s)
    q = mat_to_quat(R / s)
    return t, q, s


def rq(q):
    return [round(float(x), 6) for x in q]


def rv(v):
    return [round(float(x), 6) for x in v]


# ----------------------------------------------------------------------- FBX tree
def _strings(node):
    return [p for p in node.props if isinstance(p, str)]


def model_ident(node):
    """(name, type) of a Model, for both FBX 6.1 ("Model::0", "Limb") and 7.x."""
    ss = _strings(node)
    name = FP.decode_name(ss[0]) if ss else ""
    typ = ss[1] if len(ss) > 1 else ""
    return name.split("Model::", 1)[-1], typ


def model_key(node):
    """How a Model is referenced from Connections: an id in 7.x, its name in 6.x."""
    if node.props and isinstance(node.props[0], int):
        return ("id", node.props[0])
    return ("name", model_ident(node)[0])


def ref_key(value):
    if isinstance(value, int):
        return ("id", value)
    return ("name", str(value).split("Model::", 1)[-1])


def properties(node):
    """{property name: [values]} from Properties70 (7.x) or Properties60 (6.x)."""
    out = {}
    for sec in ("Properties70", "Properties60"):
        block = node.first(sec)
        if block is None:
            continue
        for p in block.children:
            if p.name in ("P", "Property") and p.props:
                out[str(p.props[0])] = list(p.props[1:])
    return out


def _numbers(values):
    out = []

    def walk(v):
        if isinstance(v, (list, tuple)):
            for x in v:
                walk(x)
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(float(v))

    walk(values)
    return out


def _vector(props, name, default):
    vals = props.get(name)
    nums = _numbers(vals) if vals else []
    return np.array(nums[-3:], float) if len(nums) >= 3 else np.array(default, float)


def _scalar(props, name, default):
    nums = _numbers(props.get(name) or [])
    return nums[-1] if nums else default


def local_matrix(props):
    """FBX local transform: T * Roff * Rp * Rpre * R * Rpost^-1 * Rp^-1 * Soff * Sp * S * Sp^-1."""
    t = _vector(props, "Lcl Translation", (0, 0, 0))
    r = _vector(props, "Lcl Rotation", (0, 0, 0))
    s = _vector(props, "Lcl Scaling", (1, 1, 1))
    pre = _vector(props, "PreRotation", (0, 0, 0))
    post = _vector(props, "PostRotation", (0, 0, 0))
    roff = _vector(props, "RotationOffset", (0, 0, 0))
    rp = _vector(props, "RotationPivot", (0, 0, 0))
    soff = _vector(props, "ScalingOffset", (0, 0, 0))
    sp = _vector(props, "ScalingPivot", (0, 0, 0))
    order = int(_scalar(props, "RotationOrder", 0))
    M = _T(t)
    M = M @ _T(roff) @ _T(rp)
    M[:3, :3] = M[:3, :3] @ euler_matrix(pre, 0) @ euler_matrix(r, order) @ euler_matrix(post, 0).T
    M = M @ _T(-rp) @ _T(soff) @ _T(sp)
    M[:3, :3] = M[:3, :3] @ np.diag(s)
    M = M @ _T(-sp)
    return M


def array_of(node):
    """Numbers of an array node: binary stores them in props[0], ASCII under `a:`."""
    if node is None:
        return []
    if node.props and isinstance(node.props[0], (list, tuple)):
        return [float(x) for x in node.props[0]]
    child = node.first("a")
    if child is not None:
        return _numbers(child.props)
    return _numbers(node.props)


def key_pairs(key_node):
    """FBX 6.1 `Key: time, value, L, time, value, L, ...` -> (times, values)."""
    nums = _numbers(key_node.props)
    return nums[0::2], nums[1::2]


def _topological(parent, ids):
    order, seen = [], set()

    def visit(i):
        if i in seen:
            return
        p = parent.get(i)
        if p is not None and p in parent:
            visit(p)
        seen.add(i)
        order.append(i)

    for i in ids:
        visit(i)
    return order


GENERIC_WORDS = {"character", "hi", "res", "rig", "win", "css", "idle", "take", "my"}
_RIG_CACHE = {}


def _words(stem):
    parts = re.findall(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+", stem)
    return [p.lower() for p in parts if len(p) >= 3]


class Take:
    """One animation: per-bone channels (times in seconds, local TRS in FBX units)."""

    def __init__(self, name, keys, duration):
        self.name = name
        self.keys = keys          # {(bone idx, "T"|"R"|"S", axis): (times, values)}
        self.duration = duration
        self.samples = {}         # bone idx -> (times, T, Q, S) numpy arrays
        self.times = np.zeros(0)

    def bones(self):
        return sorted({b for (b, _p, _a) in self.keys})

    def prepare(self, rig):
        """Sample every animated bone at the union of its channel key times."""
        animated = self.bones()
        if not animated:
            self.times = np.zeros(0)
            return
        times = sorted({t for (ts, _v) in self.keys.values() for t in ts})
        self.times = np.array(times, float)
        for b in animated:
            rows = []
            prev = None
            for t in times:
                tv = list(rig.rest_t[b])
                euler = list(rig.rest_euler[b])
                sv = list(rig.rest_s[b])
                for prop, target in (("T", tv), ("R", euler), ("S", sv)):
                    for ax in range(3):
                        curve = self.keys.get((b, prop, ax))
                        if curve is None:
                            continue
                        target[ax] = sample_curve(curve, t)
                q = mat_to_quat(euler_matrix(euler, rig.rotation_order[b]))
                if prev is not None and float(np.dot(prev, q)) < 0:
                    q = -q
                prev = q
                rows.append((t, np.array(tv, float), q, np.array(sv, float)))
            self.samples[b] = (
                np.array([r[0] for r in rows], float),
                np.array([r[1] for r in rows], float),
                np.array([r[2] for r in rows], float),
                np.array([r[3] for r in rows], float),
            )

    def local_matrix(self, rig, b, t):
        """The take's own local matrix at t, read from the keys (no prepare() needed)."""
        tv = list(rig.rest_t[b])
        euler = list(rig.rest_euler[b])
        sv = list(rig.rest_s[b])
        for prop, target in (("T", tv), ("R", euler), ("S", sv)):
            for ax in range(3):
                curve = self.keys.get((b, prop, ax))
                if curve is not None:
                    target[ax] = sample_curve(curve, t)
        q = mat_to_quat(euler_matrix(euler, rig.rotation_order[b]))
        return trs(tv, q, sv)

    def sample(self, rig, b, t):
        """(translation, quaternion, scale) of bone b at time t."""
        data = self.samples.get(b)
        if data is None:
            if self.keys and not self.samples:
                # a take with channels that was never prepared would otherwise play its
                # rest pose for the whole clip, silently
                raise SystemExit(f"[fbx] internal: take {self.name!r} sampled before "
                                 "prepare()")
            return rig.rest_t[b], rig.rest_q[b], rig.rest_s[b]
        times, Ts, Qs, Ss = data
        if t <= times[0]:
            return Ts[0], Qs[0], Ss[0]
        if t >= times[-1]:
            return Ts[-1], Qs[-1], Ss[-1]
        k = int(np.searchsorted(times, t, side="right") - 1)
        k = min(k, len(times) - 2)
        span = times[k + 1] - times[k]
        u = float((t - times[k]) / span) if span > 0 else 0.0
        return (Ts[k] * (1 - u) + Ts[k + 1] * u,
                quat_slerp(Qs[k], Qs[k + 1], u),
                Ss[k] * (1 - u) + Ss[k + 1] * u)

    def world_at(self, rig, b, t, memo=None):
        memo = {} if memo is None else memo
        if b in memo:
            return memo[b]
        tv, q, sv = self.sample(rig, b, t)
        M = trs(tv, q, sv)
        p = rig.parent.get(b)
        if p is not None:
            M = self.world_at(rig, p, t, memo) @ M
        memo[b] = M
        return M


def sample_curve(curve, t):
    times, values = curve
    if len(times) == 0:
        return 0.0
    if t <= times[0]:
        return float(values[0])
    if t >= times[-1]:
        return float(values[-1])
    k = int(np.searchsorted(times, t, side="right") - 1)
    k = min(k, len(times) - 2)
    span = times[k + 1] - times[k]
    if span <= 0:
        return float(values[k])
    u = float((t - times[k]) / span)
    return float(values[k] * (1 - u) + values[k + 1] * u)


# ------------------------------------------------------------------------ FBX rig
class FbxRig:
    """Bones, bind pose and takes of one FBX file (ASCII 6.x/7.x or binary 7.x).

    Animation exports in this repo (MarioWin.fbx and friends) carry no rest pose at
    all: every Lcl value is identity and the absolute pose lives only in the take, so
    on its own the rig collapses to the origin. The bind pose is recovered from the
    character model file ("Mario Character Hi Res.fbx"), by `--rest` or by matching
    the first frame against the model files that sit next to the animation.
    """

    def __init__(self, path, rest_path=None, borrow=True):
        self.path = path
        self.name = os.path.basename(path)
        self.kind, self.version, self.root = FP.load(FP.Path(path))
        if not self.version:                     # ASCII 6.x keeps it in FBXHeaderExtension
            ext = self.root.first("FBXHeaderExtension")
            node = ext.first("FBXVersion") if ext is not None else None
            if node is not None and node.props:
                try:
                    self.version = int(node.props[0])
                except (TypeError, ValueError):
                    pass
        self.objects = self.root.first("Objects")
        self._read_bones()
        self._read_rest()
        self._read_takes()
        self.rest_missing = self._missing_rest_fraction() >= 0.95
        self.rest_source = None
        self.rest_borrowed = False
        if borrow and (rest_path or self.rest_missing):
            other = (FbxRig(rest_path, borrow=False) if rest_path
                     else self._find_rest_model())
            if other is not None:
                self._adopt_rest(other)
            elif self.rest_missing and self.takes:
                self._rest_from_take(list(self.takes.values())[0])

    # -- rest pose borrowed from the character model ---------------------
    def _missing_rest_fraction(self):
        n = sum(1 for i in range(len(self.names))
                if np.linalg.norm(self.rest_t[i]) < 1e-6
                and abs(float(self.rest_q[i][3]) - 1.0) < 1e-9
                and np.allclose(self.rest_s[i], 1.0))
        return n / max(len(self.names), 1)

    def _find_rest_model(self):
        """The model FBX a zero-rest animation belongs to: name first, then pose."""
        folder = os.path.dirname(os.path.abspath(self.path))
        mine = {w for w in _words(os.path.splitext(self.name)[0])} - GENERIC_WORDS
        cands = []
        for p in sorted(glob.glob(os.path.join(folder, "*.fbx"))):
            if os.path.abspath(p) == os.path.abspath(self.path):
                continue
            try:
                r = _cached_rest_rig(p)
            except SystemExit:
                continue
            if r is None or r.takes or r._missing_rest_fraction() >= 0.95:
                continue
            named = mine & ({w for w in _words(os.path.splitext(r.name)[0])} - GENERIC_WORDS)
            cands.append((0 if named else 1, r))
        if not cands:
            return None
        take = list(self.takes.values())[0] if self.takes else None
        best = min(cands, key=lambda c: (c[0], self._pose_score(c[1], take)))
        return best[1]

    def _pose_score(self, other, take):
        """How well a candidate's rest matches this take's first frame (0 = perfect)."""
        if take is None:
            return 0.0
        total, n = 0.0, 0
        for i, name in enumerate(self.names):
            if name not in other.names:
                continue
            j = other.names.index(name)
            A = take.local_matrix(self, i, 0.0)
            B = trs(other.rest_t[j], other.rest_q[j], other.rest_s[j])
            total += float(np.abs(A - B).max()) / (1.0 + float(np.abs(B).max()))
            n += 1
        return total / max(n, 1)

    def _adopt_rest(self, other):
        for i, name in enumerate(self.names):
            if name not in other.names:
                continue
            j = other.names.index(name)
            self.rest_t[i] = other.rest_t[j]
            self.rest_q[i] = other.rest_q[j]
            self.rest_s[i] = other.rest_s[j]
            self.rest_euler[i] = other.rest_euler[j]
            self.rotation_order[i] = other.rotation_order[j]
            self.rest_world[i] = other.rest_world[j]
            self.node_local[i] = other.node_local[j]
        self.bind_pose = other.bind_pose
        self.rest_source = other.path
        self.rest_borrowed = True
        self.rest_missing = False

    def _rest_from_take(self, take):
        """Last resort: treat the take's first frame as the rest (warns)."""
        for i in range(len(self.names)):
            t, q, s = decompose(take.local_matrix(self, i, 0.0))
            self.rest_t[i], self.rest_q[i], self.rest_s[i] = t, q, s
            self.rest_euler[i] = np.array([0.0, 0.0, 0.0])
            self.node_local[i] = (t, q, s)
        self.rest_world = RM.rest_worlds(
            {i: (self.rest_t[i], self.rest_q[i], self.rest_s[i]) for i in range(len(self.names))},
            self.parent, self.order)
        self.bind_pose = False
        self.rest_source = "first frame of " + take.name
        print(f"[fbx] WARNING {self.name} has no rest pose and no model file was found: "
              "using the first animation frame as the rest (`--rest` fixes this)")

    # -- bones -----------------------------------------------------------
    def _read_bones(self):
        models = [m for m in (self.objects.find("Model") if self.objects else [])]
        by_key = {}
        for m in models:
            by_key[model_key(m)] = m
        self.names, self.parent = [], {}
        index = {}
        for key, m in by_key.items():
            name, typ = model_ident(m)
            if typ not in BONE_TYPES:
                continue
            index[key] = len(self.names)
            self.names.append(name)
        self.index_of_key = index
        # connections: child model -> parent model
        conns = self.root.first("Connections")
        raw_parent = {}
        for c in (conns.children if conns else []):
            if c.name in ("C", "Connect") and len(c.props) >= 3 and c.props[0] == "OO":
                child, parent = ref_key(c.props[1]), ref_key(c.props[2])
                if child in index and parent in index:
                    raw_parent[index[child]] = index[parent]
        self.parent = raw_parent
        self.order = _topological(self.parent, range(len(self.names)))
        self.props = {}
        for key, i in index.items():
            self.props[i] = properties(by_key[key])

    # -- rest + bind -----------------------------------------------------
    def _read_rest(self):
        self.rest_t, self.rest_q, self.rest_s, self.rest_euler = {}, {}, {}, {}
        self.rotation_order = {}
        for i in range(len(self.names)):
            p = self.props[i]
            M = local_matrix(p)
            t, q, s = decompose(M)
            self.rest_t[i] = t
            self.rest_q[i] = q
            self.rest_s[i] = s
            self.rest_euler[i] = _vector(p, "Lcl Rotation", (0, 0, 0))
            self.rotation_order[i] = int(_scalar(p, "RotationOrder", 0))

        bind = self._bind_pose()
        self.bind_pose = bool(bind) and len(bind) == len(self.names)
        if self.bind_pose:
            self.rest_world = bind
            # A rig saved in a posed state has Lcl values that differ from its bind
            # pose; the glTF node rest must still be the bind pose, because that is the
            # pose the animation is relative to and the one bone_map.py matches against.
            self.node_local = {}
            for i in range(len(self.names)):
                p = self.parent.get(i)
                M = np.linalg.inv(bind[p]) @ bind[i] if p in bind else bind[i]
                self.node_local[i] = decompose(M)
        else:
            self.rest_world = RM.rest_worlds(
                {i: (self.rest_t[i], self.rest_q[i], self.rest_s[i]) for i in range(len(self.names))},
                self.parent, self.order)
            self.node_local = {i: (self.rest_t[i], self.rest_q[i], self.rest_s[i])
                               for i in range(len(self.names))}

    def _bind_pose(self):
        """{bone index: bind world} from the file's Pose object, when it has one."""
        poses = [p for p in self.objects.find("Pose")] if self.objects else []
        chosen = None
        for pose in poses:
            if model_ident(pose)[1] == "BindPose":
                chosen = pose
                break
        if chosen is None and poses:
            chosen = poses[0]
        if chosen is None:
            return {}
        # A PoseNode references a Model by id (7.x) or name (6.x), exactly like a
        # Connection, so the same key maps it onto a bone.
        out = {}
        for pn in chosen.find("PoseNode"):
            node = pn.first("Node")
            mat = pn.first("Matrix")
            if node is None or mat is None or not node.props:
                continue
            i = self.index_of_key.get(ref_key(node.props[0]))
            vals = _numbers(mat.props)
            if i is not None and len(vals) == 16:
                out[i] = np.array(vals, float).reshape(4, 4).T
        return out

    # -- takes -----------------------------------------------------------
    def _read_takes(self):
        self.takes = {}
        takes = self.root.first("Takes")
        for t in (takes.children if takes else []):
            if t.name == "Take":
                self._take_61(t)
        if not self.takes:
            self._takes_74()

    def _bone_by_key(self):
        out = {}
        for m in self.objects.find("Model"):
            key = model_key(m)
            name, typ = model_ident(m)
            if typ in BONE_TYPES and name in self.names:
                i = self.names.index(name)
                out[key] = i
        return out

    def _take_61(self, take):
        name = str(take.props[0]) if take.props else "Take"
        by_key = self._bone_by_key()
        keys = {}
        for model in take.children:
            if model.name != "Model" or not model.props:
                continue
            i = by_key.get(ref_key(model.props[0]))
            if i is None:
                continue
            transform = None
            for ch in model.children:
                if ch.name == "Channel" and ch.props and ch.props[0] == "Transform":
                    transform = ch
            if transform is None:
                continue
            for prop_ch in transform.children:
                if prop_ch.name != "Channel" or not prop_ch.props:
                    continue
                prop = {"T": "T", "R": "R", "S": "S"}.get(str(prop_ch.props[0]))
                if prop is None:
                    continue
                for ax_ch in prop_ch.children:
                    if ax_ch.name != "Channel" or not ax_ch.props:
                        continue
                    ax = AXIS.get(str(ax_ch.props[0]))
                    if ax is None:
                        continue
                    key = ax_ch.first("Key")
                    if key is None:
                        continue
                    times, values = key_pairs(key)
                    if times:
                        keys[(i, prop, ax)] = (times, values)
        if not keys:
            return
        times = [t for (ts, _v) in keys.values() for t in ts]
        local = take.first("LocalTime")
        duration = 0.0
        nums = _numbers(local.props) if local is not None else []
        if len(nums) >= 2:
            duration = nums[1] / TICKS_PER_SECOND
        duration = max(duration, max(times) / TICKS_PER_SECOND)
        for k, (ts, vs) in list(keys.items()):
            order = np.argsort(ts)
            keys[k] = (np.asarray(ts, float)[order] / TICKS_PER_SECOND,
                       np.asarray(vs, float)[order])
        self.takes[name] = Take(name, keys, float(duration))

    def _takes_74(self):
        """FBX 7.x animation: AnimationStack/Layer/CurveNode/AnimationCurve nodes."""
        if not self.objects:
            return
        stacks = self.objects.find("AnimationStack")
        layers = self.objects.find("AnimationLayer")
        cnodes = self.objects.find("AnimationCurveNode")
        curves = self.objects.find("AnimationCurve")
        if not curves:
            return
        conns = self.root.first("Connections")
        layer_ids = {l.props[0] for l in layers}
        stack_ids = {s.props[0] for s in stacks}
        cn_ids = {c.props[0] for c in cnodes}
        curve_owner, cn_model, cn_layer, layer_stack = {}, {}, {}, {}
        for c in (conns.children if conns else []):
            if c.name not in ("C", "Connect") or len(c.props) < 3:
                continue
            kind, a, b = c.props[0], c.props[1], c.props[2]
            prop = c.props[3] if len(c.props) > 3 else None
            if a not in cn_ids and b in cn_ids:      # AnimationCurve -> CurveNode
                curve_owner[a] = (b, str(prop) if prop is not None else None)
            elif a in cn_ids and b in layer_ids:     # CurveNode -> Layer
                cn_layer[a] = b
            elif a in layer_ids and b in stack_ids:  # Layer -> Stack
                layer_stack[a] = b
            elif a in cn_ids:                        # CurveNode -> Model (OP, "Lcl ...")
                cn_model[a] = (ref_key(b), str(prop) if prop is not None else None)
        by_key = self._bone_by_key()
        stack_name = {}
        for s in stacks:
            nm = FP.decode_name(s.props[1]) if len(s.props) > 1 else "Take"
            stack_name[s.props[0]] = (nm.split("AnimationStack::")[-1] or "Take")
        groups = {}
        for curve in curves:
            cid = curve.props[0]
            owner = curve_owner.get(cid)
            if not owner:
                continue
            cn, axis_prop = owner
            model = cn_model.get(cn)
            if not model:
                continue
            i = by_key.get(model[0])
            prop = PROP_NAMES.get(model[1])
            ax = AXIS.get((axis_prop or "").split("|")[-1])
            if i is None or prop is None or ax is None:
                continue
            times = array_of(curve.first("KeyTime"))
            values = array_of(curve.first("KeyValueFloat"))
            n = min(len(times), len(values))
            if not n:
                continue
            layer = cn_layer.get(cn)
            stack = layer_stack.get(layer)
            key = stack_name.get(stack, "Take")
            groups.setdefault(key, {})[(i, prop, ax)] = (
                np.asarray(times[:n], float) / TICKS_PER_SECOND,
                np.asarray(values[:n], float))
        for name, keys in groups.items():
            times = [t for (ts, _v) in keys.values() for t in ts]   # already seconds
            duration = max(times) if times else 0.0
            for s in stacks:
                for p in properties(s).get("LocalStop") or []:
                    try:
                        stop = float(p)
                    except (TypeError, ValueError):
                        continue                    # the "KTime" type tag beside the value
                    duration = max(duration, stop / TICKS_PER_SECOND)
            self.takes[name] = Take(name, keys, float(duration))

    # -- helpers ---------------------------------------------------------
    def take(self, name=None):
        if not self.takes:
            raise SystemExit(f"[fbx] {self.name}: no animation takes (this is a rest/model file)")
        if name is None:
            return list(self.takes.values())[0]
        if name not in self.takes:
            raise SystemExit(f"[fbx] {self.name}: no take {name!r}; have "
                             f"{', '.join(repr(k) for k in self.takes)}")
        return self.takes[name]


class GltfRig:
    """A target rig read from a glTF (the fighter's model.gltf, or a converted clip)."""

    def __init__(self, path):
        self.path = path
        self.name = os.path.basename(path)
        self.g = g = Gltf(path)
        joints = []
        if g.j.get("skins"):
            joints = list(g.j["skins"][0].get("joints") or [])
        if not joints:
            joints = [i for i, n in enumerate(g.nodes) if n.get("mesh") is None]
        self.indices = joints
        self.names = [g.names[i] or f"node_{i}" for i in joints]
        self.parent = {}
        self.rest_t, self.rest_q, self.rest_s = {}, {}, {}
        for i in joints:
            t, q, s = g.rest_local(i)
            self.rest_t[i], self.rest_q[i], self.rest_s[i] = (
                np.asarray(t, float), np.asarray(q, float), np.asarray(s, float))
            p = g.parent.get(i)
            while p is not None and p not in self.indices:
                p = g.parent.get(p)
            if p is not None:
                self.parent[i] = p
        self.order = _topological(self.parent, joints)
        self.node_local = {i: (self.rest_t[i], self.rest_q[i], self.rest_s[i]) for i in joints}
        self.bind_pose = bool(g.j.get("skins"))
        if self.bind_pose:
            try:
                self.rest_world = g.skin_bind_world(0)
            except Exception:                    # noqa: BLE001 - fall back to node rests
                self.bind_pose = False
        if not self.bind_pose:
            self.rest_world = RM.rest_worlds(
                {i: (self.rest_t[i], self.rest_q[i], self.rest_s[i]) for i in joints},
                self.parent, self.order)


def _cached_rest_rig(path):
    key = os.path.abspath(path)
    if key not in _RIG_CACHE:
        try:
            _RIG_CACHE[key] = FbxRig(path, borrow=False)
        except (SystemExit, ValueError, OSError):
            _RIG_CACHE[key] = None
    return _RIG_CACHE[key]


def load_rig(path, rest_path=None):
    if path.lower().endswith((".gltf", ".glb")):
        return GltfRig(path)
    return FbxRig(path, rest_path=rest_path)


# --------------------------------------------------------------------- glTF write
class GltfOut:
    def __init__(self):
        self.nodes = []
        self.node_of = {}
        self.roots = []
        self.bind = {}
        self.animations = []
        self.bin = bytearray()
        self.views = []
        self.accessors = []

    def build_nodes(self, rig):
        written = {}
        for i in rig.order:
            t, q, s = rig.node_local[i]
            written[i] = (rv(t), rq(q), rv(s))
            self.node_of[i] = len(self.nodes)
            self.nodes.append({"name": rig.names[i], "translation": written[i][0],
                               "rotation": written[i][1], "scale": written[i][2]})
        for i in rig.order:
            p = rig.parent.get(i)
            if p is not None and p in self.node_of:
                self.nodes[self.node_of[p]].setdefault("children", []).append(self.node_of[i])
            else:
                self.roots.append(self.node_of[i])
        # Bind pose from the values as written, not the unrounded rig: the skin's inverse
        # bind matrices and the node rest are read back independently, so they have to
        # describe the same pose in the file.
        memo = {}

        def world(i):
            if i in memo:
                return memo[i]
            M = trs(*written[i])
            p = rig.parent.get(i)
            M = world(p) @ M if p in written else M
            memo[i] = M
            return M

        for i in rig.order:
            self.bind[i] = world(i)

    def _accessor(self, rows, typ):
        data = np.asarray(rows, dtype="<f4").tobytes()
        while len(self.bin) % 4:
            self.bin.append(0)
        offset = len(self.bin)
        self.bin.extend(data)
        self.views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data)})
        self.accessors.append({"bufferView": len(self.views) - 1, "componentType": 5126,
                               "count": len(rows), "type": typ})
        return len(self.accessors) - 1

    def add_animation(self, name, channels):
        """channels: [(bone idx, path, times, values)]"""
        samplers, chans = [], []
        for idx, path, times, values in channels:
            if idx not in self.node_of or len(times) == 0:
                continue
            samplers.append({"input": self._accessor(times, "SCALAR"),
                             "output": self._accessor(values, "VEC4" if path == "rotation" else "VEC3"),
                             "interpolation": "LINEAR"})
            chans.append({"sampler": len(samplers) - 1,
                          "target": {"node": self.node_of[idx], "path": path}})
        if chans:
            self.animations.append({"name": name, "channels": chans, "samplers": samplers})

    def write(self, path, skin=True):
        doc = {"asset": {"version": "2.0", "generator": "fbx_translate.py"},
               "scene": 0,
               "scenes": [{"nodes": self.roots}],
               "nodes": self.nodes}
        if skin:
            # Without a skin the importer builds plain objects, not an armature with an
            # action; with one it rebuilds the rig and plays the clip. joint order is the
            # rig's topological order, so the nodes still read back the same way.
            joints = [self.node_of[i] for i in sorted(self.node_of)]
            ibm = [np.linalg.inv(self.bind[i]).T for i in sorted(self.node_of)]
            doc["skins"] = [{"joints": joints,
                             "inverseBindMatrices": self._accessor(
                                 [m.reshape(-1) for m in ibm], "MAT4")}]
            for root in self.roots:
                self.nodes[root]["skin"] = 0
        if self.animations:
            doc["animations"] = self.animations
        if self.bin:
            doc["buffers"] = [{"byteLength": len(self.bin),
                               "uri": "data:application/octet-stream;base64,"
                                      + base64.b64encode(bytes(self.bin)).decode("ascii")}]
            doc["bufferViews"] = self.views
            doc["accessors"] = self.accessors
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(doc, fh, separators=(",", ":"))
        return os.path.getsize(path)


def write_clip(rig, takes, path):
    out = GltfOut()
    out.build_nodes(rig)
    for take in takes:
        take.prepare(rig)
        channels = []
        for b in take.bones():
            times, Ts, Qs, Ss = take.samples[b]
            channels.append((b, "translation", times, Ts))
            channels.append((b, "rotation", times, Qs))
            channels.append((b, "scale", times, Ss))
        out.add_animation(take.name, channels)
    return out.write(path)


# ------------------------------------------------------------------ char -> char
def _ancestors(rig, i):
    """Bones above i, nearest first."""
    out, p = [], rig.parent.get(i)
    while p is not None:
        out.append(p)
        p = rig.parent.get(p)
    return out


def match_bones(src, tgt):
    """[(source bone, target bone)] by joint number, then by the container chain."""
    by_key = {}
    for i in src.order:
        key = BM._name_key(src.names[i])
        if key is not None:
            by_key.setdefault(key, []).append(i)
    pairs, used_src, used_tgt = [], set(), set()
    for t in tgt.order:
        key = BM._name_key(tgt.names[t])
        cands = by_key.get(key) if key is not None else None
        if not cands or len(cands) != 1:
            continue
        s = cands[0]
        if s in used_src:
            continue
        pairs.append((s, t))
        used_src.add(s)
        used_tgt.add(t)
    # The rigs wrap their root joint differently (TopJoint in the character FBX,
    # TransN/XRotN/YRotN on the fighter), so the containers above the first matched
    # joint are paired outermost-first, the same rule bone_map.py uses for a map.
    if pairs:
        s0, t0 = pairs[0]
        sa = [s for s in _ancestors(src, s0)][::-1]
        ta = [t for t in _ancestors(tgt, t0)][::-1]
        for s, t in zip(sa, ta):
            if s in used_src or t in used_tgt:
                continue
            pairs.append((s, t))
            used_src.add(s)
            used_tgt.add(t)
    return pairs


def _depth(rig, i):
    d, p = 0, rig.parent.get(i)
    while p is not None:
        d += 1
        p = rig.parent.get(p)
    return d


def displacement_bones(src, tgt, pairs, take):
    """Target bones that take the source's displacement, not just its rotation.

    Three cases. The root container always follows. A bone the source actually
    translates (Mario's victory pose sways joint 1 by 120 units) follows when it is
    part of the body chain; that is how a jump or a body sway travels. A translated
    limb bone follows only when both rigs give it the same rest offset - the same
    skeleton - because a hand 40 units from the shoulder and one 155 units out cannot
    share a displacement without the arm stretching to breaking point.
    """
    moves = set()
    for (b, prop, _ax), (_ts, vs) in take.keys.items():
        if prop == "T" and len(vs) > 1 and float(max(vs) - min(vs)) > 1e-6:
            moves.add(b)
    out = {t for t in tgt.order if _depth(tgt, t) <= 1}
    for s, t in pairs:
        if s not in moves:
            continue
        same = float(np.linalg.norm(np.asarray(src.rest_t[s], float)
                                    - np.asarray(tgt.rest_t[t], float))) < 1e-3
        if same or _depth(tgt, t) <= 3:
            out.add(t)
    return out


def retarget_take(src, take, tgt, fps=60, scale=1.0, align_mode="none"):
    """Bake one source take onto the target rig; returns [(bone, path, times, values)].

    The displacement is scaled by `scale` (default 1: the Smash rigs are all authored in
    the same game units). Pass the height ratio for a rig that is not. `align_mode`
    "none" (default) moves the motion in the source's own world frame, which is what a
    character from the same game needs; "auto" fits a rotation from the two rest poses
    for a target exported facing a different way, and is a guess (rest poses differ, so
    the fit reads pose differences as orientation).
    """
    take.prepare(src)                    # sample the take against its own rig
    pairs = match_bones(src, tgt)
    if len(pairs) < 3:
        raise SystemExit(f"[fbx] only {len(pairs)} bones of {tgt.name} match {src.name}; "
                         "these rigs do not share a joint numbering or names")
    align = np.eye(3)
    if align_mode == "auto":
        src_pts = np.array([src.rest_world[s][:3, 3] for s, _t in pairs], float)
        tgt_pts = np.array([tgt.rest_world[t][:3, 3] for _s, t in pairs], float)
        align = BM.umeyama_rotation(src_pts, tgt_pts)
    mapping = {t: {"rest_world": src.rest_world[s],
                   "rest_scale": np.asarray(src.rest_s[s], float)}
               for s, t in pairs}
    rest_local = {t: (tgt.rest_t[t], tgt.rest_q[t], tgt.rest_s[t]) for t in tgt.order}
    rest_w = {t: tgt.rest_world[t] for t in tgt.order}
    driven = displacement_bones(src, tgt, pairs, take)

    frames = max(2, int(round(take.duration * fps)) + 1)
    times = np.arange(frames, dtype=float) / fps

    def source_at(t):
        memo = {}
        world = {tgt_i: take.world_at(src, src_i, float(t), memo)
                 for src_i, tgt_i in pairs}
        scales = {tgt_i: take.sample(src, src_i, float(t))[2]
                  for src_i, tgt_i in pairs}
        return world, scales

    # Choose the unmatched-bone policy per bone for the whole clip. A frame-by-frame
    # choice would pop a bone when a parent's scale crosses uniform (cancel) and
    # anisotropic (inherit); the pre-scan takes the worst shear each bone would
    # introduce, so the final bake is either cancel or inherit throughout.
    cancel = set()
    if len(pairs) < len(tgt.order):
        worst = {}
        for t in times:
            src_world, src_scale = source_at(t)
            _, residuals = RM.retarget_frame_rotational(
                rest_w, rest_local, tgt.parent, tgt.order, mapping, src_world, scale,
                align=align, pos_bones=driven, src_scale=src_scale,
                return_residuals=True)
            for b, residual in residuals.items():
                worst[b] = max(worst.get(b, 0.0), residual)
        cancel = {b for b, residual in worst.items()
                  if residual <= RM.UNMATCHED_TOL}

    samples = {t: [] for t in tgt.order}
    prev = {}
    for t in times:
        src_world, src_scale = source_at(t)
        locals_ = RM.retarget_frame_rotational(
            rest_w, rest_local, tgt.parent, tgt.order, mapping, src_world, scale,
            align=align, pos_bones=driven, src_scale=src_scale,
            cancel_bones=cancel)
        for b in tgt.order:
            tr, q, sc = decompose(locals_[b])
            if b in prev and float(np.dot(prev[b], q)) < 0:
                q = -q
            prev[b] = q
            samples[b].append((tr, q, sc))
    channels = []
    for b in tgt.order:
        rows = samples[b]
        channels.append((b, "translation", times, np.array([r[0] for r in rows])))
        channels.append((b, "rotation", times, np.array([r[1] for r in rows])))
        channels.append((b, "scale", times, np.array([r[2] for r in rows])))
    info = dict(pairs=len(pairs), align=align, scale=float(scale), frames=frames)
    return channels, info


def write_retarget(src, tgt, takes, path, fps=60, scale=1.0, align_mode="none"):
    out = GltfOut()
    out.build_nodes(tgt)
    infos = []
    for take in takes:
        channels, info = retarget_take(src, take, tgt, fps=fps, scale=scale,
                                       align_mode=align_mode)
        out.add_animation(take.name, channels)
        infos.append(info)
    return out.write(path), infos


# --------------------------------------------------------------------- .bin bake
def write_smash_map(clip_path, model_path, out_path):
    """A name-matched bone map for a Smash rig: the fighter's joint_07 is the clip's "7".

    bone_map.py has to guess from geometry, and a Smash rig carries an extra root
    (TopJoint) that shifts its numbering guess - Kirby mapped 16/25 joints that way.
    The joint names are exact, so use them when they cover the fighter; leave bone_map.py
    to guess only when the names do not agree.
    """
    try:
        src = GltfRig(clip_path)
        tgt = GltfRig(model_path)
    except (OSError, ValueError):
        return 0
    pairs = match_bones(src, tgt)
    joints = [t for _s, t in pairs if re.fullmatch(r"joint_\d+", tgt.names[t])]
    if len(joints) < 20:
        return 0
    align = np.eye(3)               # the fighter is the same game rig: same world frame
    bones = {}
    for s, t in pairs:
        bones[tgt.names[t]] = {"node": s, "name": src.names[s], "hidden": False,
                               "rest_world": np.asarray(src.rest_world[s], float).tolist()}
    for b in ("TransN", "XRotN", "YRotN"):
        bones.setdefault(b, {"node": None, "name": b, "hidden": True})
    doc = {"source": os.path.basename(clip_path),
           "target": os.path.basename(model_path),
           "scale": 1.0, "align": np.asarray(align, float).tolist(), "bones": bones,
           "unmapped": [f"joint_{n:02d}" for n in range(25)
                        if f"joint_{n:02d}" not in bones]}
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh)
    return len(joints)


def bake_fighter(args, rig, take):
    """Convert one take to a temp glTF, then let prisma_retarget.py write the .bin."""
    if not args.out.lower().endswith(".bin"):
        raise SystemExit(f"[fbx] --fighter writes a game .bin; --out {os.path.basename(args.out)}"
                         " is not one (use --rig for a glTF clip)")
    fighter = os.path.normpath(os.path.abspath(args.fighter))
    blend = os.path.join(fighter, "model.blend")
    if not os.path.isfile(blend):
        raise SystemExit(f"[fbx] {fighter}: no model.blend (point --fighter at an "
                         "ssb64_model export folder)")
    blender = args.blender or os.environ.get("BLENDER") or shutil.which("blender")
    if not blender:
        raise SystemExit("[fbx] no Blender found: put `blender` on PATH or pass "
                         "--blender /path/to/blender (only the .bin/.fbx writer needs it)")
    tmp = tempfile.mkdtemp(prefix="fbx_translate_")
    try:
        clip = os.path.join(tmp, "clip.gltf")
        take.prepare(rig)
        write_clip(rig, [take], clip)
        cmd = [blender, "-b", blend, "--python", os.path.join(HERE, "prisma_retarget.py"),
               "--python-exit-code", "1", "--",
               "--input", clip, "--out", os.path.abspath(args.out),
               "--export-dir", fighter]
        mapped = write_smash_map(clip, os.path.join(fighter, "model.gltf"),
                                 os.path.join(tmp, "map.json"))
        if mapped:
            cmd += ["--map", os.path.join(tmp, "map.json")]
            print(f"[fbx] bone map: {mapped}/25 fighter joints matched by name")
        if args.game_action:
            cmd += ["--target-action", args.game_action]
        else:
            cmd += ["--flags", args.flags]
        if args.loop:
            cmd += ["--loop"]
        if args.fbx_out:
            os.makedirs(os.path.dirname(os.path.abspath(args.fbx_out)), exist_ok=True)
            cmd += ["--fbx", os.path.abspath(args.fbx_out)]
        print(f"[fbx] baking {os.path.basename(args.input)} ({take.name}) -> {args.out}")
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True)
        except FileNotFoundError:
            raise SystemExit(f"[fbx] cannot run Blender at {blender!r}: no such file")
        for line in (proc.stdout or "").splitlines():
            if any(k in line for k in ("[retarget]", "Error", "Traceback", "WARNING",
                                       "SystemExit", "Exception")):
                print("  " + line)
        if proc.returncode:
            for line in (proc.stderr or "").splitlines()[-12:]:
                print("  " + line)
            raise SystemExit(f"[fbx] Blender exited {proc.returncode}; no .bin written")
        if not os.path.isfile(args.out):
            raise SystemExit(f"[fbx] Blender finished but {args.out} was not written")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    return os.path.getsize(args.out)


# --------------------------------------------------------------------------- CLI
def print_list(rig, args):
    kind = "ASCII" if rig.kind == "ascii" else "binary"
    print(f"[fbx] {rig.name}: {kind} FBX {FP._version(rig.root, rig.version)}, "
          f"{len(rig.names)} bones, bind pose {'yes' if rig.bind_pose else 'no'}")
    roots = [rig.names[i] for i in rig.order if rig.parent.get(i) is None]
    print(f"[fbx]   roots: {', '.join(roots)}")
    if rig.rest_source:
        print(f"[fbx]   rest: borrowed from {os.path.basename(rig.rest_source)}")
    print(f"[fbx]   bones: {', '.join(rig.names)}")
    if not rig.takes:
        print("[fbx]   takes: none (rest/model file)")
    for name, take in rig.takes.items():
        bones = take.bones()
        nkeys = max((len(ts) for ts, _v in take.keys.values()), default=0)
        print(f"[fbx]   take {name!r}: {take.duration:.3f}s, {len(bones)} animated bones, "
              f"up to {nkeys} keys each")
        print(f"[fbx]     animated: {', '.join(rig.names[b] for b in bones)}")
    if args.rig:
        tgt = load_rig(args.rig)
        pairs = match_bones(rig, tgt)
        print(f"[fbx] onto {tgt.name}: {len(pairs)}/{len(tgt.names)} target bones matched")
        if pairs:
            missed = [tgt.names[t] for t in tgt.order if t not in {p[1] for p in pairs}]
            if missed:
                print(f"[fbx]   left at rest: {', '.join(missed)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--input", required=True, help="source .fbx (ASCII 6.x/7.x or binary 7.x)")
    ap.add_argument("--out", help="output .gltf clip, or .bin with --fighter")
    ap.add_argument("--rig", help="target character rig (.fbx or .gltf): character -> character")
    ap.add_argument("--fighter", help="ssb64_model export folder (model.blend/model.gltf)")
    ap.add_argument("--fbx-out", help="with --fighter: also bake the fighter .fbx here")
    ap.add_argument("--take", help="animation take name (default: every take, or the first "
                                   "when baking one .bin)")
    ap.add_argument("--rest", help="character model .fbx holding the rest pose, for an "
                                   "animation file exported with every bone at zero "
                                   "(default: the model file beside it)")
    ap.add_argument("--fps", type=int, default=60, help="frame rate for a retargeted clip")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="scale of the root displacement for character -> character "
                         "(default 1: the Smash rigs share the game's units; pass the "
                         "height ratio for a rig authored in different units)")
    ap.add_argument("--align", choices=("none", "auto"), default="none",
                    help="world frame for a character -> character transfer: none "
                         "(default) keeps the source's own axes, which is right for two "
                         "characters from the same game; auto fits a rotation from the "
                         "two rest poses for a target exported facing another way "
                         "(a guess: the rest poses themselves differ)")
    ap.add_argument("--flags", default="0x00000000", help="motion flags for the .bin")
    ap.add_argument("--game-action", help="take the .bin flags/loop from this game action")
    ap.add_argument("--loop", action="store_true", help="mark the .bin as looping")
    ap.add_argument("--blender", help="Blender executable (default: $BLENDER or PATH)")
    ap.add_argument("--list", action="store_true", help="describe the file and exit")
    args = ap.parse_args()
    for flag, path in (("--input", args.input), ("--rest", args.rest),
                       ("--rig", args.rig)):
        if path and not os.path.isfile(path):
            raise SystemExit(f"[fbx] {flag}: no such file: {path}")

    if not args.input.lower().endswith(".fbx"):
        raise SystemExit(f"[fbx] --input must be an FBX file: {args.input}")

    rig = FbxRig(args.input, rest_path=args.rest)
    if rig.rest_borrowed:
        print(f"[fbx] {rig.name}: no rest pose in the file; bind borrowed from "
              f"{os.path.basename(rig.rest_source)}")
    if args.list:
        print_list(rig, args)
        return 0
    if args.rig and args.fighter:
        raise SystemExit("[fbx] pick one target: --rig (a rig) or --fighter (the game's .bin)")
    if not args.out:
        raise SystemExit("[fbx] --out is required (or --list to only describe the file)")

    if args.take:
        takes = [rig.take(args.take)]
    elif args.fighter:
        takes = [rig.take(None)]
        if len(rig.takes) > 1:
            print(f"[fbx] {len(rig.takes)} takes, baking the first ({takes[0].name!r}); "
                  "pass --take to choose")
    else:
        takes = list(rig.takes.values())

    if args.fighter:
        size = bake_fighter(args, rig, takes[0])
        print(f"[fbx] wrote {args.out}: {size} bytes")
        return 0

    if not args.out.lower().endswith(".gltf"):
        raise SystemExit("[fbx] --out must be .gltf (Blender and bone_map.py read glTF; "
                         "the .glb container is not written)")
    if not takes:
        raise SystemExit(f"[fbx] {rig.name}: nothing to translate (no animation takes)")

    if args.rig:
        tgt = load_rig(args.rig)
        size, infos = write_retarget(rig, tgt, takes, args.out, fps=args.fps,
                                     scale=args.scale, align_mode=args.align)
        info = infos[0]
        print(f"[fbx] {len(takes)} take(s) -> {os.path.basename(args.out)}: {size} bytes, "
              f"{info['frames']} frames @ {args.fps}fps")
        print(f"[fbx] {info['pairs']} bones matched {rig.name} -> {tgt.name}, "
              f"scale {info['scale']:.4f}, align {args.align}")
        return 0

    size = write_clip(rig, takes, args.out)
    print(f"[fbx] {len(takes)} take(s) -> {os.path.basename(args.out)}: {size} bytes, "
          f"{len(rig.names)} bones")
    for take in takes:
        print(f"[fbx]   {take.name!r}: {take.duration:.3f}s, {len(take.bones())} animated bones")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
