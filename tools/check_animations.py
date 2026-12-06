#!/usr/bin/env python3
"""Translate every committed Smash Bros animation and check the result moves.

Run from the repo root:

    python tools/check_animations.py

The committed rigs are ASCII FBX 6.1 whose animation files carry an all-zero rest
pose, so a translator bug can hand back a clip that still loads but is frozen (every
joint at rest), twisted (the pose in the wrong world frame) or collapsed (a zeroed
rest pose, which no amount of animation hides). This translates every animation in
"smash bros rigs and models", reads the glTF back, and checks:

  * the rest pose is the rig's bind pose, borrowed from the model the animation
    names: joints agree with the rig to 0.02 units and 0.01 degrees, the skin's
    inverse bind matrices agree with the node rest, and the pose is not collapsed;
  * the clip moves: some joint travels at least 0.5% of the rig's size and some
    joint turns at least 2 degrees;
  * the clip's world pose at every source key agrees with the FBX take it came from
    (1e-3 relative), which is what a frozen or twisted clip fails.

Every animation is then retargeted onto character rigs at 60 fps (Kirby, Link and
Samus by default), and each written clip is checked at every baked frame: its rest
pose is the target's bind pose; it moves; every bone that does not carry
displacement keeps its rest length (1e-4 relative); the matched local rotation chain
matches the source's world rotation deltas (0.05 degrees, so a wrong --align frame or
a one-frame flip shows up); a matched bone keeps the source's three local scale
channels, compared as diag(animated / rest) (1%, so dropping the scale animation,
flattening one axis, or collapsing all three to one uniform factor is caught).
"Full 3x3" is settled as exactly this local matrix: glTF local TRS has no shear, so a
world-space 3x3 deformation cannot be represented across differently oriented rigs
and is not what the retarget claims. A startup self-test feeds the matched
comparison one honest and two broken transfers, and the unmatched comparison an
exact cancellation, an inheritance that should have cancelled, a shear-only
inheritance, a partial cancellation, a uniform 45-degree case, a rotated-parent
case, a fit inside the shear budget and a one-frame cancel/inherit pop; it fails
unless every branch is classified correctly. Two synthetic uniform/anisotropic/
uniform clips are also driven through retarget_take(): a parent squash over the fit
budget makes an unmatched 45-degree child inherit every frame, and a parent whose
anisotropy leaves 0.82% shear (inside the 1% budget) makes it cancel every frame.
Both prove end to end that the child keeps one branch and never pops across the
uniform crossing. An unmatched bone
keeps its rest local rotation every frame (0.01 degrees).
An unmatched bone cancels a matched ancestor's animated scale with a diagonal local
scale when the fit's residual is within a 1% budget (uniform growth, aligned axes,
or a small residual); the checker allows its world growth up to 2%, since a local
fit residual is slightly amplified in world growth.
Above the budget the bone keeps its rest local scale and inherits, which the checker
accepts and reports separately: glTF's local TRS cannot store the shear the closest
fit would need. The choice is made per bone for the whole clip, so a parent scale
crossing uniform cannot pop the bone between cancel and inherit. The driven root
chain carries the source's displacement (0.01 units). The root chain (and, with identical
geometry, a joint the source itself translates) is allowed to change length: that
is the body's travel, not a stretched limb.

By default every animation is retargeted onto Kirby, Link and Samus - three
skeletons of different size and bone count, which is what caught the last stretched
limbs. --all retargets onto all 12 character rigs (132 pairs, about ten minutes on a
small machine); --targets picks other rigs, and --fps 30 halves the baking time while
checking the same properties. Exits 1 on any failure.
"""
import argparse
import glob
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import fbx_translate as FT            # noqa: E402
import retarget_math as RM            # noqa: E402
from prisma_gltf import Gltf          # noqa: E402

MIN_TRAVEL = 0.005                    # of the rig's bounding-box diagonal
MIN_ROTATION = 2.0                    # degrees anywhere in the clip
MIN_REST_SPAN = 1.0                   # game units; the smallest rig here spans 222
MAX_IBM = 1e-4                        # inverse bind matrix vs node rest
MAX_BIND_ROT = 0.01                   # rest rotation vs the rig, in degrees
MAX_SCALE = 0.01                      # local scale: matched vs source, unmatched vs rest
MAX_UNMATCHED = 0.02                  # world-growth bound for a canceled unmatched bone
MAX_UNMATCHED_ROT = 0.01              # degrees; unmatched bones keep their local rotation

FOLDER = os.path.join(HERE, "..", "smash bros rigs and models")
MODEL_MARK = " Character Hi Res"
DEFAULT_TARGETS = ("Kirby", "Link", "Samus")
ANIMATION_HINTS = ("win.fbx", "css.fbx", "idle")


def _angle(a, b):
    """Angle in degrees between two rotation matrices."""
    c = (float(np.trace(np.asarray(a) @ np.asarray(b).T)) - 1.0) / 2.0
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def _worlds(g, joints, t=None):
    """{node: world matrix} for `joints`; t=None gives the node rest pose."""
    memo = {}

    def world(i):
        if i in memo:
            return memo[i]
        if t is None:
            tr, q, s = g.rest_local(i)
        else:
            tr, q, s = g.local_at(i, float(t))
        M = RM.compose(tr, q, s)
        p = g.parent.get(i)
        M = world(p) @ M if p is not None else M
        memo[i] = M
        return M

    return {i: world(i) for i in joints}


def _rotations(g, joints, t=None):
    """{node: world rotation} composed from local rotations only, without scale."""
    memo = {}

    def rot(i):
        if i in memo:
            return memo[i]
        q = g.rest_local(i)[1] if t is None else g.local_at(i, float(t))[1]
        R = RM.quat_to_mat(np.asarray(q, float))
        p = g.parent.get(i)
        R = rot(p) @ R if p is not None else R
        memo[i] = R
        return R

    return {i: rot(i) for i in joints}


def _trail(base, W):
    """Travel and turn since the base frame; the first frame becomes the base."""
    travel = rotation = 0.0
    for i, M in W.items():
        if i not in base:
            base[i] = (M[:3, 3].copy(), RM.rotation_of(M[:3, :3]))
            continue
        p0, r0 = base[i]
        travel = max(travel, float(np.linalg.norm(M[:3, 3] - p0)))
        rotation = max(rotation, _angle(RM.rotation_of(M[:3, :3]), r0))
    return travel, rotation


def _frozen(travel, rotation, size):
    """Problems for a clip that does not move."""
    problems = []
    if travel < MIN_TRAVEL * size:
        problems.append(f"frozen: largest joint travel {travel:.3g} of {size:.3g} "
                        f"(< {MIN_TRAVEL:.1%})")
    if rotation < MIN_ROTATION:
        problems.append(f"frozen: largest joint rotation {rotation:.2g} degrees "
                        f"(< {MIN_ROTATION:g})")
    return problems


def _rig_size(rig):
    pts = np.array([np.asarray(rig.rest_world[b])[:3, 3] for b in rig.order])
    return float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0))) or 1.0


def _depth(rig, b):
    d, p = 0, rig.parent.get(b)
    while p is not None:
        d += 1
        p = rig.parent.get(p)
    return d


def _clip_joints(g, rig):
    """The clip's skin joints, mapped onto the rig; returns (joints, problem)."""
    joints = (g.j.get("skins") or [{}])[0].get("joints") or []
    if not joints:
        return None, "no skin in the clip"
    if (len(joints) != len(rig.names)
            or sorted(g.names[i] for i in joints) != sorted(rig.names)):
        return None, f"clip joints do not match the rig ({len(joints)} vs {len(rig.names)})"
    return joints, None


def check_rest(g, joints, rig, tolerance, rest=None):
    """Compare the clip's rest pose and skin bind to the rig; (problems, metrics)."""
    rest = _worlds(g, joints) if rest is None else rest
    pts = np.array([rest[i][:3, 3] for i in joints])
    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    problems = []
    if span < MIN_REST_SPAN:
        problems.append(f"rest pose is collapsed: span {span:.3g} units "
                        f"(< {MIN_REST_SPAN:g})")

    by_name = {rig.names[b]: b for b in rig.order}
    worst, worst_rot = (0.0, ""), (0.0, "")
    for i in joints:
        b = by_name.get(g.names[i])
        if b is None:
            continue
        target = np.asarray(rig.rest_world[b], float)
        d = float(np.linalg.norm(rest[i][:3, 3] - target[:3, 3]))
        if d > worst[0]:
            worst = (d, g.names[i])
        a = _angle(RM.rotation_of(rest[i][:3, :3]),
                   RM.rotation_of(target[:3, :3]))
        if a > worst_rot[0]:
            worst_rot = (a, g.names[i])
    if worst[0] > tolerance:
        problems.append(f"rest pose differs from the rig by {worst[0]:.3g} units "
                        f"at joint {worst[1]} (limit {tolerance:g})")
    if worst_rot[0] > MAX_BIND_ROT:
        problems.append(f"rest pose is rotated {worst_rot[0]:.3g} degrees from the "
                        f"rig at joint {worst_rot[1]} (limit {MAX_BIND_ROT:g})")

    if g.j.get("skins"):
        bind = g.skin_bind_world(0)
        bad = (0.0, "")
        for i in joints:
            M = bind.get(i)
            if M is None:
                continue
            d = float(np.abs(M - rest[i]).max() / (1.0 + np.abs(rest[i]).max()))
            if d > bad[0]:
                bad = (d, g.names[i])
        if bad[0] > MAX_IBM:
            problems.append(f"inverse bind matrices disagree with the node rest "
                            f"by {bad[0]:.2g} at joint {bad[1]}")
    return problems, dict(span=span, rest=worst[0], bind_rot=worst_rot[0])


def _rest_name_problem(rig):
    """A borrowed bind pose must come from the model the animation names."""
    source = getattr(rig, "rest_source", None)
    if not getattr(rig, "rest_borrowed", False) or not source:
        return None
    if not os.path.isfile(source):
        return None                      # the first-frame fallback, already warned
    words = [w for w in FT._words(os.path.splitext(rig.name)[0])
             if w not in FT.GENERIC_WORDS]
    model = os.path.basename(source).lower()
    if words and not any(w in model for w in words):
        return (f"rest pose was borrowed from {os.path.basename(source)}, which "
                f"does not match {rig.name}")
    return None


def check_clip(rig, take, path, args):
    """Translate one take, read it back, and return (metrics, problems)."""
    try:
        FT.write_clip(rig, [take], path)
        g = Gltf(path)
    except (OSError, ValueError, SystemExit) as exc:
        return None, [f"could not write or read the clip: {exc}"]
    if not g.j.get("animations"):
        return None, ["the clip has no animation"]
    joints, problem = _clip_joints(g, rig)
    if problem:
        return None, [problem]
    take.prepare(rig)
    if not len(take.times):
        return None, ["the take has no keys"]
    if abs(g.duration() - take.duration) > 0.05:
        return None, [f"clip runs {g.duration():.3f}s, the take {take.duration:.3f}s"]

    rest_problems, rest_info = check_rest(g, joints, rig, args.bind)
    name_problem = _rest_name_problem(rig)
    if name_problem:
        rest_problems.append(name_problem)
    by_name = {rig.names[b]: b for b in rig.order}
    base, source = {}, {}
    worst = (0.0, "")
    travel = rotation = 0.0
    for t in take.times:                  # every key the take has
        W = _worlds(g, joints, float(t))
        source.clear()
        for i in joints:
            b = by_name.get(g.names[i])
            if b is None:
                continue
            Ws = take.world_at(rig, b, float(t), source)
            diff = float(np.abs(W[i] - Ws).max() / (1.0 + np.abs(Ws).max()))
            if diff > worst[0]:
                worst = (diff, g.names[i])
        moved, turned = _trail(base, W)
        travel, rotation = max(travel, moved), max(rotation, turned)

    size = _rig_size(rig)
    problems = list(rest_problems) + _frozen(travel, rotation, size)
    if worst[0] > args.pose:
        problems.append(f"pose differs from the source take by {worst[0]:.2g} "
                        f"at joint {worst[1]} (limit {args.pose:g})")
    metrics = dict(duration=take.duration, keys=len(take.times), joints=len(joints),
                   travel=travel, size=size, rotation=rotation, pose=worst[0],
                   span=rest_info["span"], rest=rest_info["rest"])
    return metrics, problems


def _expected_driven(src, tgt, pairs, take):
    """The displacement policy this check expects, derived without the tool.

    The root chain always follows, and a joint the source actually translates
    follows when the two rigs give it the same rest offset (identical builds) or
    it is part of the body chain. Anything else must keep its bone length.
    """
    moving = set()
    for (b, prop, _ax), (_times, values) in take.keys.items():
        if prop == "T" and len(values) > 1 and float(max(values) - min(values)) > 1e-6:
            moving.add(b)
    out = {t for t in tgt.order if _depth(tgt, t) <= 1}
    for s, t in pairs:
        if s not in moving:
            continue
        same = float(np.linalg.norm(np.asarray(src.rest_t[s], float)
                                    - np.asarray(tgt.rest_t[t], float))) < 1e-3
        if same or _depth(tgt, t) <= 3:
            out.add(t)
    return out


def _local_scale(local, rest):
    """A bone's three local scale channels relative to rest, as a diagonal matrix."""
    local = np.asarray(local, float)
    rest = np.asarray(rest, float)
    return np.diag(np.divide(local, rest, out=np.ones(3),
                             where=np.abs(rest) > 1e-12))


def _scale_deviation(src_s, src_rest_s, tgt_s, tgt_rest_s):
    """Largest difference between two bones' local three-axis scale ratios.

    This is the full comparison behind "full 3x3": diag(animated / rest) on the
    source against the same on the retarget. It is deliberately local, because a
    world 3x3 with shear is not representable in glTF TRS.
    """
    src_scale = _local_scale(src_s, src_rest_s)
    tgt_scale = _local_scale(tgt_s, tgt_rest_s)
    return float(np.abs(tgt_scale - src_scale).max()
                 / max(1.0, float(np.abs(src_scale).max())))


def _scale_problem(dev, joint):
    """The failure message for a local-scale mismatch, or None when it passes."""
    if dev <= MAX_SCALE:
        return None
    return (f"local scale channels differ from the source by {dev:.3g} "
            f"at joint {joint} (limit {MAX_SCALE:g})")


def _unmatched_scale_deviation(local, rest):
    """Largest change of a bone's own local scale from its rest scale."""
    return float(np.abs(_local_scale(local, rest) - np.eye(3)).max())


def _unmatched_measure(world, world_rest, parent_world, rotation_delta,
                       local_rot, local_scale, rest_scale):
    """(world growth, local scale change, shear) for one unmatched bone frame.

    `world` and `world_rest` are the bone's actual and rest world 3x3s,
    `parent_world` its parent's, `rotation_delta` the parent's animated rotation
    relative to its rest (`R_parent @ R_parent_rest.T`), and `local_rot` the bone's
    rest local rotation. The last value is the relative shear a diagonal local
    cancellation would leave; it is the quantity the whole-clip policy budgets.
    """
    target = rotation_delta @ world_rest
    B = parent_world @ local_rot
    den = np.sum(B * B, axis=0)
    fit_scale = np.sum(B * target, axis=0) / np.where(den > 1e-12, den, 1.0)
    fit = B @ np.diag(fit_scale)
    residual = float(np.linalg.norm(fit - target)
                     / max(float(np.linalg.norm(target)), 1e-12))
    if not np.all(fit_scale > 0.0):
        residual = float("inf")
    world_dev = float(np.abs(np.linalg.svd(
        world @ np.linalg.inv(world_rest), compute_uv=False) - 1.0).max())
    local_dev = _unmatched_scale_deviation(local_scale, rest_scale)
    return world_dev, local_dev, residual


def _unmatched_branch(rows):
    """(branch, policy deviation, inherited stretch) for one unmatched bone.

    `rows` holds (world growth, local scale change, shear) for every baked frame.
    The retarget chooses cancel or inherit per bone for the whole clip, so the
    check does too: cancel only if every frame's shear is within the budget, which
    is also what keeps a scale crossing uniform from popping the bone.
    """
    max_residual = max(row[2] for row in rows)
    if max_residual <= RM.UNMATCHED_TOL:
        return "cancel", max(row[0] for row in rows), 0.0
    return "inherit", max(row[1] for row in rows), max(row[0] for row in rows)


def _selftest_scale():
    """The checker's matched scale comparison must reject flattened and uniform scale."""
    src_rest = np.array([2.0, 1.0, 4.0])       # non-uniform, so ratios matter
    src_local = np.array([3.0, 0.5, 5.0])      # ratios [1.5, 0.5, 1.25]
    honest = _scale_deviation(src_local, src_rest, src_local, src_rest)

    flat = src_local.copy()
    flat[1] = src_rest[1]                      # drop the y-axis animation
    flat_dev = _scale_deviation(src_local, src_rest, flat, src_rest)

    uniform = src_rest * float(np.mean(src_local / src_rest))  # one constant ratio
    uniform_dev = _scale_deviation(src_local, src_rest, uniform, src_rest)

    problems = []
    if _scale_problem(honest, "selftest") is not None:
        problems.append("the scale check rejects an identical transfer")
    if _scale_problem(flat_dev, "selftest") is None:
        problems.append("the scale check accepts a flattened y axis")
    if _scale_problem(uniform_dev, "selftest") is None:
        problems.append("the scale check accepts one uniform factor")
    return problems, honest, flat_dev, uniform_dev


def _selftest_unmatched():
    """The unmatched policy must choose one branch per bone and reject the wrong one."""
    parent_rest = np.diag([2.0, 2.0, 2.0])
    parent = np.diag([3.0, 1.0, 2.0])
    rest = np.ones(3)
    R0 = np.eye(3)
    R45 = RM.quat_to_mat(np.array([0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)]))

    def bone_rest(rot):
        return parent_rest @ rot @ np.diag(rest)

    def fit(parent_m, rot):
        B = parent_m @ rot
        target = bone_rest(rot)
        den = np.sum(B * B, axis=0)
        return np.sum(B * target, axis=0) / den

    def rows_for(parent_m, rot, local, rotation_delta=None):
        rd = np.eye(3) if rotation_delta is None else rotation_delta
        world = parent_m @ rot @ np.diag(local)
        return [_unmatched_measure(world, bone_rest(rot), parent_m, rd, rot, local, rest)]

    s0 = fit(parent, R0)
    s45 = fit(parent, R45)
    exact = _unmatched_branch(rows_for(parent, R0, s0))
    replaced = _unmatched_branch(rows_for(parent, R0, rest))
    inherited = _unmatched_branch(rows_for(parent, R45, rest))
    partial = _unmatched_branch(rows_for(parent, R45, s45))
    uniform_parent = np.diag([3.0, 3.0, 3.0])
    uniform = _unmatched_branch(rows_for(uniform_parent, R45, fit(uniform_parent, R45)))
    rotated = _unmatched_branch(rows_for(R45 @ parent, R0, s0, rotation_delta=R45))
    # Inside the 1% fit budget: 0.9% fit amplifies to 1.0% world growth.
    inside_budget = _unmatched_branch([(0.010, 0.010, 0.009)])
    # Over the fit budget, this 1.9% fit would be a 2.3% world change: the policy
    # must inherit. A 2% fit budget would cancel it and then fail the 2% world
    # bound, which is the threshold mismatch this case guards against.
    over_budget = _unmatched_branch([(0.023, 0.0, 0.019)])
    # A frame that could cancel followed by one that cannot: the per-frame policy
    # used to pop the bone; the whole-clip choice must inherit and the check fail.
    popped = _unmatched_branch([(0.0, 0.0, 0.0), (0.5, 0.4, 0.365)])

    problems = []
    if exact[0] != "cancel" or exact[1] > MAX_UNMATCHED:
        problems.append("the unmatched check rejects an exact cancellation")
    if replaced[0] != "cancel" or replaced[1] <= MAX_UNMATCHED:
        problems.append("the unmatched check accepts inheritance where cancellation is exact")
    if inherited[0] != "inherit" or inherited[1] > MAX_UNMATCHED:
        problems.append("the unmatched check rejects a shear-only inheritance")
    if partial[0] != "inherit" or partial[1] <= MAX_UNMATCHED:
        problems.append("the unmatched check accepts a partial cancellation")
    if uniform[0] != "cancel" or uniform[1] > MAX_UNMATCHED:
        problems.append("the unmatched check rejects a uniform 45-degree cancellation")
    if rotated[0] != "cancel" or rotated[1] > MAX_UNMATCHED:
        problems.append("the unmatched check rejects a rotated-parent cancellation")
    if inside_budget[0] != "cancel" or inside_budget[1] > MAX_UNMATCHED:
        problems.append("the unmatched check rejects a fit inside the budget")
    if over_budget[0] != "inherit" or over_budget[1] > MAX_UNMATCHED:
        problems.append("the unmatched check cancels a fit over the budget")
    if popped[0] != "inherit" or popped[1] <= MAX_UNMATCHED:
        problems.append("the unmatched check accepts a one-frame cancel/inherit pop")

    # The checker deliberately reimplements the fit; make sure that copy still
    # agrees with retarget_math on identical inputs, so the two cannot drift.
    rm_fit, rm_residual = RM._local_cancel_scale(
        parent, np.eye(3), bone_rest(R45)[:3, :3], R45)
    _chk_world, _chk_local, chk_residual = rows_for(parent, R45, s45)[0]
    if (not np.allclose(s45, rm_fit, atol=1e-12)
            or abs(chk_residual - rm_residual) > 1e-12):
        problems.append("the checker's shear fit disagrees with retarget_math")
    return (problems, exact[1], replaced[1], inherited[1], inherited[2], partial[1],
            uniform[1], rotated[1], inside_budget[1], over_budget[2], popped[1])


def _synthetic_rig(name, count, q3=None):
    """A chain of `count` bones two units apart along x, for the retarget self-tests.

    joint_3 carries q3 as its rest rotation when given, so an unmatched child can be
    placed off its parent's axes without touching the rest pose anywhere else.
    """
    ident = np.array([0.0, 0.0, 0.0, 1.0])

    class Rig:
        pass

    r = Rig()
    r.name = name
    r.names = [f"joint_{i}" for i in range(count)]
    r.order = list(range(count))
    r.parent = {i: i - 1 for i in range(1, count)}
    r.rest_t = {i: (np.zeros(3) if i == 0 else np.array([2.0, 0.0, 0.0]))
                for i in range(count)}
    r.rest_q = {i: ident.copy() for i in range(count)}
    if q3 is not None:
        r.rest_q[3] = q3
    r.rest_s = {i: np.ones(3) for i in range(count)}
    r.rest_euler = {i: np.zeros(3) for i in range(count)}
    r.rotation_order = {i: 0 for i in range(count)}
    r.rest_world = RM.rest_worlds(
        {i: (r.rest_t[i], r.rest_q[i], r.rest_s[i]) for i in range(count)},
        r.parent, r.order)
    return r


def _take_channel(channels, bone, path):
    """(times, values) for one retarget_take() channel; fail loudly if absent."""
    for b, prop, times, values in channels:
        if b == bone and prop == path:
            return np.asarray(times, float), np.asarray(values, float)
    raise AssertionError(f"no {path} channel for joint_{bone}")


def _selftest_retarget_inherit():
    """End-to-end: a parent scale crossing uniform must not pop an unmatched bone.

    The synthetic source animates its matched joint_2 local scale
    [2,2,2] -> [3,1,2] -> [2,2,2]. The target adds an unmatched joint_3, a 45-degree
    child of joint_2. At the uniform ends a diagonal cancellation is exact; at the
    anisotropic middle the closest fit leaves 36.5% shear, so a per-frame policy
    would cancel at the ends and inherit in the middle (a visible pop). retarget_take
    must choose one branch for the clip; the worst residual is over the 1% budget,
    so joint_3 keeps its rest local scale and rotation on every frame.
    """
    q45 = np.array([0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)])
    src = _synthetic_rig("Synthetic Source", 3)
    tgt = _synthetic_rig("Synthetic Target", 4, q45)
    key_times = np.array([0.0, 0.5, 1.0])
    keys = {}
    for axis, values in ((0, [2.0, 3.0, 2.0]),
                         (1, [2.0, 1.0, 2.0]),
                         (2, [2.0, 2.0, 2.0])):
        keys[(2, "S", axis)] = (key_times, np.array(values, float))
    fps = 30
    try:
        channels, info = FT.retarget_take(src, FT.Take("scale-crossing", keys, 1.0),
                                          tgt, fps=fps)
    except (SystemExit, Exception) as exc:         # noqa: BLE001 - report, not crash
        return [f"retarget_take failed: {exc}"], 0.0, 0.0

    try:
        _, parent_s = _take_channel(channels, 2, "scale")
        _, child_s = _take_channel(channels, 3, "scale")
        _, child_q = _take_channel(channels, 3, "rotation")
    except AssertionError as exc:
        return [str(exc)], 0.0, 0.0
    if any(len(values) != fps + 1 for values in (parent_s, child_s, child_q)):
        return [f"the synthetic clip did not bake {fps + 1} frames"], 0.0, 0.0
    parent_span = float(np.ptp(parent_s, axis=0).max())
    child_span = float(np.ptp(child_s, axis=0).max())
    problems = []
    if info["pairs"] != 3:
        problems.append(f"the synthetic clip matched {info['pairs']} of 3 source joints")
    if parent_span < 0.5:
        problems.append("the synthetic parent scale did not cross uniform")
    mid = fps // 2
    if (not np.allclose(parent_s[0], [2.0, 2.0, 2.0], atol=1e-9)
            or not np.allclose(parent_s[mid], [3.0, 1.0, 2.0], atol=1e-9)
            or not np.allclose(parent_s[-1], [2.0, 2.0, 2.0], atol=1e-9)):
        problems.append("the synthetic parent scale did not follow the clip")
    if child_span > 1e-9 or not np.allclose(child_s, np.ones(3), atol=1e-9):
        problems.append("the unmatched child changed scale across the crossing (a pop)")
    turns = [_angle(RM.quat_to_mat(q), RM.quat_to_mat(q45)) for q in child_q]
    if max(turns) > 1e-6:
        problems.append("the unmatched child changed rotation across the crossing")
    return problems, parent_span, child_span


def _selftest_retarget_cancel():
    """End-to-end: a fit inside the budget must cancel through a uniform crossing.

    Same rigs as _selftest_retarget_inherit(), but the parent's middle key varies by
    only 1% per axis ([2.02, 1.98, 2.0]), leaving the 45-degree child 0.82% shear in
    its closest diagonal fit, inside UNMATCHED_TOL. Cancelling only exact fits, frame
    by frame, would cancel at the uniform ends (0.5 local scale) and inherit in the
    middle (1.0): a 0.5 pop. With every frame inside the budget a per-frame choice
    would cancel here too, so this clip proves the budget is really used and the bake
    follows the fit on every frame without a branch flip;
    _selftest_retarget_inherit() is what distinguishes the whole-clip pre-scan.
    """
    q45 = np.array([0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)])
    middle = [2.02, 1.98, 2.0]
    src = _synthetic_rig("Synthetic Source", 3)
    tgt = _synthetic_rig("Synthetic Target", 4, q45)
    key_times = np.array([0.0, 0.5, 1.0])
    keys = {}
    for axis, values in ((0, [2.0, middle[0], 2.0]),
                         (1, [2.0, middle[1], 2.0]),
                         (2, [2.0, middle[2], 2.0])):
        keys[(2, "S", axis)] = (key_times, np.array(values, float))
    fps = 30
    try:
        channels, info = FT.retarget_take(src, FT.Take("scale-budget", keys, 1.0),
                                          tgt, fps=fps)
    except (SystemExit, Exception) as exc:         # noqa: BLE001 - report, not crash
        return [f"retarget_take failed: {exc}"], 0.0, 0.0, 0.0

    try:
        _, parent_s = _take_channel(channels, 2, "scale")
        _, parent_q = _take_channel(channels, 2, "rotation")
        _, child_s = _take_channel(channels, 3, "scale")
        _, child_q = _take_channel(channels, 3, "rotation")
    except AssertionError as exc:
        return [str(exc)], 0.0, 0.0, 0.0
    if any(len(values) != fps + 1
           for values in (parent_s, parent_q, child_s, child_q)):
        return [f"the synthetic clip did not bake {fps + 1} frames"], 0.0, 0.0, 0.0

    # The fit the retarget had to cancel, in closed form and independent of
    # retarget_math: a 45-degree child gives x and y equal parent weights, so both
    # take (a + b) / (a^2 + b^2), while z takes 1 / c.
    fits = np.array([[(a + b) / (a * a + b * b),
                      (a + b) / (a * a + b * b), 1.0 / c]
                     for a, b, c in parent_s])
    # The clip animates scale only, so the parent's rotation delta is identity; the
    # checker's own measures then classify the clip exactly as the full check does.
    rest_c = tgt.rest_world[3][:3, :3]
    R_c = RM.quat_to_mat(q45)
    rows = [_unmatched_measure(
                np.diag(parent_s[i]) @ R_c @ np.diag(child_s[i]), rest_c,
                np.diag(parent_s[i]), np.eye(3), R_c, child_s[i], tgt.rest_s[3])
            for i in range(len(parent_s))]
    residuals = [row[2] for row in rows]
    worst_fit = float(max(residuals))
    branch, world_dev, _inherited = _unmatched_branch(rows)
    parent_span = float(np.ptp(parent_s, axis=0).max())
    cancel_depth = float(np.max(np.abs(child_s - 1.0)))

    parent_turn = max(_angle(RM.quat_to_mat(q), np.eye(3)) for q in parent_q)
    parent_rest = tgt.rest_world[2][:3, :3]
    problems = []
    if not np.allclose(parent_rest, np.eye(3), atol=1e-12):
        problems.append("the synthetic parent's rest pose is not axis aligned")
    if info["pairs"] != 3:
        problems.append(f"the synthetic clip matched {info['pairs']} "
                        "of 3 source joints")
    if parent_turn > 1e-6:
        problems.append("the synthetic parent rotated across the crossing")
    if parent_span < 0.01:
        problems.append("the synthetic parent scale did not animate anisotropically")
    mid = fps // 2
    if (not np.allclose(parent_s[0], [2.0, 2.0, 2.0], atol=1e-9)
            or not np.allclose(parent_s[mid], middle, atol=1e-9)
            or not np.allclose(parent_s[-1], [2.0, 2.0, 2.0], atol=1e-9)):
        problems.append("the synthetic parent scale did not follow the clip")
    if worst_fit > RM.UNMATCHED_TOL:
        problems.append(f"the synthetic anisotropy leaves {worst_fit:.2g} shear, "
                        f"over the {RM.UNMATCHED_TOL:g} cancel budget")
    if worst_fit <= 1e-6:
        problems.append("the synthetic anisotropy never leaves an exact fit to budget")
    if max(residuals[0], residuals[-1]) > 1e-9:
        problems.append("the synthetic clip does not cross a uniform scale")
    off_fit = float(np.max(np.abs(child_s - fits)))
    if off_fit > 1e-9:
        problems.append(f"the unmatched child did not cancel every frame "
                        f"(its scale is {off_fit:.2g} off the fit)")
    if cancel_depth < 0.4:
        problems.append("the unmatched child kept its rest scale (it inherited)")
    jump = float(np.max(np.abs(np.diff(child_s, axis=0))))
    if jump > 1e-3:
        problems.append(f"the unmatched child's scale jumped {jump:.2g} between "
                        "frames (a branch flip)")
    if branch != "cancel" or world_dev > MAX_UNMATCHED:
        problems.append(f"the checker sees {branch} with {world_dev:.2g} world growth")
    turns = [_angle(RM.quat_to_mat(q), RM.quat_to_mat(q45)) for q in child_q]
    if max(turns) > 1e-6:
        problems.append("the unmatched child changed rotation across the crossing")
    return problems, parent_span, cancel_depth, worst_fit


def check_retarget(src, take, tgt, path, args):
    """Retarget one take onto one rig, read it back, and return (metrics, problems)."""
    try:
        _size, infos = FT.write_retarget(src, tgt, [take], path, fps=args.fps)
        g = Gltf(path)
    except (OSError, ValueError, SystemExit) as exc:
        return None, [f"could not write or read the clip: {exc}"]
    joints, problem = _clip_joints(g, tgt)
    if problem:
        return None, [problem]
    pairs = FT.match_bones(src, tgt)
    driven = FT.displacement_bones(src, tgt, pairs, take)
    node_of = {g.names[i]: i for i in joints}
    matched_nodes = {node_of[tgt.names[b]] for _s, b in pairs
                     if tgt.names[b] in node_of}
    rest = _worlds(g, joints)
    rest_rot = _rotations(g, joints)
    rest_problems, rest_info = check_rest(g, joints, tgt, args.bind, rest=rest)
    frames = infos[0]["frames"]

    problems = list(rest_problems)
    expected = _expected_driven(src, tgt, pairs, take)
    if driven != expected:
        extra = [tgt.names[t] for t in sorted(driven - expected)]
        missing = [tgt.names[t] for t in sorted(expected - driven)]
        problems.append(f"displacement policy changed: extra {extra}, "
                        f"missing {missing}")
    if abs(g.duration() - take.duration) > 1.0 / args.fps + 1e-6:
        problems.append(f"clip runs {g.duration():.3f}s, the take "
                        f"{take.duration:.3f}s")

    base = {}
    travel = rotation = 0.0
    worst_len, worst_twist = (0.0, ""), (0.0, "")
    worst_move, worst_scale, worst_unmatched = (0.0, ""), (0.0, ""), (0.0, "")
    worst_inherited, worst_unmatched_rot = (0.0, ""), (0.0, "")
    unmatched_rows = {}
    for t in np.linspace(0.0, (frames - 1) / float(args.fps), frames):
        W = _worlds(g, joints, float(t))
        R = _rotations(g, joints, float(t))
        source = {}
        for s, b in pairs:
            name = tgt.names[b]
            i = node_of.get(name)
            if i is None:
                continue
            Ws = take.world_at(src, s, float(t), source)
            src_rest = np.asarray(src.rest_world[s], float)
            src_delta = (RM.rotation_of(Ws[:3, :3])
                         @ RM.rotation_of(src_rest[:3, :3]).T)
            tgt_delta = R[i] @ rest_rot[i].T
            twist = _angle(tgt_delta, src_delta)
            if twist > worst_twist[0]:
                worst_twist = (twist, name)
            scale_dev = _scale_deviation(
                take.sample(src, s, float(t))[2], src.rest_s[s],
                g.local_at(i, float(t))[2], tgt.rest_s[b])
            if scale_dev > worst_scale[0]:
                worst_scale = (scale_dev, name)
            if b in driven:
                want = rest[i][:3, 3] + (Ws[:3, 3] - src_rest[:3, 3])
                move = float(np.linalg.norm(W[i][:3, 3] - want))
                if move > worst_move[0]:
                    worst_move = (move, name)
        for b in tgt.order:
            name = tgt.names[b]
            i = node_of.get(name)
            p = tgt.parent.get(b)
            j = node_of.get(tgt.names[p]) if p is not None else None
            if i is None or j is None:
                continue
            length = float(np.linalg.norm(W[i][:3, 3] - W[j][:3, 3]))
            rest_len = float(np.linalg.norm(rest[i][:3, 3] - rest[j][:3, 3]))
            if b not in driven:
                dev = abs(length - rest_len) / max(1.0, rest_len)
                if dev > worst_len[0]:
                    worst_len = (dev, f"{name} ({length - rest_len:+.3g})")
            if i not in matched_nodes:
                # Collect this bone's per-frame measures; the branch is chosen
                # for the whole clip below, exactly as the retarget chooses it.
                unmatched_rows.setdefault(b, []).append(_unmatched_measure(
                    W[i][:3, :3], rest[i][:3, :3],
                    W[j][:3, :3], R[j] @ rest_rot[j].T,
                    RM.quat_to_mat(np.asarray(tgt.rest_q[b], float)),
                    g.local_at(i, float(t))[2], tgt.rest_s[b]))
                local_rot = RM.quat_to_mat(g.local_at(i, float(t))[1])
                rot = _angle(local_rot, RM.quat_to_mat(
                    np.asarray(tgt.rest_q[b], float)))
                if rot > worst_unmatched_rot[0]:
                    worst_unmatched_rot = (rot, name)
        moved, turned = _trail(base, W)
        travel, rotation = max(travel, moved), max(rotation, turned)

    for b, rows in unmatched_rows.items():
        branch, dev, inherited = _unmatched_branch(rows)
        max_residual = max(row[2] for row in rows)
        if dev > worst_unmatched[0]:
            worst_unmatched = (dev, f"{tgt.names[b]} {branch} shear {max_residual:.2g}")
        if inherited > worst_inherited[0]:
            worst_inherited = (inherited, tgt.names[b])

    size = _rig_size(tgt)
    problems += _frozen(travel, rotation, size)
    if worst_len[0] > args.bone:
        problems.append(f"bone length changed {worst_len[0]:.2g} at joint "
                        f"{worst_len[1]} (limit {args.bone:g})")
    if worst_twist[0] > args.twist:
        problems.append(f"rotation differs from the source by {worst_twist[0]:.3g} "
                        f"degrees at joint {worst_twist[1]} (limit {args.twist:g})")
    scale_problem = _scale_problem(*worst_scale)
    if scale_problem:
        problems.append(scale_problem)
    if worst_unmatched[0] > MAX_UNMATCHED:
        problems.append(f"unmatched scale policy differs by {worst_unmatched[0]:.3g} "
                        f"at joint {worst_unmatched[1]} (limit {MAX_UNMATCHED:g})")
    if worst_unmatched_rot[0] > MAX_UNMATCHED_ROT:
        problems.append(f"unmatched bone rotation moved {worst_unmatched_rot[0]:.3g} "
                        f"degrees at joint {worst_unmatched_rot[1]} "
                        f"(limit {MAX_UNMATCHED_ROT:g})")
    if worst_move[0] > args.root:
        problems.append(f"displacement differs from the source by {worst_move[0]:.3g} "
                        f"units at joint {worst_move[1]} (limit {args.root:g})")
    metrics = dict(pairs=len(pairs), frames=frames, joints=len(joints),
                   travel=travel, size=size, rotation=rotation,
                   length=worst_len, twist=worst_twist, move=worst_move,
                   scale=worst_scale, unmatched=worst_unmatched,
                   inherited=worst_inherited, unmatched_rot=worst_unmatched_rot)
    return metrics, problems


def load_rigs(folder):
    """(animations, character rigs, skipped, ignored, unreadable files)."""
    anims, chars, skipped, ignored, errors = [], [], [], [], []
    for path in sorted(glob.glob(os.path.join(folder, "*.fbx"))):
        name = os.path.basename(path)
        try:
            rig = FT.FbxRig(path)
        except (SystemExit, Exception) as exc:         # noqa: BLE001 - report, not crash
            errors.append((name, exc))
            continue
        if MODEL_MARK in name:
            if rig.takes:
                skipped.append(name)
            else:
                chars.append(rig)
        elif rig.takes:
            anims.append(rig)
        elif any(hint in name.lower() for hint in ANIMATION_HINTS):
            errors.append((name, "no animation take in this file"))
        else:
            ignored.append(name)
    return anims, chars, skipped, ignored, errors


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--folder", default=FOLDER,
                    help="folder holding the committed Smash Bros rigs")
    ap.add_argument("--fps", type=int, default=60,
                    help="frame rate of the retargeted clips (default 60)")
    ap.add_argument("--all", action="store_true",
                    help="retarget onto every character rig (slower)")
    ap.add_argument("--targets",
                    help="comma-separated character name substrings to retarget "
                         "onto (default: Kirby,Link,Samus)")
    ap.add_argument("--pose", type=float, default=1e-3,
                    help="largest relative difference from the source take "
                         "(default 1e-3)")
    ap.add_argument("--bone", type=float, default=1e-4,
                    help="largest relative change of a retargeted bone length "
                         "(default 1e-4)")
    ap.add_argument("--twist", type=float, default=0.05,
                    help="largest difference in the local rotation chain from the "
                         "source's world rotation deltas, in degrees (default 0.05)")
    ap.add_argument("--bind", type=float, default=0.02,
                    help="largest difference between the clip's rest pose and the "
                         "rig's bind pose, in units (default 0.02)")
    ap.add_argument("--root", type=float, default=0.01,
                    help="largest difference between the retargeted and source "
                         "displacement, in units (default 0.01)")
    args = ap.parse_args()

    scale_problems, honest, flat, uniform = _selftest_scale()
    (un_problems, exact_dev, replaced_dev, inherit_dev, inherit_stretch,
     partial_dev, uniform_dev, rotated_dev, inside_dev, over_stretch,
     pop_dev) = _selftest_unmatched()
    take_problems, take_parent_span, take_child_span = _selftest_retarget_inherit()
    (cancel_problems, cancel_parent_span, cancel_depth,
     cancel_fit) = _selftest_retarget_cancel()
    for problem in scale_problems + un_problems + take_problems + cancel_problems:
        print(f"[check] FAIL self-test: {problem}", flush=True)
    if scale_problems or un_problems or take_problems or cancel_problems:
        return 1
    print(f"[check] scale self-test: honest local 3-axis transfer accepted "
          f"({honest:.1e}), flattened y axis rejected ({flat:.2g} > {MAX_SCALE:g}), "
          f"uniform factor rejected ({uniform:.2g})", flush=True)
    print(f"[check] unmatched policy self-test: exact cancel accepted "
          f"({exact_dev:.1e}), inheritance where cancel is exact rejected "
          f"({replaced_dev:.2g}), shear-only inherit accepted "
          f"(policy {inherit_dev:.1e}, stretch {inherit_stretch:.2g}), partial "
          f"cancel rejected ({partial_dev:.2g}), uniform 45 deg cancel accepted "
          f"({uniform_dev:.1e}), rotated-parent cancel accepted "
          f"({rotated_dev:.1e}), inside-budget cancel accepted ({inside_dev:.2g}), "
          f"over-budget fit inherits (stretch {over_stretch:.2g}), "
          f"one-frame pop rejected ({pop_dev:.2g})", flush=True)
    print(f"[check] retarget_take inherit self-test: parent scale span "
          f"{take_parent_span:.2g}, unmatched child span {take_child_span:.2g} "
          f"(one branch, no pop)", flush=True)
    print(f"[check] retarget_take cancel self-test: parent scale span "
          f"{cancel_parent_span:.2g} through uniform, anisotropy fit "
          f"{cancel_fit:.2g} inside {RM.UNMATCHED_TOL:g}, unmatched child stayed "
          f"on cancel (local scale {1.0 - cancel_depth:.2g}, no pop)", flush=True)

    folder = os.path.normpath(os.path.abspath(args.folder))
    anims, chars, skipped, ignored, errors = load_rigs(folder)
    fails = 0
    for name, exc in errors:
        fails += 1
        print(f"[check] FAIL {name}: {exc}", flush=True)
    if not anims:
        print(f"[check] no animations in {folder}", flush=True)
        return 1
    if args.all and args.targets:
        print("[check] pick one: --all or --targets", flush=True)
        return 1
    if args.all:
        rigs = chars
    else:
        names = args.targets or ",".join(DEFAULT_TARGETS)
        picks = [s.strip().lower() for s in names.split(",") if s.strip()]
        rigs = [c for c in chars if any(p in c.name.lower() for p in picks)]
        if not rigs:
            print(f"[check] no character rig matches {names!r}", flush=True)
            return 1
    if not rigs:
        print(f"[check] no character rigs in {folder}", flush=True)
        return 1
    print(f"[check] {len(anims)} animations, {len(rigs)} character rigs in "
          f"{os.path.basename(folder)}", flush=True)
    for name in skipped:
        print(f"[check] skipped {name}: a character model with a take, not an "
              "animation", flush=True)
    for name in ignored:
        print(f"[check] skipped {name}: no take (not a Smash animation)", flush=True)

    tmp = tempfile.mkdtemp(prefix="check_animations_")
    clip_path = os.path.join(tmp, "clip.gltf")
    retarget_path = os.path.join(tmp, "retarget.gltf")
    clips, targets = 0, 0
    try:
        print("[check] clips: every animation translated to glTF and read back",
              flush=True)
        for rig in anims:
            for take in rig.takes.values():
                clips += 1
                metrics, problems = check_clip(rig, take, clip_path, args)
                if problems:
                    fails += 1
                    print(f"[check]   FAIL {rig.name} ({take.name!r}): "
                          f"{'; '.join(problems)}", flush=True)
                    continue
                print(f"[check]   {rig.name}: {take.name!r} {metrics['duration']:.2f}s, "
                      f"{metrics['keys']} keys, {metrics['joints']} bones, "
                      f"travel {metrics['travel'] / metrics['size']:.1%}, "
                      f"turn {metrics['rotation']:.1f} deg, "
                      f"source {metrics['pose']:.1e}, "
                      f"rest {metrics['rest']:.1e}  ok", flush=True)

        print(f"[check] retargets: every animation onto {len(rigs)} character rigs "
              f"at {args.fps} fps", flush=True)
        for src in anims:
            for take in src.takes.values():
                ok, notes = 0, []
                worst_len, worst_twist = (0.0, ""), (0.0, "")
                worst_scale, worst_unmatched = (0.0, ""), (0.0, "")
                worst_inherited, worst_unmatched_rot = (0.0, ""), (0.0, "")
                for tgt in rigs:
                    targets += 1
                    metrics, problems = check_retarget(src, take, tgt,
                                                       retarget_path, args)
                    if problems:
                        fails += 1
                        notes.append(f"{tgt.name}: {'; '.join(problems)}")
                        continue
                    ok += 1
                    if metrics["length"][0] > worst_len[0]:
                        worst_len = (metrics["length"][0],
                                     f"{tgt.name}:{metrics['length'][1]}")
                    if metrics["twist"][0] > worst_twist[0]:
                        worst_twist = (metrics["twist"][0],
                                       f"{tgt.name}:{metrics['twist'][1]}")
                    if metrics["scale"][0] > worst_scale[0]:
                        worst_scale = (metrics["scale"][0],
                                       f"{tgt.name}:{metrics['scale'][1]}")
                    if metrics["unmatched"][0] > worst_unmatched[0]:
                        worst_unmatched = (metrics["unmatched"][0],
                                           f"{tgt.name}:{metrics['unmatched'][1]}")
                    if metrics["inherited"][0] > worst_inherited[0]:
                        worst_inherited = (metrics["inherited"][0],
                                           f"{tgt.name}:{metrics['inherited'][1]}")
                    if metrics["unmatched_rot"][0] > worst_unmatched_rot[0]:
                        worst_unmatched_rot = (metrics["unmatched_rot"][0],
                                               f"{tgt.name}:{metrics['unmatched_rot'][1]}")
                inherit_note = (f"{worst_inherited[0]:.1e} ({worst_inherited[1]})"
                                if worst_inherited[1] else "none")
                rot_note = (f"{worst_unmatched_rot[0]:.1e} deg "
                            f"({worst_unmatched_rot[1]})"
                            if worst_unmatched_rot[1] else "none")
                summary = (f"[check]   {src.name} ({take.name!r}): {ok}/{len(rigs)} "
                           f"ok, worst bone length {worst_len[0]:.1e} "
                           f"({worst_len[1]}), twist {worst_twist[0]:.1e} deg "
                           f"({worst_twist[1]}), local scale {worst_scale[0]:.1e} "
                           f"({worst_scale[1]}), unmatched {worst_unmatched[0]:.1e} "
                           f"({worst_unmatched[1]}), unmatched rot {rot_note}, "
                           f"inherited {inherit_note}")
                print(summary + ("  FAIL" if notes else "  ok"), flush=True)
                for note in notes:
                    print(f"[check]     FAIL {note}", flush=True)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print(f"[check] {clips} clips, {targets} retargets, {fails} failed", flush=True)
    return 1 if fails else 0


if __name__ == "__main__":
    raise SystemExit(main())
