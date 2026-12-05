"""Skeleton-independent retarget math (pure numpy, no Blender).

The old path applied each joint's *local* rotation delta in the target bone's own
local frame:

    target_local = target_rest_rot @ (source_rest_rot^-1 @ source_anim_rot)

That only works when the two rigs happen to use the same bone-local axes, which is
why a rig with different bone names/orientations comes out mangled. Here the delta
is taken in world space instead:

    R_delta = R_src_anim_world @ R_src_rest_world^-1
    R_dst_anim_world = R_delta @ R_dst_rest_world
    dst_local = inv(dst_parent_anim_world) @ dst_anim_world

World rotations are rig independent, so this transfers a motion onto any skeleton
that has a joint correspondence, regardless of how each rig orients its bones.
Bone lengths are handled by scaling the source's accumulated world displacement by
the rig scale.
"""
import numpy as np

from prisma_gltf import quat_to_mat


def compose(t, q, s):
    """(translation, quaternion xyzw, scale) -> 4x4."""
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(np.asarray(q, float)) @ np.diag(np.asarray(s, float))
    M[:3, 3] = np.asarray(t, float)
    return M


def rotation_of(m3):
    """Closest pure rotation to a (possibly scaled) 3x3 matrix."""
    U, _, Vt = np.linalg.svd(np.asarray(m3, float))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def uniform_scale(m3):
    d = abs(float(np.linalg.det(np.asarray(m3, float))))
    return float(np.cbrt(d)) if d > 0 else 1.0


def rest_worlds(rest_local, parent_of, order):
    """{bone: 4x4} rest-pose world matrices, composing the rest locals up the chain."""
    out = {}

    def world(b):
        if b in out:
            return out[b]
        t, q, s = rest_local[b]
        M = compose(t, q, s)
        p = parent_of.get(b)
        if p is not None and p in rest_local:
            M = world(p) @ M
        out[b] = M
        return M

    for b in order:
        world(b)
    return out


def retarget_frame(rest_w, rest_local, parent_of, order, mapping, src_world, scale,
                   align=None):
    """One frame of world-space retargeting.

    rest_w      {bone: 4x4} target rest world matrices (game space)
    rest_local  {bone: (t,q,s)}
    parent_of   {bone: parent bone or None}
    order       bones in hierarchy order (parents first)
    mapping     {bone: {"rest_world": 4x4, ...}} only for bones that have a source joint
    src_world   {bone: 4x4} source animated world matrix
    scale       source units -> game units
    align       3x3 rigid rotation from the source rig's frame to the target's
    """
    align = np.eye(3) if align is None else np.asarray(align, float)
    anim = {}
    for b in order:
        m = mapping.get(b)
        Wa = src_world.get(b) if m is not None else None
        if Wa is None:
            anim[b] = rest_w[b]
            continue
        W0 = np.asarray(m["rest_world"], float)
        # a rotation delta is frame-independent, but a displacement is not
        delta_pos = align @ (Wa[:3, 3] - W0[:3, 3]) * scale
        # conjugate into the target's frame: the same physical rotation, new axes
        delta_rot = (align @ rotation_of(Wa[:3, :3]) @ rotation_of(W0[:3, :3]).T
                     @ align.T)
        k = uniform_scale(Wa[:3, :3]) / max(uniform_scale(W0[:3, :3]), 1e-9)
        if abs(k - 1.0) < 1e-3:
            k = 1.0
        rest_scale = uniform_scale(rest_w[b][:3, :3])
        Wt = np.eye(4)
        Wt[:3, :3] = (delta_rot @ rotation_of(rest_w[b][:3, :3])) * (rest_scale * k)
        Wt[:3, 3] = rest_w[b][:3, 3] + delta_pos
        anim[b] = Wt

    out = {}
    for b in order:
        p = parent_of.get(b)
        if p is not None and p in anim:
            out[b] = np.linalg.inv(anim[p]) @ anim[b]
        else:
            out[b] = anim[b]
    return out


def retarget_frame_rotational(rest_w, rest_local, parent_of, order, mapping, src_world,
                              scale, align=None, pos_bones=()):
    """One frame onto a rig that is proportioned differently from the source.

    retarget_frame() moves every bone to where the source's corresponding joint went,
    which only looks right between rigs of the same build: a short-armed character
    playing a long-armed one's animation has its hands dragged out to the source's hand
    positions. Here each bone takes the source's world *rotation* and keeps the offset
    it has on its own rig, so the pose is carried by joint angles and every limb keeps
    its own length. Only `pos_bones` (the root chain) take the source's displacement,
    which is what makes a jump or a walk travel.

    Same arguments as retarget_frame(), except that pos_bones lists the bones whose
    translation is driven by the source rather than by their rest offset.
    """
    align = np.eye(3) if align is None else np.asarray(align, float)
    pos_bones = set(pos_bones)
    anim = {}
    for b in order:
        p = parent_of.get(b)
        Wp = anim.get(p)
        m = mapping.get(b)
        Wa = src_world.get(b) if m is not None else None
        if Wa is None:
            # not driven by the source: ride along with the parent at its rest offset
            if Wp is not None and b in rest_local:
                anim[b] = Wp @ compose(*rest_local[b])
            else:
                anim[b] = rest_w[b]
            continue
        W0 = np.asarray(m["rest_world"], float)
        delta_rot = (align @ rotation_of(Wa[:3, :3]) @ rotation_of(W0[:3, :3]).T @ align.T)
        k = uniform_scale(Wa[:3, :3]) / max(uniform_scale(W0[:3, :3]), 1e-9)
        if abs(k - 1.0) < 1e-3:
            k = 1.0
        rest_scale = uniform_scale(rest_w[b][:3, :3])
        if b in pos_bones:
            pos = rest_w[b][:3, 3] + align @ (Wa[:3, 3] - W0[:3, 3]) * scale
        elif Wp is not None and b in rest_local:
            pos = Wp[:3, 3] + rotation_of(Wp[:3, :3]) @ np.asarray(rest_local[b][0], float)
        else:
            pos = rest_w[b][:3, 3]
        Wt = np.eye(4)
        Wt[:3, :3] = delta_rot @ rotation_of(rest_w[b][:3, :3]) * (rest_scale * k)
        Wt[:3, 3] = pos
        anim[b] = Wt

    out = {}
    for b in order:
        p = parent_of.get(b)
        if p is not None and p in anim:
            out[b] = np.linalg.inv(anim[p]) @ anim[b]
        else:
            out[b] = anim[b]
    return out


def source_worlds(sample_local, parent_map, nodes, t):
    """Animated world matrices of `nodes`, walking the whole glTF node tree.

    sample_local(node, t) -> (t, q, s); parent_map is {node: parent node}.
    """
    memo = {}

    def world(i):
        if i in memo:
            return memo[i]
        local = compose(*sample_local(i, t))
        p = parent_map.get(i)
        M = world(p) @ local if p is not None else local
        memo[i] = M
        return M

    return {b: world(i) for b, i in nodes.items()}


# --------------------------------------------------------------------- self-test
def _selftest():
    """Retarget the fighter rig onto itself; the result must be the identity."""
    import os
    import sys

    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    from prisma_gltf import Gltf

    model = os.path.join(here, "..", "work", "Adorabat", "model.gltf")
    g = Gltf(model)
    skin = g.j["skins"][0]
    joints = skin["joints"]
    joint_set = set(joints)
    parent_of = {}
    for i in joints:
        p = g.parent.get(i)
        while p is not None and p not in joint_set:
            p = g.parent.get(p)
        parent_of[g.names[i]] = g.names[p] if p is not None else None

    order, rest_local = [], {}
    for i in joints:
        nm = g.names[i]
        t, q, s = g.rest_local(i)
        rest_local[nm] = (np.asarray(t), np.asarray(q), np.asarray(s))
        order.append(nm)
    # parents before children
    ordered, seen = [], set()

    def visit(b):
        if b in seen:
            return
        p = parent_of.get(b)
        if p is not None:
            visit(p)
        seen.add(b)
        ordered.append(b)

    for b in order:
        visit(b)

    rest_w = rest_worlds(rest_local, parent_of, ordered)
    mapping = {b: {"rest_world": rest_w[b]} for b in ordered}
    nodes = {b: g.by_name[b] for b in ordered}

    # glTF accessors are float32, so compare relatively rather than at 1e-6 absolute
    worst_abs = 0.0
    worst_rel = 0.0
    worst_bone = None
    tracks = g.j.get("animations") or []
    if not tracks:
        print("[retarget_math] no animation to test against")
        return 1
    for anim in tracks[:3]:
        g.anim = anim
        for fr in range(0, 40, 7):
            t = fr / 60.0
            src = source_worlds(g.local_at, g.parent, nodes, t)
            got = retarget_frame(rest_w, rest_local, parent_of, ordered, mapping, src, 1.0)
            for b in ordered:
                want = compose(*g.local_at(g.by_name[b], t))
                diff = float(np.abs(got[b] - want).max())
                rel = diff / (1.0 + float(np.abs(want).max()))
                if rel > worst_rel:
                    worst_rel, worst_abs, worst_bone = rel, diff, b
    print(f"[retarget_math] identity retarget: worst abs {worst_abs:.3e}, "
          f"worst rel {worst_rel:.3e} ({worst_bone})")
    return 0 if worst_rel < 1e-4 else 1


if __name__ == "__main__":
    raise SystemExit(_selftest())
