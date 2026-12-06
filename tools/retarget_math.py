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
retarget_frame() moves every joint to the source position and scales the displacement;
retarget_frame_rotational() keeps each rig's own offsets instead, so bone lengths stay
put.

"Full 3x3 scale" here means the three *local* scale channels of a matched bone
(animated scale divided by rest scale), never a world-space deformation. glTF local
TRS has no shear channel, so a child rotated under a non-uniformly scaled parent
cannot reproduce an arbitrary world 3x3 matrix. retarget_frame_rotational() keeps
the local ratio exact.

An unmatched bone does not inherit a matched ancestor's animated scale when its
own local axes can cancel it within a small shear budget (UNMATCHED_TOL): a
diagonal local scale is enough when the inherited growth is uniform, the bone's
axes line up with the scale axes, or the closest fit is only slightly off. Above
that budget the cancellation would need a visibly non-diagonal local matrix
(shear), so the bone keeps its rest local scale and inherits instead: glTF's local
TRS cannot store that shear, and forcing the closest diagonal would skew the bone
in a way the source pose never had. The choice is fixed per bone for a whole clip,
so a parent scale crossing uniform cannot pop the bone between the two behaviors.
Either way the local translation is compensated, so the joint stays at its rest
offset and the bone at its rest length. retarget_frame() is the
separate world-placement path: it inverts composed world matrices, so it keeps a
uniform factor there and cannot carry a local three-axis scale without shear.
"""
import numpy as np

from prisma_gltf import quat_to_mat

# Fit-residual budget for an unmatched bone that cancels an ancestor's animated
# scale. A diagonal local scale can remove the growth exactly only when it is
# uniform or the bone's axes line up; this tolerance also accepts a small residual
# fit (the relative shear it would introduce), so a bone a fraction of a degree off
# axis still stops inheriting instead of taking the parent's whole squash. Above
# it, the bone keeps its rest local scale and inherits. The checker's world bound
# is looser (2%) because a local fit residual is slightly amplified in world
# growth; keeping the fit budget at half of it leaves margin.
# The choice is made per bone for the whole clip by retarget_take(), so crossing
# uniform cannot pop a bone.
UNMATCHED_TOL = 1e-2


def compose(t, q, s):
    """(translation, quaternion xyzw, scale) -> 4x4."""
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(np.asarray(q, float)) @ np.diag(np.asarray(s, float))
    M[:3, 3] = np.asarray(t, float)
    return M


def _is_rotation(M):
    """True when M is already a proper rotation, so the SVD can be skipped."""
    return (abs(float(np.linalg.det(M)) - 1.0) < 1e-6
            and float(np.abs(M @ M.T - np.eye(3)).max()) < 1e-5)


def rotation_of(m3):
    """Closest pure rotation to a (possibly scaled) 3x3 matrix."""
    M = np.asarray(m3, float)
    # Most bones carry no scale at all, and an SVD per joint per frame is the
    # hot path of a retarget; an already-orthogonal matrix is its own rotation.
    if _is_rotation(M):
        return M.copy()
    U, _, Vt = np.linalg.svd(M)
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1.0
        R = U @ Vt
    return R


def _local_cancel_scale(A_p, R_delta, A_b_rest, R_c):
    """Best diagonal local scale for removing a parent's animated world growth.

    R_delta is the parent's animated rotation relative to its rest pose, so the
    target keeps the child's rest world scale under the parent's *actual* rotation
    (not the polar rotation of the growth, which a non-uniform scale would turn
    away from the rotation chain). The returned residual is the relative gap that
    a diagonal local scale cannot close; it is zero exactly when the required
    local matrix is already diagonal, which is the condition for cancelling.
    """
    target = R_delta @ A_b_rest
    B = A_p @ R_c
    den = np.sum(B * B, axis=0)
    scale = np.sum(B * target, axis=0) / np.where(den > 1e-12, den, 1.0)
    fit = B @ np.diag(scale)
    residual = np.linalg.norm(fit - target) / max(float(np.linalg.norm(target)), 1e-12)
    return scale, float(residual)


def uniform_scale(m3):
    d = abs(float(np.linalg.det(np.asarray(m3, float))))
    return float(np.cbrt(d)) if d > 0 else 1.0


def rest_scale_matrix(m3):
    """A rest world matrix's scale, in the bone's own frame (no rotation)."""
    R = rotation_of(m3)
    return R.T @ np.asarray(m3, float)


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
    """One frame of world-space joint placement (the Blender writer's path).

    This is not the local-scale path: a matched bone gets a uniform world scale
    factor because the local matrices are recovered by inverting composed world
    matrices, and a local three-axis scale under a rotated parent would introduce
    shear that glTF TRS cannot store. Use retarget_frame_rotational() for the
    local 3x3 transfer that the glTF retarget and check_animations.py verify.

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
                              scale, align=None, pos_bones=(), src_scale=None,
                              cancel_bones=None, return_residuals=False):
    """One frame onto a rig that is proportioned differently from the source.

    retarget_frame() moves every bone to where the source's corresponding joint went,
    which only looks right between rigs of the same build: a short-armed character
    playing a long-armed one's animation has its hands dragged out to the source's hand
    positions. Here each bone takes the source's world *rotation* and keeps the
    offset it has on its own rig, so the pose is carried by joint angles and every
    limb keeps its own length. Only `pos_bones` (the root chain) take the source's
    displacement, which is what makes a jump or a walk travel.

    A matched bone gets the source's three local scale channels (animated scale /
    rest scale), so anisotropic squash survives instead of being reduced to one
    uniform factor. That local matrix is the whole of "full 3x3": a world-space 3x3
    deformation is deliberately not attempted, because glTF TRS has no shear to
    represent it. Its local translation is compensated for its parent's scale,
    which is why the extra scale does not move the joint or stretch a limb.

    An unmatched bone cancels a matched ancestor's animated scale with a diagonal
    local scale when the fit's relative residual (the shear it would introduce) is
    within UNMATCHED_TOL. Above it, the bone keeps its rest local scale and
    inherits instead, because the closest diagonal would skew the bone in a way
    the source pose never had. Its local translation is compensated either way,
    which keeps the joint at its rest offset and the bone at its rest length;
    inherited scale changes geometry around the joint, not the skeleton.

    Same arguments as retarget_frame(), except that pos_bones lists the bones whose
    translation is driven by the source rather than by their rest offset, and
    src_scale maps a matched bone to the source's animated local scale.

    cancel_bones fixes the cancel/inherit choice per bone for a whole clip: a bone
    in the set cancels on every frame, and every other unmatched bone inherits on
    every frame. That per-clip choice is what keeps a scale crossing uniform from
    popping a bone between the behaviors; retarget_take() computes it from a
    pre-scan. With cancel_bones=None the choice is made per frame from the same
    shear budget, which is useful for one-off frames and the self-test.
    return_residuals also returns {bone: this frame's fit residual} for the
    unmatched bones so the pre-scan can take the worst one per bone.
    """
    align = np.eye(3) if align is None else np.asarray(align, float)
    pos_bones = set(pos_bones)
    src_scale = src_scale or {}
    cancel_bones = None if cancel_bones is None else set(cancel_bones)
    out, anim, rot_chain, rest_chain, residuals = {}, {}, {}, {}, {}
    for b in order:
        p = parent_of.get(b)
        Wp = anim.get(p)
        R_parent = rot_chain.get(p, np.eye(3))
        R0_parent = rest_chain.get(p, np.eye(3))
        m = mapping.get(b)
        Wa = src_world.get(b) if m is not None else None
        t_rest, q_rest, s_rest = rest_local[b]
        t_rest = np.asarray(t_rest, float)
        s_rest = np.asarray(s_rest, float)
        R_c = quat_to_mat(q_rest)
        rest_chain[b] = R0_parent @ R_c
        Sp = rest_scale_matrix(rest_w[p][:3, :3]) if p is not None else None
        if Wa is None:
            # Not driven by the source. Cancel a matched ancestor's animated scale
            # when a diagonal local fit stays inside the shear budget; otherwise
            # keep the child's rest local scale and inherit. The local translation
            # is compensated below, so neither choice can move the joint or change
            # the bone's rest length.
            R_world = R_parent @ R_c
            if Wp is None:
                s_local = s_rest
            elif (cancel_bones is not None and b not in cancel_bones
                  and not return_residuals):
                s_local = s_rest             # fixed to inherit for this clip
            else:
                A_p = Wp[:3, :3]
                A_p_rest = rest_w[p][:3, :3]
                if _is_rotation(A_p @ np.linalg.inv(A_p_rest)):
                    s_local = s_rest         # no animated scale to cancel
                    if return_residuals:
                        residuals[b] = 0.0
                else:
                    s_fit, residual = _local_cancel_scale(
                        A_p, R_parent @ R0_parent.T, rest_w[b][:3, :3], R_c)
                    if not np.all(s_fit > 0.0):
                        residual = float("inf")
                    if return_residuals:
                        residuals[b] = residual
                    if cancel_bones is None:
                        use = residual <= UNMATCHED_TOL
                    else:
                        use = b in cancel_bones
                    s_local = s_fit if use and np.all(s_fit > 0.0) else s_rest
            if Wp is not None:
                pos = Wp[:3, 3] + R_parent @ (Sp @ t_rest)
            else:
                pos = rest_w[b][:3, 3]
        else:
            W0 = np.asarray(m["rest_world"], float)
            R_world = (align @ rotation_of(Wa[:3, :3])
                       @ rotation_of(W0[:3, :3]).T @ align.T
                       @ rotation_of(rest_w[b][:3, :3]))
            s_local = s_rest
            if b in src_scale and "rest_scale" in m:
                src_s = np.asarray(src_scale[b], float)
                src_rest_s = np.asarray(m["rest_scale"], float)
                ratio = np.divide(src_s, src_rest_s, out=np.ones(3),
                                  where=np.abs(src_rest_s) > 1e-12)
                s_local = s_rest * ratio
            if b in pos_bones:
                pos = rest_w[b][:3, 3] + align @ (Wa[:3, 3] - W0[:3, 3]) * scale
            elif Wp is not None:
                pos = Wp[:3, 3] + R_parent @ (Sp @ t_rest)
            else:
                pos = rest_w[b][:3, 3]
        rot_chain[b] = R_world
        q_local = R_parent.T @ R_world
        if Wp is not None:
            t_local = (np.linalg.inv(Wp) @ np.append(pos, 1.0))[:3]
        else:
            t_local = np.asarray(pos, float)
        L = np.eye(4)
        L[:3, :3] = q_local @ np.diag(s_local)
        L[:3, 3] = t_local
        out[b] = L
        anim[b] = Wp @ L if Wp is not None else L
    if return_residuals:
        return out, residuals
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
    if _selftest_scale():
        return 1
    return 0 if worst_rel < 1e-4 else 1


def _selftest_scale():
    """Matched bones keep their three channels, and unmatched bones cancel an
    ancestor's scale where a local diagonal fit stays inside the shear budget.

    The table printed here is the two policies side by side on the same rig: what
    inheritance gives, and the closest local fit to the older no-inheritance
    target. The 45-degree child is the case where those differ and the fit leaves
    too much shear; the policy inherits there. A three-frame uniform/anisotropic/
    uniform run also checks that the whole-clip choice does not pop the bone.
    """
    q90 = np.array([0.0, 0.0, np.sin(np.pi / 4), np.cos(np.pi / 4)])
    q45 = np.array([0.0, 0.0, np.sin(np.pi / 8), np.cos(np.pi / 8)])
    ident = np.array([0.0, 0.0, 0.0, 1.0])
    rest_local = {
        0: (np.zeros(3), ident, np.array([2.0, 2.0, 2.0])),
        1: (np.array([1.0, 0.0, 0.0]), ident, np.ones(3)),
        2: (np.array([0.0, 1.0, 0.0]), q45, np.ones(3)),
        3: (np.array([0.0, 0.0, 1.0]), ident, np.ones(3)),
        4: (np.array([-1.0, 0.0, 0.0]), q90, np.ones(3)),
    }
    parent_of = {0: None, 1: 0, 2: 0, 3: 1, 4: 0}
    order = [0, 1, 2, 3, 4]
    rest_w = rest_worlds(rest_local, parent_of, order)
    src = {0: compose(np.zeros(3), q90, np.array([3.0, 1.0, 2.0]))}
    src_scale = {0: np.array([3.0, 1.0, 2.0])}
    mapping = {0: {"rest_world": rest_w[0],
                   "rest_scale": np.array([2.0, 2.0, 2.0])}}
    fails = []

    def check(label, value, want):
        if abs(float(value) - want) > 1e-9:
            fails.append(f"{label}: {float(value):.6g}, want {want:g}")

    def worlds(local):
        out = {}
        for b in order:
            p = parent_of.get(b)
            out[b] = out[p] @ local[b] if p is not None else local[b]
        return out

    def growth(local, b):
        return np.linalg.svd(worlds(local)[b][:3, :3]
                             @ np.linalg.inv(rest_w[b][:3, :3]),
                             compute_uv=False)

    def length(local, b):
        w = worlds(local)
        return np.linalg.norm(w[b][:3, 3] - w[parent_of[b]][:3, 3])

    got = retarget_frame_rotational(rest_w, rest_local, parent_of, order,
                                    mapping, src, 1.0, src_scale=src_scale)
    w = worlds(got)

    # The root's animated [3,1,2] on rest 2 is a [1.5,1,0.5] growth. Children 1
    # (0 deg) and 4 (90 deg) line up with its axes and cancel exactly; child 2
    # (45 deg) cannot, so it keeps its rest local scale and inherits. Child 3 is
    # under child 1, whose growth is already gone, so it needs no change either.
    check("parent local scale x", np.linalg.norm(got[0][:3, 0]), 3.0)
    check("parent local scale y", np.linalg.norm(got[0][:3, 1]), 1.0)
    check("parent local scale z", np.linalg.norm(got[0][:3, 2]), 2.0)
    for b in (1, 2, 3, 4):
        check(f"length {b}", length(got, b), 2.0)
    for b, want in ((1, (2.0 / 3.0, 2.0, 1.0)), (4, (2.0, 2.0 / 3.0, 1.0))):
        for ax, value in enumerate(want):
            check(f"canceled child {b} local scale {ax}",
                  np.linalg.norm(got[b][:3, ax]), value)
        check(f"canceled child {b} growth", np.abs(growth(got, b) - 1.0).max(), 0.0)
    for b in (2, 3):
        for ax in range(3):
            check(f"rest-scale child {b} local scale {ax}",
                  np.linalg.norm(got[b][:3, ax]), 1.0)
    check("grandchild growth", np.abs(growth(got, 3) - 1.0).max(), 0.0)
    for axis, want in zip("xyz", (1.5, 1.0, 0.5)):
        check(f"45 deg child inherited growth {axis}", growth(got, 2)["xyz".index(axis)],
              want)

    # Side by side: inheritance against the closest diagonal fit to the older
    # no-inheritance target. The fit is used only when its residual is zero.
    print("[retarget_math] unmatched policy (root growth [1.5 1 0.5], rest world 2):")
    print("  child      inherit world scale    cancel-fit world scale    fit residual  used")
    for b, label in ((1, "0 deg"), (2, "45 deg"), (4, "90 deg")):
        R_c = quat_to_mat(rest_local[b][1])
        R_delta = (rotation_of(src[0][:3, :3])
                   @ rotation_of(rest_w[0][:3, :3]).T)
        s_fit, residual = _local_cancel_scale(src[0][:3, :3], R_delta,
                                              rest_w[b][:3, :3], R_c)
        inherit_sv = np.linalg.svd(
            src[0][:3, :3] @ R_c @ np.diag(rest_local[b][2])
            @ np.linalg.inv(rest_w[b][:3, :3]), compute_uv=False)
        fit_sv = np.linalg.svd(
            src[0][:3, :3] @ R_c @ np.diag(s_fit)
            @ np.linalg.inv(rest_w[b][:3, :3]), compute_uv=False)
        used = ("cancel" if residual <= UNMATCHED_TOL and np.all(s_fit > 0.0)
                else "inherit")
        print(f"  {label:9s}  [{inherit_sv[0]:.3f} {inherit_sv[1]:.3f} {inherit_sv[2]:.3f}]"
              f"          [{fit_sv[0]:.3f} {fit_sv[1]:.3f} {fit_sv[2]:.3f}]"
              f"          {residual:.2e}   {used}")

    # A uniform growth is representable at any orientation, so even the 45-degree
    # child cancels it; with no scale animation at all, nothing changes.
    got_u = retarget_frame_rotational(
        rest_w, rest_local, parent_of, order, mapping,
        {0: compose(np.zeros(3), q90, np.array([3.0, 3.0, 3.0]))}, 1.0,
        src_scale={0: np.array([3.0, 3.0, 3.0])})
    for b in (1, 2, 3, 4):
        check(f"uniform child {b} growth", np.abs(growth(got_u, b) - 1.0).max(), 0.0)
        check(f"uniform child {b} length", length(got_u, b), 2.0)
    for ax in range(3):
        check(f"uniform 45 deg child local scale {ax}",
              np.linalg.norm(got_u[2][:3, ax]), 2.0 / 3.0)
    got_r = retarget_frame_rotational(
        rest_w, rest_local, parent_of, order, mapping,
        {0: compose(np.zeros(3), q90, np.array([2.0, 2.0, 2.0]))}, 1.0,
        src_scale={0: np.array([2.0, 2.0, 2.0])})
    for b in (1, 2, 3, 4):
        for ax in range(3):
            check(f"rotation-only child {b} local scale {ax}",
                  np.linalg.norm(got_r[b][:3, ax]), 1.0)
        check(f"rotation-only child {b} growth", np.abs(growth(got_r, b) - 1.0).max(), 0.0)

    # The parent's animated rotation is 45 degrees, so the target must use the
    # rotation chain, not the polar rotation of the growth. The aligned child
    # still cancels exactly; the polar target would leave a spurious residual.
    got_t = retarget_frame_rotational(
        rest_w, rest_local, parent_of, order, mapping,
        {0: compose(np.zeros(3), q45, np.array([3.0, 1.0, 2.0]))}, 1.0,
        src_scale={0: np.array([3.0, 1.0, 2.0])})
    for ax, want in enumerate((2.0 / 3.0, 2.0, 1.0)):
        check(f"rotated-parent child local scale {ax}",
              np.linalg.norm(got_t[1][:3, ax]), want)
    check("rotated-parent child growth", np.abs(growth(got_t, 1) - 1.0).max(), 0.0)
    check("rotated-parent 45 deg child local scale",
          np.linalg.norm(got_t[2][:3, 0]), 1.0)

    # Child 1 is matched now: its full anisotropic ratio comes back, and its
    # unmatched 0-degree grandchild cancels the accumulated growth exactly.
    mapping[1] = {"rest_world": rest_w[1], "rest_scale": np.ones(3)}
    src_scale[1] = np.array([2.0, 0.5, 1.0])
    src[1] = compose(np.array([1.0, 0.0, 0.0]), q90, np.ones(3))
    got = retarget_frame_rotational(rest_w, rest_local, parent_of, order,
                                    mapping, src, 1.0, src_scale=src_scale)
    w = worlds(got)
    check("matched child length", length(got, 1), 2.0)
    check("matched child local scale x", np.linalg.norm(got[1][:3, 0]), 2.0)
    check("matched child local scale y", np.linalg.norm(got[1][:3, 1]), 0.5)
    check("matched child local scale z", np.linalg.norm(got[1][:3, 2]), 1.0)
    sv = np.linalg.svd(w[1][:3, :3], compute_uv=False)
    for ax, want in enumerate((6.0, 2.0, 0.5)):
        check(f"matched child world scale {ax}", sv[ax], want)
    for ax, want in enumerate((1.0 / 3.0, 4.0, 1.0)):
        check(f"grandchild local scale {ax}", np.linalg.norm(got[3][:3, ax]), want)
    check("grandchild growth", np.abs(growth(got, 3) - 1.0).max(), 0.0)
    check("grandchild length", length(got, 3), 2.0)
    for ax in range(3):
        check(f"matched-root 45 deg child local scale {ax}",
              np.linalg.norm(got[2][:3, ax]), 1.0)

    # A clip-level choice must not pop when the parent's scale crosses uniform.
    # The 45-degree child fits the uniform frames but not the anisotropic one; the
    # per-frame policy cancels at A and C and inherits at B, while the clip-level
    # set (empty here, because B is over budget) keeps the child at rest throughout.
    per_frame, fixed = [], []
    for root_scale in ([3.0, 3.0, 3.0], [3.0, 1.0, 2.0], [3.0, 3.0, 3.0]):
        kwargs = dict(
            rest_w=rest_w, rest_local=rest_local, parent_of=parent_of, order=order,
            mapping=mapping,
            src_world={0: compose(np.zeros(3), q90, np.asarray(root_scale, float))},
            scale=1.0, src_scale={0: np.asarray(root_scale, float)})
        popped = retarget_frame_rotational(cancel_bones=None, **kwargs)
        stable = retarget_frame_rotational(cancel_bones=set(), **kwargs)
        per_frame.append(np.linalg.norm(popped[2][:3, 0]))
        fixed.append(np.linalg.norm(stable[2][:3, 0]))
    check("per-frame 45 deg at uniform A", per_frame[0], 2.0 / 3.0)
    check("per-frame 45 deg at anisotropic B", per_frame[1], 1.0)
    check("per-frame 45 deg at uniform C", per_frame[2], 2.0 / 3.0)
    for k, value in enumerate(fixed):
        check(f"clip-level 45 deg at frame {k}", value, 1.0)

    if fails:
        print("[retarget_math] local scale: FAIL " + "; ".join(fails))
    else:
        print("[retarget_math] local scale: cancellation inside the 1% fit budget "
              "at 0/90 deg and uniform growth; 45 deg keeps rest local scale "
              "(36.5% residual); lengths hold")
        print("[retarget_math] per-clip choice: a 45 deg child stays at rest across "
              "uniform/anisotropic/uniform growth (no cancel/inherit pop)")
    return fails


if __name__ == "__main__":
    raise SystemExit(_selftest())
