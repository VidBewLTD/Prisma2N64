"""Joint correspondence between an arbitrary Prisma/glTF rig and the SSB64 fighter rig.

Prisma3D names joints however it likes (joint_00..joint_24 in one export, "0".."24"
in another, L_upperarm-style names in a third), and a rig exported from a different
project will not line up with the fighter's joint order at all. The fighter rig is
fixed: joint_00..joint_24 under TransN/XRotN/YRotN.

This matches one skeleton onto the other from geometry and topology alone, so a clip
whose bones share nothing with the target can still be retargeted. Nothing is assumed
about names or ordering. Matching runs in three steps:

  1. find a coarse rigid alignment between the two rigs (Umeyama fit on name-matched
     joints when the names overlap, plus PCA-axis candidates for rigs that share no
     names) and keep whichever candidate scores best,
  2. describe every joint in that aligned frame: hierarchy depth, child count, bone
     direction, relative bone length, offset from the parent, normalised position,
  3. solve the assignment with the Hungarian algorithm, leaving pairs that are too
     poor unmapped rather than forcing a wrong limb.

Bind-pose world matrices come from the skin's inverse bind matrices when present,
which stay correct even when the export was saved in a posed state.

  python3 tools/bone_map.py --source clip.gltf --target work/Adorabat/model.gltf \
      --out work/out/clip.map.json --report

Build the map once from a clip whose rest/bind pose is clean, then reuse the JSON for
every clip of that rig (--map in prisma_retarget.py / convert_prisma_clips.py).
"""
import argparse
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

from prisma_gltf import Gltf, quat_to_mat  # noqa: E402

FIGHTER_JOINTS = [f"joint_{n:02d}" for n in range(25)]
HIDDEN_ROOTS = ["TransN", "XRotN", "YRotN"]

# weights for the per-pair cost; higher = signal matters more
W_DEPTH = 1.2
W_NCHILD = 0.4
W_DIR = 2.0
W_LEN = 0.8
W_REL = 1.0
W_REL_LEN = 0.5
W_POS = 0.3
NAME_BONUS = 1.5
MAX_COST = 4.5          # pairs worse than this are left unmapped

# Decimals kept in a finished map. The same rig mapped under two numpy builds (a phone and
# Blender) agrees to about 14 digits, and that residue is enough to change how the FBX
# exporter reduces keyframes, so the stored numbers are rounded to where both agree.
MAP_DECIMALS = 6


# ------------------------------------------------------------------ rig reading
def joint_candidates(g):
    """Nodes that are plausibly bones: skin joints, else the animated node tree."""
    skin = g.j.get("skins") or []
    if skin:
        return list(dict.fromkeys(skin[0]["joints"]))
    out = []
    if g.anim:
        for ch in g.anim["channels"]:
            ni = ch["target"].get("node")
            if ni is not None and ni not in out:
                out.append(ni)
    if out:
        # a clip only animates the bones it moves; keep the whole chain those bones sit
        # in, or a joint this particular clip leaves alone would vanish from the rig
        anc = []
        for i in out:
            p = g.parent.get(i)
            while p is not None and p not in anc and p not in out:
                anc.append(p)
                p = g.parent.get(p)
        return list(dict.fromkeys(out + anc))
    return [i for i, n in enumerate(g.names)
            if n and (re.fullmatch(r"joint[_\-]?\d+", n) or n.isdigit())]


def _expand_to_rig(g, seed):
    """Grow the candidate set down to the whole subtree of the shallowest candidate, so
    bones this clip never animates still appear (they need a rest, not a track)."""
    out = list(dict.fromkeys(seed))
    seen = set(out)
    # exports can carry a second, near-identical copy of the rig; the seed (skin joints
    # or animated nodes) is the live one, so do not let a duplicate take a slot
    names = {(g.names[i] or "") for i in out}
    roots = [i for i in out if g.parent.get(i) not in seen]
    stack = list(roots)
    while stack:
        i = stack.pop()
        for c in g.nodes[i].get("children") or []:
            n = g.nodes[c]
            if n.get("mesh") is not None or n.get("camera") is not None:
                continue
            stack.append(c)          # walk through candidates already in the set too
            nm = g.names[c] or ""
            if c not in seen and nm not in names:
                seen.add(c)
                names.add(nm)
                out.append(c)
    return out


def _is_container(g, i):
    """An SSB64-style hidden root (TransN/XRotN/YRotN): a rig handle, not a bone."""
    return (g.names[i] or "") in HIDDEN_ROOTS


def _is_tip(g, i):
    """A bone-end marker an exporter appends (`6_end`, `6_end_end`, `24_end_end_end`):
    its name is its parent's name plus one or more `_end`. Not a joint, so it must not
    take a joint slot (markers chain, so being a leaf is not required)."""
    name = g.names[i] or ""
    p = g.parent.get(i)
    if p is None:
        return False
    pn = g.names[p] or ""
    if not pn or not name.startswith(pn):
        return False
    rest = name[len(pn):]
    return rest != "" and rest.replace("_end", "") == ""


def _structural_check(assign, s_nodes, t_bones, s_parent_of, depth_of_bone,
                      t_parent_of=None):
    """A child joint must land on a bone that descends from its parent's bone, or a limb
    was crossed. Depth alone is not enough: two limbs of equal depth can swap.
    Returns the set of row indices that break the rule."""
    bad = set()
    row = {n: r for r, n in enumerate(s_nodes)}
    for r, si in enumerate(s_nodes):
        c = assign[r]
        if c < 0:
            continue
        p = s_parent_of.get(si)
        while p is not None and p not in row:
            p = s_parent_of.get(p)
        if p is None:
            continue
        rc = assign[row[p]]
        if rc < 0:
            continue
        tb, tpb = t_bones[c], t_bones[rc]
        if t_parent_of is None:
            if depth_of_bone[tb] <= depth_of_bone[tpb]:
                bad.add(r)
            continue
        anc, q = set(), t_parent_of.get(tb)
        while q is not None:
            anc.add(q)
            q = t_parent_of.get(q)
        if tpb not in anc:
            bad.add(r)
    return bad


def _rest_world(g, i, memo):
    if i in memo:
        return memo[i]
    t, q, s = g.rest_local(i)
    M = np.eye(4)
    M[:3, :3] = quat_to_mat(q) @ np.diag(s)
    M[:3, 3] = t
    p = g.parent.get(i)
    if p is not None:
        M = _rest_world(g, p, memo) @ M
    memo[i] = M
    return M


def bind_worlds(g, joints):
    """{node: 4x4 bind world}. Prefers inverse bind matrices, falls back to node rests."""
    out = {}
    if g.j.get("skins"):
        try:
            got = g.skin_bind_world(0)
            out = {k: v for k, v in got.items() if k in set(joints)}
        except Exception:                            # noqa: BLE001 - fall back to rests
            out = {}
    memo = dict(out)
    for i in joints:
        if i not in out:
            out[i] = _rest_world(g, i, memo)
    return out


def joint_positions(world, nodes):
    return np.array([world[i][:3, 3] for i in nodes], float)


# ------------------------------------------------------------------ alignment
def umeyama_rotation(a, b):
    """Rotation taking point cloud a onto b (no translation/scale solved)."""
    ha = a - a.mean(axis=0)
    hb = b - b.mean(axis=0)
    cov = hb.T @ ha / max(len(a), 1)
    u, _, vt = np.linalg.svd(cov)
    d = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
    return u @ np.diag([1.0, 1.0, d]) @ vt


def pca_rotations(a, b):
    """Candidate rotations aligning principal axes; signs are ambiguous, so try all."""
    def axes(p):
        _, v = np.linalg.eigh(np.cov((p - p.mean(axis=0)).T))
        return v[:, ::-1]

    va, vb = axes(a), axes(b)
    out = []
    for signs in ((1, 1, 1), (1, -1, -1), (-1, 1, -1), (-1, -1, 1)):
        r = vb @ np.diag(signs) @ va.T
        if np.linalg.det(r) > 0:
            out.append(r)
    return out


def rotate_worlds(world, rot, c_src, c_tgt):
    out = {}
    for i, m in world.items():
        n = np.eye(4)
        n[:3, :3] = rot @ m[:3, :3]
        n[:3, 3] = rot @ (m[:3, 3] - c_src) + c_tgt
        out[i] = n
    return out


# ------------------------------------------------------------------ signatures
def signatures(g, joints, world):
    """Per-joint shape descriptor, scale-normalised by the rig's own size."""
    jset = set(joints)
    children = {i: [c for c in (g.nodes[i].get("children") or []) if c in jset] for i in joints}
    depth = {}
    for i in joints:
        d, p = 0, g.parent.get(i)
        while p is not None and p in jset:
            d += 1
            p = g.parent.get(p)
        depth[i] = d

    pts = np.array([world[i][:3, 3] for i in joints], float)
    lo = pts.min(axis=0)
    height = float(np.linalg.norm(pts.max(axis=0) - lo)) or 1.0

    sig = {}
    for i in joints:
        pos = world[i][:3, 3]
        ch = children[i]
        if ch:
            d = np.mean([world[c][:3, 3] for c in ch], axis=0) - pos
        else:
            p = g.parent.get(i)
            d = (pos - world[p][:3, 3]) if p in world else np.zeros(3)
        ln = float(np.linalg.norm(d))
        direction = d / ln if ln > 1e-9 else np.zeros(3)

        p = g.parent.get(i)
        rpos = world[p][:3, 3] if p is not None and p in world else pos
        r = pos - rpos
        rl = float(np.linalg.norm(r))
        sig[i] = dict(
            depth=depth[i],
            nchild=len(ch),
            dir=direction,
            length=ln / height,
            rel=r / rl if rl > 1e-9 else np.zeros(3),
            rel_len=rl / height,
            pos=(pos - lo) / height,
            world_len=ln,
            name=g.names[i],
        )
    return sig, height


def _name_key(n):
    if not n:
        return None
    s = str(n).strip().lower()
    if s.isdigit():
        return ("num", int(s))
    m = re.fullmatch(r"(?:joint|bone|b|j)[_\-]?(\d+)", s)
    if m:
        return ("num", int(m.group(1)))
    alpha = "".join(c for c in s if c.isalpha())
    return ("txt", alpha) if alpha else None


def pair_cost(a, b, names=True):
    c = 0.0
    c += W_DEPTH * abs(a["depth"] - b["depth"])
    c += W_NCHILD * abs(a["nchild"] - b["nchild"])
    c += W_DIR * (1.0 - float(np.dot(a["dir"], b["dir"])))
    c += W_LEN * abs(math.log((a["length"] + 1e-3) / (b["length"] + 1e-3)))
    c += W_REL * (1.0 - float(np.dot(a["rel"], b["rel"])))
    c += W_REL_LEN * abs(a["rel_len"] - b["rel_len"])
    c += W_POS * float(np.linalg.norm(a["pos"] - b["pos"]))
    ka, kb = _name_key(a["name"]), _name_key(b["name"])
    if names and ka is not None and ka == kb:
        c -= NAME_BONUS
    return max(0.0, c)


def hungarian(cost):
    """Min-cost assignment (O(n^3)); returns a column index per row, -1 if none."""
    a = np.asarray(cost, float)
    n, m = a.shape
    s = max(n, m)
    b = np.full((s, s), 1e6)
    b[:n, :m] = a
    INF = float("inf")
    u = np.zeros(s + 1)
    v = np.zeros(s + 1)
    p = np.zeros(s + 1, dtype=int)
    way = np.zeros(s + 1, dtype=int)
    for i in range(1, s + 1):
        p[0] = i
        j0 = 0
        minv = np.full(s + 1, INF)
        used = np.zeros(s + 1, dtype=bool)
        while True:
            used[j0] = True
            i0 = p[j0]
            delta = INF
            j1 = 0
            for j in range(1, s + 1):
                if not used[j]:
                    cur = b[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j] = cur
                        way[j] = j0
                    if minv[j] < delta:
                        delta = minv[j]
                        j1 = j
            for j in range(s + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while j0:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
    out = [-1] * n
    for j in range(1, s + 1):
        if p[j] and p[j] - 1 < n and j - 1 < m:
            out[p[j] - 1] = j - 1
    return out


def _ancestors(g, node):
    """Nodes above `node`, nearest first."""
    out, p = [], g.parent.get(node)
    while p is not None:
        out.append(p)
        p = g.parent.get(p)
    return out


def _name_seed(s_nodes, s_names, t_bones):
    """Pair by joint number where both sides number joints the same way (`7` <->
    `joint_07`). Only a starting point for the structural repair: bones with an
    ambiguous or foreign numbering stay unmatched here and the solver places them."""
    by_key = {}
    for r, si in enumerate(s_nodes):
        k = _name_key(s_names[si])
        if k is not None:
            by_key.setdefault(k, []).append(r)
    out = [-1] * len(s_nodes)
    used = set()
    for c, b in enumerate(t_bones):
        rows = by_key.get(_name_key(b)) or []
        if len(rows) != 1:                    # missing or duplicated number: not a hint
            continue
        r = rows[0]
        if r in used:
            continue
        out[r] = c
        used.add(r)
    return out


def _complete_seed(seed, cost):
    """Named joints keep their bone and the rest take the cheapest bone still free, so a
    numbering that names only some of the joints still anchors the ones it does name."""
    out = list(seed)
    used = {c for c in out if c >= 0}
    rows = [r for r, c in enumerate(out) if c < 0]
    cols = [c for c in range(cost.shape[1]) if c not in used]
    if rows and cols:
        sub = np.asarray(cost, float)[np.ix_(rows, cols)]
        pick = hungarian(sub)
        for i, r in enumerate(rows):
            out[r] = cols[pick[i]] if pick[i] >= 0 else -1
    return out


def _solve_structured(cost, assign, s_nodes, t_bones, s_parent_of, depth_of_bone,
                      t_parent_of=None, seed=None, rounds=60):
    """Repair crossed limbs by swapping joints, not by dropping them.

    Two arms of equal depth can trade places when their shapes are near-identical, which
    costs nothing to the assignment but puts a joint on the wrong branch. Swapping two
    assigned joints keeps the solution a permutation and lets the joint that belongs on
    a bone trade places with the one that landed there. Only pairs still crossed after
    the search are left unmapped.
    """
    n = len(s_nodes)

    def score(a):
        bad = _structural_check(a, s_nodes, t_bones, s_parent_of, depth_of_bone,
                                t_parent_of)
        total = sum(cost[r, c] for r, c in enumerate(a) if c >= 0)
        return (len(bad), total), bad

    starts = [list(assign)]
    if seed is not None and any(c >= 0 for c in seed):
        starts.append(_complete_seed(seed, cost))
    best, bad = None, None
    for s in starts:
        sc, bd = score(s)
        if best is None or sc < best:
            best, bad, assign = sc, bd, s
    for _ in range(rounds):
        if not bad:
            break
        improved = False
        for r1 in range(n):
            for r2 in range(r1 + 1, n):
                if assign[r1] < 0 or assign[r2] < 0:
                    continue
                assign[r1], assign[r2] = assign[r2], assign[r1]
                cand, cand_bad = score(assign)
                if cand < best:
                    best, bad, improved = cand, cand_bad, True
                else:
                    assign[r1], assign[r2] = assign[r2], assign[r1]
        if not improved:
            break
    for r in bad:
        assign[r] = -1
    return assign


def _consistent_pairs(seed, s_nodes, t_bones, s_parent_of, depth_of_bone, t_parent_of):
    """The name pairs that do not contradict the skeleton.

    A pair sitting on the wrong branch is dropped and the rest are re-checked, so a numbering
    that is merely incomplete keeps every pair it can vouch for, while a permuted one loses
    the pairs that disagree and keeps nothing worth trusting.
    """
    out = list(seed)
    claims = {}
    for c in out:
        if c >= 0:
            claims[c] = claims.get(c, 0) + 1
    for r, c in enumerate(out):
        if c >= 0 and claims[c] > 1:          # one bone cannot be two joints
            out[r] = -1
    for _ in range(len(out)):
        bad = _structural_check(out, s_nodes, t_bones, s_parent_of, depth_of_bone,
                                t_parent_of)
        if not bad:
            break
        for r in bad:
            out[r] = -1
    return {r: c for r, c in enumerate(out) if c >= 0}


def _solve(s_sig, s_nodes, t_sig, t_nodes, names=True):
    """Cost matrix + assignment for one candidate alignment."""
    cost = np.zeros((len(s_nodes), len(t_nodes)))
    for r, si in enumerate(s_nodes):
        for c, tj in enumerate(t_nodes):
            cost[r, c] = pair_cost(s_sig[si], t_sig[tj], names)
    assign = hungarian(cost)
    total = sum(cost[r, c] for r, c in enumerate(assign) if c >= 0)
    return cost, assign, total


def build_map(source_path, target_path):
    """Match every fighter joint to a joint of the source rig. Returns the map dict."""
    src = Gltf(source_path)
    tgt = Gltf(target_path)

    t_joints = [i for i in joint_candidates(tgt) if (tgt.names[i] or "") in FIGHTER_JOINTS]
    if len(t_joints) != len(FIGHTER_JOINTS):
        raise SystemExit(f"target {target_path}: found {len(t_joints)} of 25 fighter joints")
    t_world = bind_worlds(tgt, t_joints)
    t_sig, _ = signatures(tgt, t_joints, t_world)
    t_bones = [tgt.names[i] for i in t_joints]

    raw = joint_candidates(src)
    if not raw:
        raise SystemExit(f"source {source_path}: no joints found")
    # Containers must not compete for a joint slot, or an extra node shifts a limb chain.
    raw = _expand_to_rig(src, raw)
    s_joints = [i for i in raw if not _is_container(src, i) and not _is_tip(src, i)]
    if not s_joints:
        raise SystemExit(f"source {source_path}: only container nodes found")

    s_world = bind_worlds(src, s_joints)
    s_pts = joint_positions(s_world, s_joints)
    t_pts = joint_positions(t_world, t_joints)
    c_src, c_tgt = s_pts.mean(axis=0), t_pts.mean(axis=0)

    depth_of_bone = {t_bones[c]: t_sig[tj]["depth"] for c, tj in enumerate(t_joints)}
    t_parent_name = {}
    for i in t_joints:
        p = tgt.parent.get(i)
        while p is not None and (tgt.names[p] or "") not in FIGHTER_JOINTS:
            p = tgt.parent.get(p)
        t_parent_name[tgt.names[i]] = tgt.names[p] if p is not None else None
    seed = _name_seed(s_joints, src.names, t_bones)

    # Joint numbers have to agree with the skeleton before they may count for anything. A
    # permuted numbering pairs each joint with a bone on another branch, and its bonus then
    # pulls the solve toward the wrong limb, so that rig is matched on shape alone. An
    # incomplete but consistent numbering (some joints unnamed) still earns its bonus.
    keep = _consistent_pairs(seed, s_joints, t_bones, src.parent, depth_of_bone, t_parent_name)
    names_ok = len(keep) == sum(1 for c in seed if c >= 0)

    # Candidate alignments: none, one derived from matching names, and PCA axes.
    cands = [np.eye(3)]
    by_name = {src.names[i]: i for i in s_joints}
    pairs = [(by_name[b], tgt.by_name[b]) for b in t_bones if b in by_name]
    if len(pairs) >= 4:
        cands.append(umeyama_rotation(np.array([s_world[a][:3, 3] for a, _ in pairs]),
                                      np.array([t_world[b][:3, 3] for _, b in pairs])))
    cands.extend(pca_rotations(s_pts, t_pts))

    best = None
    for rot in cands:
        sw = rotate_worlds(s_world, rot, c_src, c_tgt) if not np.allclose(rot, np.eye(3)) \
            else s_world
        sig, _ = signatures(src, s_joints, sw)
        cost, assign, total = _solve(sig, s_joints, t_sig, t_joints, names_ok)
        if best is None or total < best[0]:
            best = (total, rot, sw, sig, cost, assign)
    _, align, s_aligned, s_sig, cost, assign = best

    # A numbering that agrees with the skeleton is a real correspondence rather than a
    # coincidence, so its pairs are held past MAX_COST: a character with different limb
    # proportions still has the fighter's skeleton, and its high shape cost is proportion,
    # not a different rig. The pairs themselves earn that, so a partial numbering keeps the
    # exemption for the joints it does name; a permuted one earns nothing and never escapes
    # the cap.
    trusted = keep if names_ok else {}
    assign = _solve_structured(cost, assign, s_joints, t_bones, src.parent, depth_of_bone,
                               t_parent_name, seed=seed if names_ok else None)

    bones = {}
    unmapped = []
    scale_samples = []
    for r, si in enumerate(s_joints):
        c = assign[r]
        if c < 0 or (cost[r, c] > MAX_COST and trusted.get(r) != c):
            continue
        bone = t_bones[c]
        alt = min((cost[r, k] for k in range(len(t_joints)) if k != c), default=None)
        # store the rig as authored (un-rotated); `align` converts its displacement later
        if si in src.parent and src.parent[si] in s_world:
            loc = np.linalg.inv(s_world[src.parent[si]]) @ s_world[si]
        else:
            loc = s_world[si]
        bones[bone] = dict(
            node=si,
            name=s_sig[si]["name"],
            rest_world=[[float(x) for x in row] for row in s_world[si]],
            rest_local=[[float(x) for x in row] for row in loc],
            cost=round(float(cost[r, c]), 4),
            alt=None if alt is None else round(float(alt), 4),
        )
        if s_sig[si]["world_len"] > 1e-6 and t_sig[t_joints[c]]["world_len"] > 1e-6:
            scale_samples.append(t_sig[t_joints[c]]["world_len"] / s_sig[si]["world_len"])

    for b in t_bones:
        if b not in bones:
            unmapped.append(b)

    for b in HIDDEN_ROOTS:
        if b not in tgt.by_name:
            continue
        bones[b] = dict(node=None, name=b, rest_world=np.eye(4).tolist(),
                        rest_local=None, cost=0.0, alt=None, hidden=True)

    # The hidden roots take the source's ancestor chain above its root joint, outermost
    # first: adorabat -> TransN, TopJoint -> XRotN. This replaces the old hardcoded
    # ROOT_MAP so it follows whatever the source rig calls its containers.
    if "joint_00" in bones:
        chain = _ancestors(src, bones["joint_00"]["node"])[::-1]
        for depth, name in enumerate(HIDDEN_ROOTS):
            if depth >= len(chain):
                break
            i = chain[depth]
            bones[name].update(node=i, name=src.names[i])
            if i in s_world:
                bones[name]["rest_world"] = [[float(x) for x in row] for row in s_world[i]]
                p = src.parent.get(i)
                loc = np.linalg.inv(s_world[p]) @ s_world[i] if p in s_world else s_world[i]
                bones[name]["rest_local"] = [[float(x) for x in row] for row in loc]

    scale = float(np.median(scale_samples)) if scale_samples else 1.0
    return _quantise(dict(
        version=1,
        source=_repo_path(source_path),
        target=_repo_path(target_path),
        scale=scale,
        align=[[float(x) for x in row] for row in align],
        bones=bones,
        unmapped=unmapped,
    ))


def _quantise(obj):
    """Round every number in a map so the same rig yields the same map everywhere."""
    if isinstance(obj, float):
        return round(obj, MAP_DECIMALS)
    if isinstance(obj, dict):
        return {k: _quantise(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_quantise(v) for v in obj]
    return obj


def _repo_path(path):
    """The path a map records: relative to the repo when the file lives inside it.

    A map must not carry the absolute paths of the machine that built it - the same rig
    is mapped on a phone and in Blender, and both write maps back into the repo - so the
    recorded paths are repo-relative with forward slashes.
    """
    root = os.path.dirname(HERE)
    full = os.path.abspath(path)
    try:
        rel = os.path.relpath(full, root)
    except ValueError:            # a different drive on Windows: nothing relative to say
        return full
    if rel == os.pardir or rel.startswith(os.pardir + os.sep):
        return full
    return rel.replace(os.sep, "/")


def load(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def mapping_for_retarget(map_obj):
    """{bone: {"node", "rest_world"}} for the bones that have a source joint."""
    out = {}
    for bone, v in (map_obj.get("bones") or {}).items():
        if not v or v.get("node") is None:
            continue
        out[bone] = dict(node=int(v["node"]),
                         rest_world=np.asarray(v["rest_world"], float))
    return out


def alignment(map_obj):
    a = map_obj.get("align")
    return np.asarray(a, float) if a else np.eye(3)


def report(map_obj, stream=sys.stdout):
    bones = map_obj["bones"]
    print(f"source: {map_obj['source']}")
    print(f"target: {map_obj['target']}")
    print(f"scale : {map_obj['scale']:.4f} (source units -> game units)")
    al = alignment(map_obj)
    ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(al)) - 1.0) / 2.0))))
    print(f"align : {ang:.1f} deg between the two rigs")
    print(f"{'fighter bone':13} {'source joint':24} {'cost':>6} {'alt':>6}")
    rows = [(b, v) for b, v in bones.items() if v and not v.get("hidden")]
    rows.sort(key=lambda kv: FIGHTER_JOINTS.index(kv[0]) if kv[0] in FIGHTER_JOINTS else 99)
    for bone, v in rows:
        alt = "-" if v.get("alt") is None else f"{v['alt']:.2f}"
        weak = v.get("alt") is not None and v["alt"] < 2.0 and v["alt"] - v["cost"] < 0.35
        print(f"{bone:13} {str(v['name']):24} {v['cost']:6.2f} {alt:>6}"
              f"{'  <-- weak' if weak else ''}", file=stream)
    for bone, v in bones.items():
        if v and v.get("hidden") and v.get("node") is not None:
            print(f"{bone:13} {str(v['name']):24} {'root':>6} {'':>6}", file=stream)
    if map_obj["unmapped"]:
        print(f"unmapped: {', '.join(map_obj['unmapped'])}", file=stream)


def _selftest():
    """Renamed and reoriented rigs must still recover the correspondence."""
    model = os.path.abspath(os.path.join(HERE, "..", "work", "Adorabat", "model.gltf"))
    if not os.path.exists(model):
        print("[bone_map] no model.gltf to test with")
        return 1
    ok = True

    direct = build_map(model, model)
    bad = [b for b in FIGHTER_JOINTS if direct["bones"].get(b, {}).get("node") is None]
    print(f"[bone_map] identity rig: {25 - len(bad)}/25 joints mapped")
    ok = ok and not bad

    base = json.load(open(model, encoding="utf-8"))
    junk = {"joint_%02d" % i: f"node_{23 - i}_x" for i in range(25)}
    for n in base["nodes"]:
        if n.get("name") in junk:
            n["name"] = junk[n["name"]]
    tmp = os.path.join(os.path.dirname(model), ".renamed_selftest.gltf")
    json.dump(base, open(tmp, "w", encoding="utf-8"))
    try:
        ren = build_map(tmp, model)
    finally:
        os.remove(tmp)
    wrong = [b for b in FIGHTER_JOINTS
             if not ren["bones"].get(b) or ren["bones"][b].get("name") != junk[b]]
    print(f"[bone_map] fully renamed rig: {25 - len(wrong)}/25 joints recovered")
    ok = ok and not wrong

    # rotate the whole rig 180 degrees about up: transform only the top-level nodes,
    # so every descendant inherits exactly one global rotation
    rot = np.array([[-1.0, 0, 0], [0, 1.0, 0], [0, 0, -1.0]])
    spin = json.load(open(model, encoding="utf-8"))
    from prisma_gltf import mat_to_quat
    has_parent = {c for n in spin["nodes"] for c in n.get("children", [])}
    for i, n in enumerate(spin["nodes"]):
        if i in has_parent:
            continue
        t = np.array(n.get("translation", [0, 0, 0]), float)
        n["translation"] = [float(x) for x in (rot @ t)]
        n["rotation"] = [float(x) for x in mat_to_quat(rot @ quat_to_mat(n.get("rotation", [0, 0, 0, 1])))]
    spin.pop("skins", None)     # like a Prisma clip: the rig is carried by the nodes
    tmp = os.path.join(os.path.dirname(model), ".spun_selftest.gltf")
    json.dump(spin, open(tmp, "w", encoding="utf-8"))
    try:
        spun = build_map(tmp, model)
        al = alignment(spun)
        ang = math.degrees(math.acos(max(-1.0, min(1.0, (float(np.trace(al)) - 1.0) / 2.0))))
        missed = [b for b in FIGHTER_JOINTS if spun["bones"].get(b, {}).get("node") is None]
    finally:
        os.remove(tmp)
    print(f"[bone_map] rotated-180 rig: {25 - len(missed)}/25 joints mapped, "
          f"detected alignment {ang:.0f} deg")
    ok = ok and not missed and ang > 170.0

    print(f"[bone_map] selftest {'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", help="glTF with the rig to map from")
    ap.add_argument("--target", default=os.path.join(HERE, "..", "work", "Adorabat", "model.gltf"),
                    help="glTF with the SSB64 fighter rig")
    ap.add_argument("--out", help="write the mapping JSON here")
    ap.add_argument("--report", action="store_true", help="print the mapping table")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    if args.selftest:
        raise SystemExit(_selftest())
    if not args.source:
        ap.error("--source is required")

    m = build_map(args.source, args.target)
    if args.report or not args.out:
        report(m)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as fh:
            json.dump(m, fh, indent=1)
        print(f"[bone_map] wrote {args.out}")


if __name__ == "__main__":
    main()
