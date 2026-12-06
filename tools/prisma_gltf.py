"""Minimal glTF reader: accessors, node rest transforms, animation sampling.

Pure Python + numpy so it runs both in the system Python and inside Blender.
"""
import base64
import json
import os
import struct

import numpy as np

_CT = {5120: ("b", 1), 5121: ("B", 1), 5122: ("h", 2), 5123: ("H", 2), 5125: ("I", 4), 5126: ("f", 4)}
_NC = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4, "MAT4": 16}


def quat_to_mat(q):
    x, y, z, w = q
    n = x * x + y * y + z * z + w * w
    if n < 1e-12:
        return np.eye(3)
    s = 2.0 / n
    xx, yy, zz = x * x * s, y * y * s, z * z * s
    xy, xz, yz = x * y * s, x * z * s, y * z * s
    wx, wy, wz = w * x * s, w * y * s, w * z * s
    return np.array([
        [1 - (yy + zz), xy - wz, xz + wy],
        [xy + wz, 1 - (xx + zz), yz - wx],
        [xz - wy, yz + wx, 1 - (xx + yy)],
    ])


def mat_to_quat(m):
    """3x3 rotation -> xyzw quaternion (largest-component method)."""
    t = np.trace(m)
    if t > 0:
        s = np.sqrt(t + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w])
    q /= np.linalg.norm(q)
    return q


def quat_slerp(a, b, t):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    d = float(np.dot(a, b))
    if d < 0:
        b = -b
        d = -d
    if d > 0.9995:
        q = a + t * (b - a)
        n = np.linalg.norm(q)
        return q / n
    th0 = np.arccos(np.clip(d, -1.0, 1.0))
    th = th0 * t
    s0 = np.sin(th0 - th) / np.sin(th0)
    s1 = np.sin(th) / np.sin(th0)
    return s0 * a + s1 * b


class Gltf:
    def __init__(self, path):
        self.path = path
        self.dir = os.path.dirname(os.path.abspath(path))
        self.j = j = json.load(open(path, encoding="utf-8"))
        self.nodes = j.get("nodes", [])
        self.names = [n.get("name") for n in self.nodes]
        self.parent = {c: i for i, n in enumerate(self.nodes) for c in n.get("children", [])}
        self.by_name = {n.get("name"): i for i, n in enumerate(self.nodes)}
        self._buf = {}
        self._acc = {}                   # accessors are immutable: decode each once
        self._chan = {}                  # (animation, node) -> samplers, decoded once
        self.anim = (j.get("animations") or [None])[0]

    def buffer(self, i):
        if i not in self._buf:
            b = self.j["buffers"][i]
            uri = b.get("uri")
            if uri is None:
                raise ValueError("GLB buffers not supported")
            if uri.startswith("data:"):
                raw = base64.b64decode(uri.split(",", 1)[1])
            else:
                raw = open(os.path.join(self.dir, uri), "rb").read()
            self._buf[i] = raw
        return self._buf[i]

    def accessor(self, idx):
        if idx in self._acc:
            return self._acc[idx]
        acc = self.j["accessors"][idx]
        n = acc["count"]
        ncomp = _NC[acc["type"]]
        fmt, size = _CT[acc["componentType"]]
        if "bufferView" not in acc:
            out = np.zeros((n, ncomp))
        else:
            bv = self.j["bufferViews"][acc["bufferView"]]
            raw = self.buffer(bv["buffer"])
            start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
            stride = bv.get("byteStride") or (ncomp * size)
            out = np.empty((n, ncomp), float)
            for k in range(n):
                off = start + k * stride
                vals = struct.unpack_from("<" + fmt * ncomp, raw, off)
                out[k] = vals
        self._acc[idx] = out
        return out

    def rest_local(self, i):
        n = self.nodes[i]
        t = np.array(n.get("translation", [0, 0, 0]), float)
        q = np.array(n.get("rotation", [0, 0, 0, 1]), float)
        s = np.array(n.get("scale", [1, 1, 1]), float)
        return t, q, s

    def channels_for_node(self, ni):
        """{path: sampler} for node index ni in the first animation."""
        a = self.anim
        key = (id(a), ni)
        if key in self._chan:
            return self._chan[key]
        out = {}
        if a:
            for ch in a["channels"]:
                if ch["target"].get("node") == ni:
                    out[ch["target"]["path"]] = a["samplers"][ch["sampler"]]
        self._chan[key] = out
        return out

    def channels(self, node_name):
        """{path: sampler} for the last node of this name (use channels_for_node for duplicates)."""
        return self.channels_for_node(self.by_name[node_name])

    def is_animated(self, ni):
        return bool(self.channels_for_node(ni))

    def sample(self, sampler, t):
        tin = self.accessor(sampler["input"])[:, 0]
        vout = self.accessor(sampler["output"])
        interp = sampler.get("interpolation", "LINEAR")
        if t <= tin[0]:
            v = vout[0]
        elif t >= tin[-1]:
            v = vout[-1]
        else:
            k = int(np.searchsorted(tin, t, side="right") - 1)
            k = min(k, len(tin) - 2)
            u = (t - tin[k]) / (tin[k + 1] - tin[k]) if tin[k + 1] > tin[k] else 0.0
            if interp == "STEP":
                v = vout[k]
            elif interp == "CUBICSPLINE":
                # tangent m0 is in the same 3-float layout; approximate with the segment
                # (Prisma exports LINEAR, this is only a fallback)
                p0, p1 = vout[k * 3], vout[k * 3 + 2]
                v = p0 + u * (p1 - p0)
            else:
                v = vout[k] * (1 - u) + vout[k + 1] * u
        return v

    def local_at(self, i, t):
        """Animated local (t, q, s) of node i at time t."""
        rt, rq, rs = self.rest_local(i)
        ch = self.channels_for_node(i)
        if "translation" in ch:
            rt = np.array(self.sample(ch["translation"], t), float)
        if "rotation" in ch:
            # slerp the quaternion track
            s = ch["rotation"]
            tin = self.accessor(s["input"])[:, 0]
            vout = self.accessor(s["output"])
            if t <= tin[0]:
                rq = vout[0]
            elif t >= tin[-1]:
                rq = vout[-1]
            else:
                k = int(np.searchsorted(tin, t, side="right") - 1)
                k = min(k, len(tin) - 2)
                u = (t - tin[k]) / (tin[k + 1] - tin[k]) if tin[k + 1] > tin[k] else 0.0
                rq = quat_slerp(vout[k], vout[k + 1], u)
        if "scale" in ch:
            rs = np.array(self.sample(ch["scale"], t), float)
        return np.array(rt, float), np.array(rq, float), np.array(rs, float)

    def world_at(self, i, t):
        rt, q, s = self.local_at(i, t)
        M = np.eye(4)
        M[:3, :3] = quat_to_mat(q) @ np.diag(s)
        M[:3, 3] = rt
        if i in self.parent:
            M = self.world_at(self.parent[i], t) @ M
        return M

    def duration(self):
        a = self.anim
        if not a:
            return 0.0
        return max(float(self.accessor(s["input"])[:, 0].max()) for s in a["samplers"])

    def skin_bind_world(self, skin_index=0):
        """{node: world bind matrix} from the skin's inverseBindMatrices (mesh space)."""
        sk = self.j["skins"][skin_index]
        ibm = self.accessor(sk["inverseBindMatrices"])
        world = {}
        for k, node in enumerate(sk["joints"]):
            M = ibm[k].reshape(4, 4).T          # glTF matrices are column-major
            try:
                world[node] = np.linalg.inv(M)
            except np.linalg.LinAlgError:
                world[node] = np.eye(4)
        return world

    def skin_bind_local(self, name, skin_index=0):
        """Bind-pose local matrix of the node called name, from the skin's inverse bind matrices."""
        node = next((i for i, n in enumerate(self.names) if n == name), None)
        if node is None:
            return None
        world = self.skin_bind_world(skin_index)
        if node not in world:
            return None
        p = self.parent.get(node)
        if p in world:
            return np.linalg.inv(world[p]) @ world[node]
        return world[node]
