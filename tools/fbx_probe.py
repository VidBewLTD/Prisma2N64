"""Minimal FBX reader/probe (binary 7.x + ASCII) used to inspect rigs before conversion."""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Node:
    name: str
    props: list = field(default_factory=list)
    children: list["Node"] = field(default_factory=list)

    def find(self, name):
        return [c for c in self.children if c.name == name]

    def first(self, name):
        for c in self.children:
            if c.name == name:
                return c
        return None


class _Reader:
    def __init__(self, data: bytes):
        self.d = data
        self.p = 0

    def u8(self):
        v = self.d[self.p]
        self.p += 1
        return v

    def u32(self):
        v = struct.unpack_from("<I", self.d, self.p)[0]
        self.p += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.d, self.p)[0]
        self.p += 8
        return v

    def i32(self):
        v = struct.unpack_from("<i", self.d, self.p)[0]
        self.p += 4
        return v

    def i64(self):
        v = struct.unpack_from("<q", self.d, self.p)[0]
        self.p += 8
        return v

    def f32(self):
        v = struct.unpack_from("<f", self.d, self.p)[0]
        self.p += 4
        return v

    def f64(self):
        v = struct.unpack_from("<d", self.d, self.p)[0]
        self.p += 8
        return v

    def bytes(self, n):
        v = self.d[self.p:self.p + n]
        self.p += n
        return v


def _read_prop(r: _Reader):
    t = chr(r.u8())
    if t == "Y":
        return struct.unpack("<h", r.bytes(2))[0]
    if t == "C":
        return bool(r.u8())
    if t == "I":
        return r.i32()
    if t == "F":
        return r.f32()
    if t == "D":
        return r.f64()
    if t == "L":
        return r.i64()
    if t in "fdlib":
        n = r.u32()
        enc = r.u32()
        nbytes = r.u32()  # FBX SDK always writes the payload byte length
        size = {"f": 4, "d": 8, "l": 8, "i": 4, "b": 1}[t]
        if enc == 0 and nbytes != n * size:
            raise ValueError(f"array type {t} count {n} declares {nbytes} bytes at {r.p}")
        raw = r.bytes(nbytes)
        if enc == 0:
            fmt = {"f": "f", "d": "d", "l": "q", "i": "i", "b": "b"}[t]
            return list(struct.unpack("<" + fmt * n, raw))
        import zlib
        try:
            raw = zlib.decompress(raw)
        except zlib.error as exc:
            raise ValueError(f"array type {t} count {n} enc {enc} at offset {r.p - n * size} bad zlib: {exc}") from exc
        fmt = {"f": "f", "d": "d", "l": "q", "i": "i", "b": "b"}[t]
        return list(struct.unpack("<" + fmt * n, raw))
    if t == "S":
        n = r.u32()
        return r.bytes(n).decode("utf-8", "replace")
    if t == "R":
        n = r.u32()
        return r.bytes(n)
    raise ValueError(f"unknown property type {t!r} at {r.p} (file is probably ASCII FBX)")


def read_binary(data: bytes) -> tuple[int, Node]:
    r = _Reader(data)
    if not data.startswith(b"Kaydara FBX Binary"):
        raise ValueError("not a binary FBX")
    r.p = 23
    version = r.u32()
    big = version >= 7500

    def read_node():
        if big:
            end, nprops, plen = r.u64(), r.u64(), r.u64()
            nlen = r.u8()
        else:
            end, nprops, plen = r.u32(), r.u32(), r.u32()
            nlen = r.u8()
        if end == 0:
            return None
        name = r.bytes(nlen).decode("ascii", "replace")
        node = Node(name)
        for _ in range(nprops):
            node.props.append(_read_prop(r))
        while r.p < end:
            child = read_node()
            if child is None:
                break
            node.children.append(child)
        r.p = end
        return node

    root = Node("<root>")
    stack = []

    def read_node():
        start = r.p
        if big:
            end, nprops, plen = r.u64(), r.u64(), r.u64()
            nlen = r.u8()
        else:
            end, nprops, plen = r.u32(), r.u32(), r.u32()
            nlen = r.u8()
        if end == 0:
            return None
        name = r.bytes(nlen).decode("ascii", "replace")
        stack.append(name)
        node = Node(name)
        try:
            for _i in range(nprops):
                try:
                    node.props.append(_read_prop(r))
                except Exception as exc:
                    raise ValueError(f"node {'/'.join(stack)} at {start} prop {_i}/{nprops} offset {r.p}: {exc}") from exc
            while r.p < end:
                child = read_node()
                if child is None:
                    break
                node.children.append(child)
        finally:
            stack.pop()
        r.p = end
        return node

    while r.p < len(data):
        child = read_node()
        if child is None:
            break
        root.children.append(child)
    return version, root


def read_ascii(data: bytes) -> Node:
    import re
    text = data.decode("utf-8", "replace")
    tokens = re.findall(r'"(?:[^"\\]|\\.)*"|[{}]|[^\s{}"]+', text)
    pos = 0

    def parse_obj(stop_at_brace=False):
        nonlocal pos
        out = []
        while pos < len(tokens):
            tok = tokens[pos]
            pos += 1
            if tok == "}":
                return out
            if tok == "{":
                out.append(parse_obj(True))
            else:
                out.append(tok)
        return out

    raw = parse_obj()
    # ASCII FBX: [Name, prop, prop, { children }]
    def conv(x):
        if isinstance(x, list) and x and isinstance(x[0], str) and not x[0].startswith('"'):
            n = Node(x[0])
            for item in x[1:]:
                if isinstance(item, list):
                    n.children.append(conv(item))
                else:
                    n.props.append(item)
            return n
        if isinstance(x, list):
            return [conv(i) for i in x]
        return x

    root = Node("<root>")
    for item in raw:
        if isinstance(item, list):
            root.children.append(conv(item))
    return root


def load(path: Path) -> tuple[str, int | None, Node]:
    data = path.read_bytes()
    if data.startswith(b"Kaydara FBX Binary"):
        v, root = read_binary(data)
        return "binary", v, root
    return "ascii", None, read_ascii(data)


def decode_name(prop) -> str:
    # Model names are "Name\x00\x01Class" in FBX 7.x
    if isinstance(prop, bytes):
        try:
            prop = prop.decode("utf-8", "replace")
        except Exception:
            return repr(prop)
    if not isinstance(prop, str):
        return str(prop)
    return prop.split("\x00")[0]


def main(paths):
    for p in paths:
        path = Path(p)
        kind, ver, root = load(path)
        objs = root.first("Objects")
        conns = root.first("Connections")
        print("=" * 100)
        print(f"FILE: {path.name}  |  {kind} FBX 7.{ver}  |  {path.stat().st_size:,} bytes")
        if objs is None:
            print("  !! no Objects node")
            continue
        models = objs.find("Model")
        geoms = objs.find("Geometry")
        deformers = objs.find("Deformer")
        stacks = root.first("AnimationStack")
        print(f"  Models={len(models)} Geometries={len(geoms)} Deformers={len(deformers)}")
        bones = [m for m in models if len(m.props) > 2 and m.props[2] == "LimbNode"]
        meshes = [m for m in models if len(m.props) > 2 and m.props[2] == "Mesh"]
        print(f"  LimbNodes/Bones={len(bones)} MeshModels={len(meshes)}")
        if stacks:
            print("  AnimStacks:", [decode_name(s.props[1]) if len(s.props) > 1 else "?" for s in stacks.children])
        if conns:
            # map id -> children ids for hierarchy
            parents = {}
            for c in conns.children:
                if c.name == "C" and len(c.props) >= 3 and c.props[0] == "OO":
                    parents[c.props[2]] = c.props[1]
            id2model = {m.props[0]: m for m in models}
            print("  --- bone hierarchy ---")
            def depth(mid):
                d = 0
                while mid in parents and parents[mid] in id2model:
                    mid = parents[mid]
                    d += 1
                return d
            for m in bones:
                mid = m.props[0]
                nm = decode_name(m.props[1])
                par = parents.get(mid)
                pname = decode_name(id2model[par].props[1]) if par in id2model else "-"
                print("   " + "  " * depth(mid) + f"{nm}   (parent: {pname})")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = [str(p) for p in Path(r"C:\Users\Bluey\Downloads\smash bros stuff").glob("*.fbx")]
    main(args)
