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


def _strip_comment(line: str) -> str:
    """Drop a `;` comment that is not inside a quoted string."""
    out, quote = [], None
    for ch in line:
        if quote:
            out.append(ch)
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            out.append(ch)
        elif ch == ";":
            break
        else:
            out.append(ch)
    return "".join(out)


def _split_values(text: str) -> list[str]:
    """Split a comma-separated FBX value list, keeping quoted strings intact."""
    out, buf, quote = [], [], None
    for ch in text:
        if quote:
            buf.append(ch)
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
            buf.append(ch)
        elif ch == ",":
            out.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return [v for v in out if v != ""]


def _ascii_value(tok: str):
    if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "\"'":
        return tok[1:-1].replace('\\"', '"')
    try:
        return int(tok)
    except ValueError:
        pass
    try:
        return float(tok)
    except ValueError:
        return tok


def read_ascii(data: bytes) -> Node:
    """Read an ASCII FBX (6.x or 7.x) into the same tree the binary reader builds.

    ASCII FBX is line oriented: one record per line, `Name: value, value {` opening a
    block, and a lone `}` closing it. A long value list (Key, Matrix) is wrapped over
    several lines with the continuation starting at a comma, so those are joined before
    parsing. Properties are `Property:` in 6.x and `P:` in 7.x; both are kept by their
    own name here and resolved by the caller.
    """
    logical: list[str] = []
    for raw in data.decode("utf-8", "replace").splitlines():
        line = _strip_comment(raw).strip()
        if not line:
            continue
        if line.startswith(",") and logical:
            logical[-1] += line
            continue
        logical.append(line)

    root = Node("<root>")
    stack = [root]
    for line in logical:
        if line == "}":
            if len(stack) > 1:
                stack.pop()
            continue
        opens = line.endswith("{")
        if opens:
            line = line[:-1].rstrip()
        if ":" not in line:
            continue
        name, rest = line.split(":", 1)
        node = Node(name.strip())
        node.props = [_ascii_value(v) for v in _split_values(rest)]
        stack[-1].children.append(node)
        if opens:
            stack.append(node)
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


def _version(root, ver):
    """`7.4` from the binary header, or from FBXHeaderExtension in an ASCII 6.x file."""
    raw = ver
    if raw is None:
        ext = root.first("FBXHeaderExtension")
        node = ext.first("FBXVersion") if ext is not None else None
        if node is not None and node.props:
            raw = node.props[0]
    if raw is None:
        return "?"
    text = str(int(raw))
    minor = text[1:].rstrip("0") or "0"     # 6100 -> 6.1, 7400 -> 7.4
    return f"{text[0]}.{minor}" if len(text) > 1 else text


def _model_name(model):
    """The model's name: props[1] in FBX 7.x, props[0] in FBX 6.x (where props[1] is the type)."""
    if len(model.props) > 2:
        return decode_name(model.props[1])
    return decode_name(model.props[0]) if model.props else "?"


def _model_type(model):
    """`LimbNode`/`Mesh`: props[2] in FBX 7.x, a `Type:` child in FBX 6.x."""
    if len(model.props) > 2:
        return model.props[2]
    if len(model.props) == 2:
        return model.props[1]               # FBX 6.x: Model: "name", "Limb"
    node = model.first("Type")
    return node.props[0] if node is not None and node.props else None


def main(paths):
    for p in paths:
        path = Path(p)
        kind, ver, root = load(path)
        objs = root.first("Objects")
        conns = root.first("Connections")
        print("=" * 100)
        print(f"FILE: {path.name}  |  {kind} FBX {_version(root, ver)}  |  {path.stat().st_size:,} bytes")
        if objs is None:
            print("  !! no Objects node")
            continue
        models = objs.find("Model")
        geoms = objs.find("Geometry")
        deformers = objs.find("Deformer")
        stacks = (objs.find("AnimationStack") or root.first("AnimationStack")
                  or root.first("Definitions"))
        print(f"  Models={len(models)} Geometries={len(geoms)} Deformers={len(deformers)}")
        bones = [m for m in models if _model_type(m) in ("Limb", "LimbNode")]
        meshes = [m for m in models if _model_type(m) == "Mesh"]
        print(f"  LimbNodes/Bones={len(bones)} MeshModels={len(meshes)}")
        takes = root.first("Takes")
        if takes is not None:
            names = [decode_name(t.props[0]) if t.props else "" for t in takes.children]
        elif stacks is not None:
            names = [decode_name(s.props[1]) if len(s.props) > 1 else "" for s in stacks.children]
        else:
            names = []
        if names:
            print("  AnimStacks:", [n or "?" for n in names if n])
        if conns:
            # child model -> parent model (6.x also connects each model to its skin
            # clusters and to Model::Scene; those links are not the hierarchy)
            parents = {}
            model_keys = {m.props[0] for m in models}
            for c in conns.children:
                if c.name not in ("C", "Connect") or len(c.props) < 3 or c.props[0] != "OO":
                    continue
                if c.props[1] in model_keys and c.props[2] in model_keys:
                    parents[c.props[1]] = c.props[2]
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
                nm = _model_name(m).split("::")[-1]
                par = parents.get(mid)
                pname = (_model_name(id2model[par]).split("::")[-1]
                         if par in id2model else "-")
                print("   " + "  " * depth(mid) + f"{nm}   (parent: {pname})")


if __name__ == "__main__":
    args = sys.argv[1:]
    if not args:
        args = sorted(str(p) for p in Path.cwd().glob("*.fbx"))
    if not args:
        raise SystemExit("usage: fbx_probe.py FILE.fbx [FILE.fbx ...]")
    main(args)
