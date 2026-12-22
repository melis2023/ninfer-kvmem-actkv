"""Binary package directory. The physical map is independent of tensor codecs."""

from __future__ import annotations

import hashlib
import json
import struct
import zlib
from bisect import bisect_right
from copy import deepcopy
from dataclasses import dataclass

from .schema import ArtifactError, _nonfinite, _unique_members, integer, parse_directory

MAGIC = b"NINFER\0\4"
PART_MAGIC = b"NINPRT\0\4"
HEADER = struct.Struct("<IIII")
SECTION = struct.Struct("<IIQQ")
OBJECT = struct.Struct("<IIIIIIQQQ")
FILE = struct.Struct("<IQ")
BINDING = struct.Struct("<III")
PART = struct.Struct("<IQQ")
USE = struct.Struct("<IIIII")
PROFILE_REF = struct.Struct("<II")
EXTENT = struct.Struct("<QQQII")
U64 = struct.Struct("<Q")
U32 = struct.Struct("<I")
POLICIES = (None, "A16Only", "AllowA8", "AllowA4")
REQUIRED = frozenset(range(1, 12))


def canonical(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        allow_nan=False,
        separators=(",", ":"),
    ).encode()


@dataclass(frozen=True, slots=True)
class Extent:
    logical: int
    physical: int
    size: int
    block: int = 0
    stride: int = 0

    @property
    def stored(self):
        if not self.block:
            return self.size
        return (self.size + self.block - 1) // self.block * self.stride

    def encode(self):
        return EXTENT.pack(
            self.logical, self.physical, self.size, self.block, self.stride
        )


class Storage:
    """Map a dense logical byte stream onto disjoint file ranges or padded pages."""

    def __init__(self, extents=()):
        self.extents = tuple(extents)
        self.starts = [x.logical for x in self.extents]
        end = 0
        for x in self.extents:
            if x.logical != end or not x.size:
                raise ArtifactError("invalid logical extent")
            if (x.stride or x.block) and (
                not 0 < x.block <= x.stride
                or x.stride & (x.stride - 1)
                or x.physical % x.stride
            ):
                raise ArtifactError("invalid page geometry")
            end = integer(end + x.size, "extent end")
        self.logical_bytes = end
        end = 0
        for x in sorted(self.extents, key=lambda x: x.physical):
            if x.physical < end:
                raise ArtifactError("overlapping storage")
            end = integer(x.physical + x.stored, "physical end")
        self.physical_bytes = end

    def ranges(self, offset, length):
        if not self.extents:
            yield offset, length, None
            return
        i = bisect_right(self.starts, offset) - 1
        while length:
            x = self.extents[i]
            local = offset - x.logical
            n = min(length, x.size - local)
            if x.block:
                page, slot = divmod(local, x.block)
                # Batch complete pages into bounded sequential transfers.
                if slot or n < x.block:
                    n = min(n, x.block - slot)
                else:
                    n = min(n // x.block, max(1, (8 << 20) // x.stride)) * x.block
                local = page * x.stride + slot
            yield x.physical + local, n, x if x.block and n >= x.block else None
            offset += n
            length -= n
            if offset == x.logical + x.size:
                i += 1


def identities(directory, digests, storage):
    data = dict(directory)
    data["objects"] = [dict(obj) for obj in data["objects"]]
    data["uses"] = [
        {k: v for k, v in u.items() if k != "auxiliaries" or v} for u in data["uses"]
    ]
    files = data.pop("files")
    data.pop("provenance", None)
    data.pop("metadata", None)
    offsets = [obj.pop("offset") for obj in data["objects"]]
    model = hashlib.sha256(canonical(data) + digests).digest()
    layout = hashlib.sha256(canonical([offsets, files]) + storage).digest()
    return model + layout


def encode(data, storage, profile, digests=None):
    pool = bytearray(b"\0")
    offsets = {None: 0}

    def ref(name):
        if name not in offsets:
            offsets[name] = len(pool)
            pool.extend(name.encode() + b"\0")
        return offsets[name]

    objects = bytearray()
    shapes = bytearray()
    ids = {}
    for i, obj in enumerate(data["objects"]):
        ids[obj["id"]] = i
        shape = obj.get("shape", ())
        objects.extend(
            OBJECT.pack(
                ref(obj["id"]),
                ref(obj.get("format", obj.get("encoding"))),
                ref(obj.get("layout")),
                len(shapes) // 8,
                len(shape),
                0,
                obj["offset"],
                obj["bytes"],
                obj.get("divisors", 1),
            )
        )
        for d in shape:
            shapes.extend(U64.pack(d))
    files = b"".join(
        FILE.pack(ref(f["path"]), f["payload_bytes"]) for f in data["files"]
    )
    parts = bytearray()

    def binding(name, value):
        start = len(parts) // PART.size
        if "object" in value:
            parts.extend(PART.pack(ids[value["object"]], 0, 0))
            count = 0
        else:
            count = len(value["parts"])
            for p in value["parts"]:
                parts.extend(PART.pack(ids[p["object"]], *p["range"]))
        return BINDING.pack(ref(name), start, count)

    bindings = b"".join(binding(k, v) for k, v in data["bindings"].items())
    uses = bytearray()
    aux = bytearray()
    for u in data["uses"]:
        extra = u.get("auxiliaries", {})
        uses.extend(
            USE.pack(
                ref(u["parameter"]),
                ref(u["input"]),
                POLICIES.index(u.get("activation_policy")),
                len(aux) // BINDING.size,
                len(extra),
            )
        )
        for k, v in extra.items():
            aux.extend(binding(k, v))
    cold = {k: data[k] for k in ("components", "metadata", "provenance") if k in data}
    # The profile may have millions of rows. Keep its bytes lazy. Only the
    # typed object reference belongs in the directory.
    hot = bytearray()
    for name, component in data["components"].items():
        if "hot_profile" in component.get("resources", {}):
            if not hot:
                cold = deepcopy(cold)
            oid = cold["components"][name]["resources"].pop("hot_profile")
            hot.extend(PROFILE_REF.pack(ref(name), ids[oid]))
    mapping = b"".join(x.encode() for x in storage.extents)
    hashes = bytes(32 * len(ids)) if digests is None else digests
    identity = bytes(64) if digests is None else identities(data, digests, mapping)
    sections = [
        pool,
        files,
        objects,
        shapes,
        bindings,
        parts,
        uses,
        aux,
        canonical(cold),
        mapping,
        identity + hashes,
    ]
    sections = dict(enumerate(sections, 1))
    if profile:
        sections[12] = encode_profile(profile)
    if hot:
        sections[13] = hot
    index = bytearray()
    at = HEADER.size + SECTION.size * len(sections)
    for tag, payload in sections.items():
        index.extend(SECTION.pack(tag, int(tag in REQUIRED), at, len(payload)))
        at += len(payload)
    body = bytes(index) + b"".join(sections.values())
    return HEADER.pack(len(sections), 0, zlib.crc32(body), 0) + body


def encode_profile(counts):
    out = bytearray(U32.pack(len(counts)))
    for row in counts:
        if not row:
            raise ArtifactError("empty expert profile bank")
        out.extend(U32.pack(len(row)))
        for count in row:
            out.extend(U64.pack(integer(count, "expert count")))
    return out


def decode_profile(data):
    (n,) = U32.unpack_from(data)
    at = 4
    counts = []
    for _ in range(n):
        (width,) = U32.unpack_from(data, at)
        at += 4
        if not width or width > (len(data) - at) // 8:
            raise ArtifactError("invalid expert profile width")
        counts.append(list(struct.unpack_from(f"<{width}Q", data, at)))
        at += width * 8
    if not n or at != len(data):
        raise ArtifactError("invalid expert profile length")
    return counts


def decode(raw, name):
    try:
        return _decode(raw, name)
    except (
        struct.error,
        UnicodeError,
        IndexError,
        KeyError,
        TypeError,
        AttributeError,
    ) as exc:
        raise ArtifactError(f"invalid v4 directory: {exc}") from exc


def _decode(raw, name):
    n, features, crc, reserved = HEADER.unpack_from(raw)
    at = HEADER.size + n * SECTION.size
    if features or reserved or at > len(raw) or zlib.crc32(raw[HEADER.size :]) != crc:
        raise ArtifactError(
            "invalid v4 header, required features or directory checksum"
        )
    sections = {}
    for tag, flags, start, size in SECTION.iter_unpack(raw[HEADER.size : at]):
        if (
            start != at
            or size > len(raw) - at
            or tag in sections
            or flags != int(tag in REQUIRED)
        ):
            raise ArtifactError("invalid or unsupported required v4 section")
        sections[tag] = raw[start : start + size]
        at += size
    if at != len(raw) or not REQUIRED <= sections.keys():
        raise ArtifactError("incomplete v4 directory")
    pool = sections[1]
    if not pool.startswith(b"\0"):
        raise ArtifactError("invalid string table")

    def string(pos):
        end = pool.find(b"\0", pos)
        if not pos or end <= pos or pool[pos - 1]:
            raise ArtifactError("invalid string reference")
        return pool[pos:end].decode()

    files = [
        {"path": string(p) if p else None, "payload_bytes": b}
        for p, b in FILE.iter_unpack(sections[2])
    ]
    objects = []
    shapes = [d for (d,) in U64.iter_unpack(sections[4])]
    for (
        oid,
        fmt,
        layout,
        first,
        rank,
        reserved,
        offset,
        size,
        divisors,
    ) in OBJECT.iter_unpack(sections[3]):
        if reserved or first + rank > len(shapes) or not divisors:
            raise ArtifactError("invalid v4 object")
        obj = {"id": string(oid), "offset": offset, "bytes": size}
        if layout:
            obj.update(
                kind="tensor",
                format=string(fmt),
                layout=string(layout),
                shape=shapes[first : first + rank],
            )
            if divisors != 1:
                obj["divisors"] = divisors
        else:
            if rank or divisors != 1:
                raise ArtifactError("invalid resource shape")
            obj.update(kind="resource", encoding=string(fmt))
        objects.append(obj)
    parts = list(PART.iter_unpack(sections[6]))

    def bindings(records):
        result = {}
        for key, first, count in records:
            key = string(key)
            if key in result or first + max(1, count) > len(parts):
                raise ArtifactError("invalid binding record")
            if count:
                result[key] = {
                    "parts": [
                        {"object": objects[i]["id"], "range": [a, b]}
                        for i, a, b in parts[first : first + count]
                    ]
                }
            else:
                i, a, b = parts[first]
                if a or b:
                    raise ArtifactError("invalid whole binding")
                result[key] = {"object": objects[i]["id"]}
        return result

    aux = list(BINDING.iter_unpack(sections[8]))
    uses = []
    for param, inp, policy, first, count in USE.iter_unpack(sections[7]):
        use = {"parameter": string(param), "input": string(inp)}
        if policy:
            use["activation_policy"] = POLICIES[policy]
        if first + count > len(aux):
            raise ArtifactError("invalid auxiliary range")
        if count:
            use["auxiliaries"] = bindings(aux[first : first + count])
        uses.append(use)
    try:
        cold = json.loads(
            sections[9].decode(),
            object_pairs_hook=_unique_members,
            parse_constant=_nonfinite,
        )
    except ValueError as exc:
        raise ArtifactError("invalid v4 configuration") from exc
    if not isinstance(cold, dict) or set(cold) - {
        "components",
        "metadata",
        "provenance",
    }:
        raise ArtifactError("invalid v4 configuration")
    if 13 in sections and not sections[13]:
        raise ArtifactError("empty hot profile section")
    for component, ref in PROFILE_REF.iter_unpack(sections.get(13, b"")):
        resources = cold["components"][string(component)].setdefault("resources", {})
        if "hot_profile" in resources or objects[ref]["kind"] != "resource":
            raise ArtifactError("invalid hot profile reference")
        resources["hot_profile"] = objects[ref]["id"]
    directory = parse_directory(
        dict(
            cold,
            files=files,
            objects=objects,
            bindings=bindings(BINDING.iter_unpack(sections[5])),
            uses=uses,
        ),
        entry_name=name,
    )
    storage = Storage(Extent(*r) for r in EXTENT.iter_unpack(sections[10]))
    if storage.extents and (
        storage.physical_bytes != directory.payload_bytes
        or storage.logical_bytes != objects[-1]["offset"] + objects[-1]["bytes"]
    ):
        raise ArtifactError("extent map does not cover payload")
    hashes = sections[11]
    if len(hashes) != 64 + 32 * len(objects):
        raise ArtifactError("invalid hash table")
    if hashes[:64] != identities(directory.to_json(), hashes[64:], sections[10]):
        raise ArtifactError("model or layout identity mismatch")
    profile = decode_profile(sections[12]) if 12 in sections else None
    return directory, storage, profile, hashes
