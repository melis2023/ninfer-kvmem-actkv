"""Repack encoded NInfer weights or verify a package without a GPU."""

import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

from . import v4
from .cli import add_artifact_version
from .layouts import (
    COLUMN_TILE_ROWS,
    COLUMN_TILES_M64_V1,
    GGUF_BLOCKS_V1,
    align_up,
    row_scale_geometry,
)
from .reader import Artifact
from .schema import (
    ArtifactError,
    ResourceObject,
    ResourceSpec,
    TensorSpec,
    binding_parts,
    plan_objects,
)
from .writer import DEFAULT_VERSION, ArtifactWriter


def _spec(obj):
    if isinstance(obj, ResourceObject):
        return ResourceSpec(obj.id, obj.bytes, obj.encoding)
    return TensorSpec(obj.id, obj.shape, obj.format, obj.layout, obj.divisors)


def plan_storage(directory, objects, *, group=False, pages=False, order=None):
    """Permute encoded row ranges and their scales. The logical bank and bindings stay intact."""
    if not group and not pages:
        return v4.Storage()
    by_id = {obj.id: obj for obj in objects}
    groups = defaultdict(dict)
    tables = {}
    for name, binding in directory.bindings.items():
        match = re.fullmatch(r"(.*/moe)/experts/(\d+)/(gate|up|down)", name)
        table = name in ("ngram/table", "engram/table")
        if not ((match and group) or (table and pages)):
            continue
        parts = binding_parts(binding, by_id)
        if len(parts) != 1:
            raise ArtifactError(f"{name}: expected one stored row range")
        oid, begin, end = parts[0]
        obj = by_id[oid]
        if len(obj.shape) != 2:
            raise ArtifactError(f"{name}: expected fixed-size rows")
        rows, width = obj.shape
        rb = obj.bytes // rows
        if begin % width or end % width:
            raise ArtifactError(f"{name}: incomplete row")
        if match and obj.layout == "row_scale_v1":
            geometry = row_scale_geometry(obj.format, obj.shape)
            codes = (obj.offset + begin, end - begin)
            scales = (
                obj.offset + geometry.scale_plane_offset + begin // width * 2,
                (end - begin) // width * 2,
            )
            groups[(match[1], int(match[2]))][match[3]] = [codes, scales]
            continue
        start, size = obj.offset + begin // width * rb, (end - begin) // width * rb
        if table:
            if (
                begin
                or size != obj.bytes
                or rb > 4096
                or obj.layout
                not in (
                    "gguf_blocks_v1",
                    "row_blocks_v1",
                    "row_interleaved_v1",
                    "contiguous_le_v1",
                )
            ):
                raise ArtifactError(f"{name}: expected a complete fixed-row table")
            tables[start] = (size, rb)
        else:
            if obj.layout != "gguf_blocks_v1":
                raise ArtifactError(
                    f"{name}: expert grouping requires GGUF or row-scaled FP8"
                )
            groups[(match[1], int(match[2]))][match[3]] = [(start, size)]
    if group and not groups:
        raise ArtifactError("no per-expert MoE bindings")
    if pages and not tables:
        raise ArtifactError("no n-gram or Engram table")
    # Keep unrelated objects in their original order. Emit each layer's
    # projections together when its first source bank appears.
    by_layer = defaultdict(list)
    for (layer, expert), parts in groups.items():
        if set(parts) != {"gate", "up", "down"}:
            raise ArtifactError(f"{layer}: incomplete expert {expert}")
        by_layer[layer].append(
            (expert, [span for k in ("gate", "up", "down") for span in parts[k]])
        )
    spans = {}
    for layer, experts in by_layer.items():
        for _, triplet in experts:
            for start, size in triplet:
                if start in spans:
                    raise ArtifactError("duplicate expert range")
                spans[start] = (size, layer)
    todo = sorted(list(spans) + list(tables))
    if order is not None and set(order) != set(by_layer):
        raise ArtifactError("expert order must cover all routed layers")
    logical = physical = 0
    extents = []

    def linear(start, length):
        nonlocal physical
        extents.append(v4.Extent(start, physical, length))
        physical += length

    def preserve(start, length):
        nonlocal physical
        # A gap can include aligned objects between two banks.
        physical += (start - physical) % 256
        linear(start, length)

    for start in todo:
        if start < logical:
            raise ArtifactError("overlapping projections")
        if start > logical:
            preserve(logical, start - logical)
        if start in tables:
            size, rb = tables[start]
            physical = align_up(physical, 4096)
            x = v4.Extent(start, physical, size, 4096 // rb * rb, 4096)
            extents.append(x)
            physical += x.stored
        else:
            size, layer = spans[start]
            if layer in by_layer:
                experts = dict(by_layer.pop(layer))
                ids = sorted(experts) if order is None else order[layer]
                if (
                    not isinstance(ids, list)
                    or any(type(i) is not int for i in ids)
                    or sorted(ids) != sorted(experts)
                ):
                    raise ArtifactError(f"{layer}: invalid expert permutation")
                for expert in ids:
                    physical = align_up(physical, 4096)
                    for offset, length in experts[expert]:
                        physical = align_up(physical, 256)
                        linear(offset, length)
        logical = start + size
    end = objects[-1].offset + objects[-1].bytes
    if logical < end:
        preserve(logical, end - logical)
    return v4.Storage(sorted(extents, key=lambda x: x.logical))


def _digest(artifact, index, chunks):
    h = hashlib.sha256()
    for chunk in chunks:
        h.update(chunk)
        yield chunk
    if artifact.hashes:
        at = 64 + 32 * index
        if h.digest() != artifact.hashes[at : at + 32]:
            raise ArtifactError(f"{artifact.objects[index].id}: SHA-256 mismatch")


def verify(artifact):
    for i, obj in enumerate(artifact.objects):
        for _ in _digest(artifact, i, artifact.iter_object(obj.id)):
            pass


def _replacements(directory, objects, resources):
    """Map `[COMPONENT/]ROLE` (text by default) to new bytes of that role's resource object."""
    by_id = {obj.id: obj for obj in objects}
    replaced = {}
    for name, data in resources.items():
        component, _, role = name.rpartition("/")
        component = component or "text"
        object_id = directory.components.get(component, {}).get("resources", {}).get(role)
        if object_id is None:
            raise ArtifactError(f"{component} has no resource {role!r}")
        if not isinstance(by_id[object_id], ResourceObject):
            raise ArtifactError(f"{object_id}: not a resource object")
        if any(
            other != (component, role)
            for other in (
                (c, r)
                for c, value in directory.components.items()
                for r, oid in value.get("resources", {}).items()
                if oid == object_id
            )
        ):
            raise ArtifactError(f"{object_id}: shared by another resource role")
        if object_id in replaced:
            raise ArtifactError(f"{object_id}: replaced twice")
        replaced[object_id] = bytes(data)
    return replaced


def _down_experts(directory, by_id, layout):
    """The objects of Mistral 5 Nano's w2 experts (4096 columns), which the engine reads in either
    layout, that are not in `layout` yet."""
    model = directory.components.get("text", {}).get("config", {}).get("architectures")
    found = [
        by_id[oid]
        for name, binding in directory.bindings.items()
        if re.fullmatch(r"(text|mtp)/layers/\d+/experts/w2", name)
        for oid, _, _ in binding_parts(binding, by_id)
    ]
    if (
        model != ["Mistral5ForCausalLM"]
        or not found
        or any(obj.format != "gguf_mxfp4" or obj.shape[1:] != (4096,) for obj in found)
    ):
        raise ArtifactError("only Mistral 5 Nano's experts have a layout to choose")
    chosen = {obj.id for obj in found if obj.layout != layout.name}
    if not chosen:
        raise ArtifactError(f"the experts are in {layout.name} already")
    return chosen


def _relayout(chunks, obj, layout):
    """The bytes of `obj` in `layout`, one of gguf_blocks_v1 and column_tiles_m64_v1, from the
    other's, some tiles at a time."""
    from .codecs.column_tiles import decode_column_tiles, encode_column_tiles

    convert = encode_column_tiles if layout is COLUMN_TILES_M64_V1 else decode_column_tiles
    rows, columns = obj.shape
    tile = obj.bytes // rows * COLUMN_TILE_ROWS
    held = bytearray()
    for chunk in chunks:
        held += chunk
        if whole := len(held) // tile:
            yield convert(bytes(held[: whole * tile]), (whole * COLUMN_TILE_ROWS, columns))
            del held[: whole * tile]
    if held:
        raise ArtifactError(f"{obj.id}: incomplete tile")


EXPERT_LAYOUTS = {"tiles": COLUMN_TILES_M64_V1, "rows": GGUF_BLOCKS_V1}


def repack(
    source,
    output,
    *,
    version=DEFAULT_VERSION,
    group=False,
    pages=False,
    profile=None,
    order=None,
    max_file_bytes=None,
    resources=None,
    expert_layout=None,
):
    """Rewrite `source` into `output`. `resources` maps `[COMPONENT/]ROLE` to new bytes for that
    resource, for example `{"chat_template.jinja": b"..."}`. `expert_layout` ("tiles" or "rows")
    stores Mistral 5 Nano's w2 experts in column_tiles_m64_v1 or gguf_blocks_v1. Every other object
    is copied as stored.
    """
    with Artifact(source) as a:
        d = a.directory
        replaced = _replacements(d, a.objects, resources or {})
        layout = EXPERT_LAYOUTS[expert_layout] if expert_layout else None
        moved = _down_experts(d, a.by_id, layout) if layout else set()
        specs = [
            ResourceSpec(obj.id, len(replaced[obj.id]), obj.encoding)
            if obj.id in replaced
            else TensorSpec(obj.id, obj.shape, obj.format, layout.name)
            if obj.id in moved
            else _spec(obj)
            for obj in a.objects
        ]
        counts = a.profile
        if profile is not None:
            if (
                not isinstance(profile, dict)
                or profile.get("version") != 1
                or profile.get("artifact_id") != a.artifact_id.hex()
            ):
                raise ArtifactError("profile belongs to another artifact")
            counts = profile.get("counts")
            if (
                not isinstance(counts, list)
                or not counts
                or any(not isinstance(row, list) or not row for row in counts)
            ):
                raise ArtifactError("invalid expert profile")
            # Individually named banks expose their widths without a model loader.
            # Families with fused banks check their geometry when binding the model.
            widths = defaultdict(set)
            for name in d.bindings:
                match = re.fullmatch(r"text/layers/(\d+)/moe/experts/(\d+)/gate", name)
                if match:
                    widths[int(match[1])].add(int(match[2]))
            if widths and (
                len(counts) < len(widths)
                or any(
                    widths[layer] != set(range(len(counts[i])))
                    for i, layer in enumerate(sorted(widths))
                )
            ):
                raise ArtifactError("expert profile bank width differs from model")
        if version == 3 and counts:
            raise ArtifactError("v3 cannot preserve embedded expert profile")
        if order is not None:
            group = True
        storage = plan_storage(
            d, plan_objects(specs), group=group, pages=pages, order=order
        )
        with ArtifactWriter(
            output,
            specs,
            components=d.components,
            bindings=d.bindings,
            uses=d.uses,
            metadata=d.metadata,
            provenance=d.provenance,
            version=version,
            storage=storage,
            profile=counts,
            max_file_bytes=max_file_bytes,
        ) as writer:
            for i, obj in enumerate(a.objects):
                if obj.id in replaced:
                    writer.write_object(obj.id, replaced[obj.id])
                    continue
                chunks = a.iter_object(obj.id)
                if a.hashes:
                    chunks = _digest(a, i, chunks)
                if obj.id in moved:
                    chunks = _relayout(chunks, obj, layout)
                writer.write_object(obj.id, chunks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    check = commands.add_parser("verify")
    check.add_argument("source")
    p = commands.add_parser("repack")
    p.add_argument("source")
    p.add_argument("output")
    add_artifact_version(p, "--version")
    p.add_argument("--group-experts", action="store_true")
    p.add_argument("--page-rows", action="store_true")
    p.add_argument("--profile", type=Path)
    p.add_argument("--order", type=Path)
    p.add_argument("--max-file-bytes", type=int)
    p.add_argument(
        "--expert-layout",
        choices=sorted(EXPERT_LAYOUTS),
        help="Mistral 5 Nano: store the experts' w2 in column tiles, whose products read only the "
        "columns with inputs other than zero, or in rows, which releases before 2026-12-24.3 need",
    )
    p.add_argument(
        "--resource",
        action="append",
        default=[],
        metavar="[COMPONENT/]ROLE=PATH",
        help="replace a resource, e.g. chat_template.jinja=tools/chat_templates/mistral5.jinja",
    )
    args = parser.parse_args()
    if args.action == "verify":
        with Artifact(args.source) as a:
            verify(a)
            print(
                "Verified object SHA-256 digests"
                if a.hashes
                else "Read all v3 objects (no digests)"
            )
    else:
        repack(
            args.source,
            args.output,
            version=args.version,
            group=args.group_experts,
            pages=args.page_rows,
            profile=json.loads(args.profile.read_bytes()) if args.profile else None,
            order=json.loads(args.order.read_bytes()) if args.order else None,
            max_file_bytes=args.max_file_bytes,
            resources=_resource_args(args.resource),
            expert_layout=args.expert_layout,
        )


def _resource_args(items):
    resources = {}
    for item in items:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            raise SystemExit(f"--resource expects [COMPONENT/]ROLE=PATH, got {item!r}")
        if name in resources:
            raise SystemExit(f"--resource {name} given twice")
        resources[name] = Path(path).read_bytes()
    return resources


if __name__ == "__main__":
    main()
