# The .ninfer artifact format

A `.ninfer` file describes one model instance. The [converter](https://iamwavecut.github.io/ninfer-all/docs/weight-conversion.html) chooses the encoded operands.
The [reader](../../src/artifact/reader.cpp) locates the bytes. Each model binder interprets its own configuration and parameter names.
Use the [schema](../../src/artifact/schema.h) for record types, [numeric formats](https://iamwavecut.github.io/ninfer-all/docs/maintainer/tensor-formats.html) for decoding
and [storage layouts](https://iamwavecut.github.io/ninfer-all/docs/maintainer/storage-layouts.html) for plane geometry.

## Binary directory in v4

The engine reads v3 and v4 entry files, parts and component overlays. A reader selects a decoder
once per entry. Both decoders build the same directory. Model binding, selection, placement and
materialization use logical offsets. The reader owns the backing files and opens each part on
first use. No version check or tensor repacking occurs in the inference loop.

Use the framing below with the last magic byte set to `04` in every file. The entry length
at offset 8 gives the exact binary directory size, excluding alignment padding. All integers
are unsigned little-endian. Records have no implicit padding. The first four u32 fields give
the section count, required features (zero), CRC-32 (IEEE) of the directory after these 16
bytes, and a reserved zero. Each section descriptor has a u32 tag, u32 flags, u64 offset
from the directory start and u64 byte length. Sections follow the descriptor array in order,
without gaps or duplicate tags. Tags 1 through 11 must occur with flags 1. Optional sections
have flags 0. Skip unknown optional tags. Reject unsupported features, flags and required tags.

| Tag | Contents in record order |
|---:|---|
| 1 | NUL-prefixed pool of NUL-terminated UTF-8 strings. References are u32 byte offsets. Zero means absent. |
| 2 | File path reference and u64 physical payload bytes. |
| 3 | Object ID, format or encoding, and layout references. Then u32 shape index, rank and reserved zero. Then u64 logical offset, encoded bytes and divisor count. A resource has layout zero and rank zero. |
| 4 | u64 dimensions. |
| 5 | Bindings. Each has a name reference and u32 first part index and count. Zero count selects one whole object. |
| 6 | Parts. Each has a u32 object index and two u64 element bounds. Whole objects use two zeros. |
| 7 | Uses. Parameter and input references, u32 activation policy (absent, A16Only, AllowA8, AllowA4 in order starting at zero), u32 auxiliary index and count. |
| 8 | Auxiliary bindings in the tag 5 format. |
| 9 | UTF-8 JSON with components, metadata and provenance. |
| 10 | Extents. Each has u64 logical start, physical start and logical length, then u32 block and stride. |
| 11 | SHA-256 digests of the model, layout and each logical object in order, 32 bytes each. |
| 12 | Expert counts. A u32 bank count followed by a u32 width and that many u64 counts per bank. |
| 13 | Hot-row profiles. A component name reference and u32 object index per profile. The profile bytes stay in the payload for lazy reads. |

Indices start at zero. An empty extent map means identity. Otherwise positive extents partition
the logical stream through the last object. Their physical ranges must be disjoint and end
within the file set. The largest end equals the physical payload length. With zero block and
stride, add the displacement to the physical start. For paged data, divide the displacement
by block. Multiply the quotient by stride and add the remainder and physical start.
Stride is a power of two, at least block, and divides the physical start. Reserve the entire
last page. A table uses one extent with `block = floor(4096 / row_bytes) * row_bytes` and
stride 4096. Split physical ranges at file boundaries as below.

The [writer](../../tools/artifact/v4.py) hashes compact sorted-key UTF-8 JSON of the logical
directory without offsets, files, metadata, provenance or empty auxiliary maps, followed by
the concatenated object digests. The layout hash covers JSON of the pair of object offsets
and file records followed by the raw extent records. A repack assigns a fresh file-set ID.
The C++ loader checks the directory CRC and structural bounds. The Python reader also checks
the two identities. Run `tools.artifact.pack verify` for full payload integrity. Padding is
outside the object hashes. These checks detect corruption and do not authenticate a publisher.

## File set and v3 framing

Open the entry file. By default it contains the entire payload. With `--max-file-bytes` the writer can add
`example.ninfer.part-0001`, `example.ninfer.part-0002` and subsequent files. The suffix is the one-based decimal part index,
padded to at least four digits. Readers use the directory paths.

Each file starts with a [32-byte header](../../src/artifact/framing.h).
Integers use little-endian byte order. The same 16 raw bytes identify every member of one set.

| Offset | Bytes | Entry | Continuation |
|---:|---:|---|---|
| 0 | 8 | `4e 49 4e 46 45 52 00 03` | `4e 49 4e 50 52 54 00 03` |
| 8 | 8 | Positive `json_bytes` | Positive index in `files` |
| 16 | 16 | `artifact_id` | Identical `artifact_id` |

Entry JSON occupies `[32, 32 + json_bytes)`. Round its end up to a multiple of 4,096 to locate the first payload byte.
A continuation payload starts at byte 4,096. Writers fill the intervening bytes with zeros.
Validate the magic, part index, identity and exact file length when opening each file.

```json
[
  {"path": null, "payload_bytes": 31999934464},
  {"path": "example.ninfer.part-0001", "payload_bytes": 4096}
]
```

`files[0].path` is null. Each other path is a distinct, nonempty sibling filename different from the entry name.
Reject `.`, `..`, path separators and embedded nulls. Each `payload_bytes` is positive.
All sizes, products, aligned offsets and sums must fit unsigned 64-bit integers. Each I/O and memory consumer also checks its address range.

## Map a logical range

For v4, first translate each logical range through tag 10. Use the resulting physical offsets in the file set.

Concatenate just the payloads in directory order. Let `P[i]` be the sum of all earlier payload lengths.
For a read of `[offset, offset + length)`, intersect it with each file's logical interval.
For each nonempty intersection `[a,b)` use the following mapping.

```text
source_file_offset = file_payload_start(i) + (a - P[i])
destination_offset = a - offset
copy_bytes         = b - a
```

Allow a zero-length read at the end. Reject out-of-range reads, early EOF and missing or mismatched parts.
A tensor or a plane can cross a file boundary. Preserve byte order, scale indexing and the original parent in all views.
An unused part can stay unopened. Distribute the complete set.

```mermaid
flowchart LR
    O["Object byte range"] --> A["Entry payload"]
    O --> B["Part payload"]
    A --> D["One parent allocation"]
    B --> D
    D --> V["Typed views"]
```

## Directory

Use UTF-8 JSON with unique member names. Reject unknown fields in closed records.
IDs are nonempty UTF-8 strings without U+0000. Compare them exactly. Encode dimensions as integers.
Keep real model parameters at the precision their consumer requires.

| Root member | Type | Meaning |
|---|---|---|
| `components` | Nonempty object | Component IDs and instance settings |
| `objects` | Nonempty array | Physical objects in increasing offset order |
| `bindings` | Object | Logical parameter names and their operands |
| `uses` | Array | Activation permissions and auxiliary operands per input |
| `files` | Nonempty array | File order and payload lengths |
| `metadata` | Optional open object | Public `name`, if present a nonempty string, and optional Boolean `overlay` |
| `provenance` | Optional open object | Source, training pairs and conversion details |

Each component has a required `config` object. Optional `target` identifies another component.
Optional `resources` maps roles to resource IDs. Only `text` can carry `proposal`.
The model interprets `config`. For example, `vision`, `mtp`, `dflash` and `dflash2` can extend `text`.
An artifact with only `ngram` supplies a separate table.

```json
{
  "config": {"architectures": ["Qwen3_5MTP"]},
  "target": "text"
}
```

### Overlays

A [loop adapter](https://iamwavecut.github.io/ninfer-all/docs/looped-qwen.html#running) can be a single-file artifact with `metadata.overlay=true`.
Each component must target a component in the base. Each binding and use must belong to an overlay component.
Reject a standalone overlay, an ordinary file supplied as an overlay or a missing target.

Apply overlays in order. Replace matching components, bindings and uses. Prefix object IDs with `overlay<i>:`.
Append each payload at a 4,096-byte boundary and resolve the overlay file to its absolute path.
The combined identity includes the base and each overlay in order. Validate each continuation against its own entry identity.

## Objects and residency

Every object has a unique `id`, `kind`, byte `offset` and positive `bytes`. Ranges must be disjoint and inside the payload.
Gaps between objects carry no data. Internal padding follows the layout.
A `resource` has `encoding: raw_bytes_v1` and byte alignment. A `tensor` has a `format`, `layout` and C-order `shape`.
Its offset must be a multiple of 256. Its size must equal the encoded size for those fields.
A shape has zero to 16 positive dimensions. The empty shape `[]` is one scalar.

```json
{
  "id": "w.attn.qk",
  "kind": "tensor",
  "shape": [7168, 5120],
  "format": "q4_g64_fp16",
  "layout": "row_split_k128_v1",
  "offset": 0,
  "bytes": 19496960
}
```

```json
{
  "id": "r.chat_template",
  "kind": "resource",
  "encoding": "raw_bytes_v1",
  "offset": 19496960,
  "bytes": 4096
}
```

The parent is the unit of residency. Reference a shared embedding or head by the same ID.
Separate private data for optional components and proposal heads so disabled features do not load their weights.
Multiple objects can share a file. The loader materializes each selected parent once.

### Codes and planes

`contiguous_le_v1` stores scalar words such as `bf16`, `fp32`, `int32`, `fp16` and `uint16`.
The table covers the native quantized formats. See [GGUF blocks](https://iamwavecut.github.io/ninfer-all/docs/gguf.html) and
[the format implementations](../../src/artifact/formats.cpp) for the other encodings.

| Format | Representation |
|---|---|
| q2_g64_fp16 | Offset codes `0..3` represent `[-1,2]`, G64, signed finite FP16 multiplier |
| q4_g64_fp16 | Signed 4-bit codes, G64, FP16 multiplier |
| q5_g64_fp16 | Signed 5-bit codes, G64, FP16 multiplier |
| q6_g64_fp16 | Signed 6-bit codes, G64, FP16 multiplier |
| q8_g32_fp16 | Codes `[-127,127]`, G32, FP16 multiplier |
| t2_g128_fp16 | Ternary codes `[-1,1]`, 2-bit two's complement, G128, FP16 multiplier |
| nvfp4 | E2M1 codes, G16 E4M3FN block scale, FP32 weight divisor |
| fp8_e4m3fn_row_bf16 | E4M3FN codes, one BF16 multiplier per row |
| mxfp8 | E4M3FN codes, one E8M0 exponent byte per 32 columns |

`row_split_k128_v1` stores the groupwise integer, ternary and MXFP8 matrices.
`row_scale_v1` stores FP8 rows. Decode them as `code_value * row_scale`.
For NVFP4, `block_scale_k16_m128x4_v1` requires a multiple of 128 rows and 64 columns.
The optional positive `divisors` count defaults to one. Only this NVFP4 layout supports multiple independently quantized matrices.
Divide the rows equally. For a matrix with N rows use
`code_value * block_scale / weight_divisor[floor(row / (N / divisors))]`.

## Bindings and uses

A whole-object binding contains `object` and requires the exact parameter shape.
Alternatively, supply a nonempty `parts` array. Each part selects a tensor `object` and a half-open `range` of **logical elements**.
The last axis varies fastest. Rows `[a,b)` of an `[N,K]` matrix span `[a*K,b*K)`.
Exclude padding and scales. Require nonempty, in-bounds parts whose lengths sum to the target element count.
Concatenate in array order. A single part can reshape `[4,4]` to `[2,2,4]` without changing the order.

```json
{
  "text/final_norm": {"object": "w.final_norm"},
  "text/layers/3/attention/query": {
    "parts": [{"object": "w.attn.qk", "range": [0, 31457280]}]
  }
}
```

For example, split an interleaved `[8,4]` parent into two `[4,4]` views.

```json
{
  "query": {
    "parts": [
      {"object": "interleaved", "range": [0, 8]},
      {"object": "interleaved", "range": [16, 24]}
    ]
  },
  "gate": {
    "parts": [
      {"object": "interleaved", "range": [8, 16]},
      {"object": "interleaved", "range": [24, 32]}
    ]
  }
}
```

Each use names one existing `parameter` and one mathematical `input`. The pair is unique.
For projection uses, expand the recipe into an explicit `activation_policy`.
`A16Only` permits A16, `AllowA8` adds A8 and `AllowA4` also permits A4.
Shared activation quantization must satisfy the intersection of permissions and all auxiliary constraints.

```json
{
  "parameter": "text/layers/3/attention/query",
  "input": "text/layers/3/mixer_input",
  "activation_policy": "AllowA4",
  "auxiliaries": {
    "activation_input_divisor": {"object": "a.attn.query.input_divisor"}
  }
}
```

The optional `auxiliaries` map binds extra inputs by role.

- `activation_input_divisor` is a positive finite FP32 scalar. A part can select one vector element.
- `hadamard_signs` is a contiguous BF16 vector of K signs, each +1 or −1. K must be divisible by 1,024.
  Apply the signs before the normalized Sylvester Walsh–Hadamard transform in each block. Reject unsupported input positions.
- `input_columns` is a contiguous INT32 permutation of `0..K-1` for GGUF weights.
  Stored column c consumes input element `input_columns[c]`. Read in that order during activation quantization.

```json
{
  "parameter": "text/layers/0/mlp/down",
  "input": "text/layers/0/mlp/product",
  "activation_policy": "A16Only",
  "auxiliaries": {"hadamard_signs": {"object": "w.hadamard.signs_17408"}}
}
```

For DFlash, query and context keys can reference the same parent range or different representations.
Keep both uses even when the keys share storage. The same rule applies to values.

```json
{
  "bindings": {
    "dflash2/layers/0/attention/key": {
      "parts": [{"object": "w.draft.qkv", "range": [20971520, 26214400]}]
    },
    "dflash2/layers/0/attention/context_key": {
      "object": "w.draft.context_key"
    }
  },
  "uses": [
    {
      "parameter": "dflash2/layers/0/attention/key",
      "input": "dflash2/layers/0/query_projection_input",
      "activation_policy": "AllowA8"
    },
    {
      "parameter": "dflash2/layers/0/attention/context_key",
      "input": "dflash2/context_input",
      "activation_policy": "AllowA8"
    }
  ]
}
```

## Resources and proposal heads

The frontend receives raw resource bytes by role. It interprets tokenizer settings, chat templates and EOS.
Model sampling presets still apply unless the caller overrides them. Vision resources belong to the vision component.

```json
{
  "tokenizer.json": "r.tokenizer",
  "tokenizer_config.json": "r.tokenizer_config",
  "chat_template.jinja": "r.chat_template",
  "generation_config.json": "r.generation_config"
}
```

The selected n-gram table can carry `ngram.resources.hot_profile`.
For `ram-hot`, the loader checks the `NFNGHOT1` fingerprint and reads row IDs in frequency order.
`table_sha256` covers only the encoded rows.

`text.proposal.domain` is `full` or `indexed`. A full proposal uses the text vocabulary size.
Only indexed proposals supply a positive `rows` count and an explicit token map.
Use `proposal/head` and `proposal/token_ids` in the binding map. The target retains its own head.

## Writing and loading

1. Compute object sizes and aligned offsets. Check references, component targets, kinds and ranges.
2. Reserve space for JSON. If the file limit requires parts, round each available payload capacity down to a multiple of 4,096.
   Require positive capacities. Fill each part except the last. Recompute the file table if the directory grows.
3. Generate a new set ID. Write headers, JSON and payload bytes to temporary files. JSON can end in whitespace.
4. Verify coverage and exact sizes. Publish parts before the entry. On failure, remove temporary files and preserve existing destinations.

The generic reader checks framing and structure. It can inspect unknown formats until an object needs decoding.
The process caches up to four entries keyed by the exact directory bytes, role and file name.
Concurrent readers of a cached entry share its parse. Each open checks the current header and
file length. Readers retain their immutable directory after eviction. Overlays merge into a private copy.
The binder checks parameter coverage and component dependencies. The Op checks actual format, layout, shape and execution support.
The converter and codec tests establish code, scale and padding correctness. A valid directory alone cannot establish kernel support.

The [materializer](../../src/artifact/materializer.cpp) reads host data before device uploads.
The direct I/O path combines aligned spans into 16 MiB blocks for eight workers. After all ranks finish
uploading or clearing their arenas and release the staging slots, register the mapped and pinned
blocks. Recheck the automatic pin budget before registering optional parts. Report completion
only after the host and device weights are ready.
For device spans over 8 MiB the staging ring uses up to four 8 MiB slots and at most two concurrent reads.
Wait for the previous transfer before reusing a slot. Submit uploads in file order.
Order padding, tail clears and uploads on the same rank transfer stream.
On success or failure, drain reads and streams before releasing storage. This includes ranks that only clear tails.

### Device uploads from the file cache

On Linux the loader checks each aligned device upload block of a file owned by the process user.
It maps the range without reading it and calls `mincore`. If every page is resident, a buffered
read copies the bytes into the same pinned slot. This avoids reading the block from storage again.
A page can leave the cache between the check and the read. The check is a hint and never
substitutes for reading the bytes. A short last block stops at the file end.

A cold or partly resident block, an unavailable probe or a file owned by another user keeps the
direct read path. Linux can mask residency for files the caller cannot inspect. Windows keeps its
existing read path. Host weight loading and reads of experts during inference do not probe the
cache. No GPU architecture, weight format or KV format enters this decision.

One Linux run per cell on an RTX 4090 at 450 W, Ryzen 9 5950X, CUDA 13.4.92, PCIe 4 x16.
Muse Glimmer 1.5 30B NVFP4 loaded 16.2 GiB with `--vision --spec none --max-context 4096`
and `examples/cli/messages/image_natural.json`. The table times the CLI's `weights ready`
phase. Before each cold run the test discarded the file's cached pages with
`POSIX_FADV_DONTNEED`. Before each warm run it read the file in full. `mincore` confirmed
zero or all 4,713,249 pages resident, respectively.

| File cache | Direct reads | Per-block selection |
|---|---:|---:|
| Cold | 2.5 s | 2.4 s |
| Warm | 2.4 s | 1.1 s |

The order was direct then selected for cold reads and the reverse for warm reads. A single
pair does not resolve a small cold-start difference. Both pairs gave identical sequences of
32 greedy token IDs. These times depend on the storage system and do not measure generation.

## Worked directories

- [Single-file text example](examples/artifact-v3-text.json) uses one synthetic Qwen3.5 layer and BF16 weights.
  With 65,504 JSON bytes the payload starts at 65,536. The example contains the directory only.
- [Mixed-format example](examples/artifact-v3-mixed-sharded.json) uses a 64,000,000-byte limit and Q4 and Q5 parents.
  Bindings retain the same logical shape even where the embedding crosses a file boundary.

For a 27B layer with input width 5,120, use two `[7168,5120]` parents A and B, or one `[14336,5120]` parent P.

| Parameter | Two parents | One parent |
|---|---|---|
| Query | A `[0,31457280)` | P `[0,31457280)` |
| Key | A `[31457280,36700160)` | P `[31457280,36700160)` |
| Gate | B `[0,31457280)` | P `[36700160,68157440)` |
| Value | B `[31457280,36700160)` | P `[68157440,73400320)` |
