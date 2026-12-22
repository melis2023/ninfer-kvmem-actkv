# Sealed KV cache

`--kv-dtype sk4v4`, `sk4v2` and `sk2v2` keep a sequence's first page and its last one to two pages
of K/V rows in INT8 and seal every other page: 64 rows at once, their block means taken out and the
residuals trellis-coded in four or two bits a value. The method follows SealKV ([arXiv
2612.02036](https://arxiv.org/abs/2612.02036)); the codes, the byte orders, the windows and the
kernels are this engine's.

| Format | Bits a key / value | Bytes a token and KV head, D = 256 | D = 128 |
|---|---|---:|---:|
| `sk4v4` | 4 / 4 | 278 | 142 |
| `sk4v2` | 4 / 2 | 214 | 110 |
| `sk2v2` | 2 / 2 | 150 | 78 |

`ninfer::sealed_kv_row_bytes` gives these sizes. The edge rows come beside them, a fixed amount a
sequence state.

## What a query reads

A page is 64 rows of one role and one KV head. Page p holds the positions 64 p to 64 p + 63. The
query at position n reads:

- page 0 as edge rows;
- the pages from `sealed_kv_window_page(n)` = max(1, n / 64 - 1) on as edge rows: its own page and
  the one before it, so 64 to 127 rows before its own;
- every page between them sealed.

The rule depends on n alone. A position therefore reads the same numbers whatever prompt chunk,
draft or batch it came in, and a prefix that a checkpoint restores continues as the sequence it was
taken from.

## Edge rows

An edge page stores 64 rotated rows as INT8 with one BF16 scale a row (`sealed_kv_edge_page_bytes`).
Keys and values both take the normalized Sylvester-Hadamard transform of the head dimension; the
attention turns its queries and turns its output back.

A sequence state owns a slot of the layer's edge store: page 0 and a ring of three pages
(`sealed_kv_edge_index`). Three pages hold the window of position n and of n + 64, so a round that
verifies up to 64 tokens can fall back to any position it started from. At D = 256 a slot takes 129
KiB a KV head for both roles.

The slot is part of the sequence state. Snapshots, forks, checkpoints and images copy it with the
recurrent states:

- Qwen3.5-core models keep it in the state image (`SealedEdgeStateSpec`), written at the destination
  slot;
- Qwen3.8-Flash-Next, Qwen4 and Edge0 keep it in `LayerState::edges`, a fifth recurrent region;
- Flint and Inkling 2 keep it with `models::SealedSequences`;
- Mistral 5 keeps it beside each sequence's recurrent state (`Sequence::edges`), with a copy for its
  checkpoint and, with banned words, one taken where the hold began.

A call of at most 64 columns writes the edge store alone. A wider call also stores its rows in a
window of its own (`sealed_kv_window_bytes`), which its queries read and from which it seals.

## Sealing

A page is sealed once its 64 rows are final. A prompt call of more than 64 columns seals the pages
it completes itself. After a narrower call the owner of the cache runs `ops::kv_cache_seal` on the
pages that the accepted positions complete, before a later call reads two pages past them. The
sealed bytes follow from the edge bytes alone, so sealing a page twice writes the same bytes, and
rejected drafts never reach the pool.

The pool's bytes for page 0 and for an incomplete page are never read.

For each block of 16 rows and each dimension, the seal stores the mean of the decoded edge rows in
four bits over one BF16 scale a block. Each row keeps the residual over one BF16 scale, the row's
RMS times the code's step.

### The trellis codes

A chain is 64 residual values. Its code words hold eight 4-bit symbols each. A value is the sum of
two table entries; three bits taken from the symbol and the one before it select each entry
(`Code4::Tables`, `Code2::Tables` in `ops/kv_cache/sealed/format.h`). At four bits a symbol codes
one value, at two bits two. The chain is tail-biting: the symbol before its first is its last.

Decoding needs no state: any value follows from two neighbouring symbols, so a warp decodes a tile
with shifts, masks and two table lookups a value, eight values of a lane at a time. Encoding runs a
Viterbi search over 16 states with one free pass round the chain (`seal.cuh`).

## Byte orders

The bytes of a page lie in the order in which the INT8 tensor-core products take them, so a lane
reads consecutive 16-byte units and shuffles nothing. Keys, key means, row scales and mean scales
have one order. Value bytes have two (`sealed::ValueOrder`):

- `Fragments`, for dense attention (`SealedKVReader::EveryPage`), which reads a page whole: a 32-bit
  word of a value fragment takes four consecutive rows of one dimension, and a lane takes one word
  of each of the page's four blocks at once.
- `Runs`, for sparse attention (`SealedKVReader::SelectedBlocks`), which reads runs of four rows
  from anywhere: the bytes of a run lie together. In a coded run a chain's last word comes first,
  because it holds the symbols before those of the next word.

The decoded numbers do not depend on the order.

## Attention

`ops/softmax_attention/dense/sealed` holds the dense attention, for head dimensions 256 and 128:

- Calls of at most 64 columns a row, any batch, run the small kernels. They split the pages of a row
  between warps, each of which scores 16 query rows against a page at a time, and a reduce kernel
  adds the partial softmaxes.
- A wider call of one row runs the prompt kernels: the rows enter the window, the completed pages
  are sealed, and one CTA attends for each 16 rows and KV head.

`ops/sparse_attention/sealed.cu` holds the sparse attention at head dimension 256. A call of up to
eight queries spreads the selected blocks of each over nine CTAs and merges their partial
softmaxes, as the other formats do; a wider one runs one CTA a query and KV head. The queries of
the narrow call are consecutive positions of one sequence or single steps of two to eight sequences
(`sparse_decode_rows`): a decode round of eight sequences takes one such call a layer instead of
eight.

Mistral 5's index selects single positions, up to 2,048 a query. Its kernels turn each query's
positions into runs of four rows, each with a 4-bit mask of the selected rows (`SparseCall::masks`),
and the sparse attention scores the rows outside the mask as -inf. The query's own position is one of
the selected ones (`own = false`), and the 16 or 32 query heads of the one KV head run in CTAs of 16
(`head_groups`). The index keys stay E4M3 rows beside the pages.

The scores and the weighted sums are integer tensor-core products of INT8 codes. Queries are rounded
to INT8 with one scale a row, as for the `int8` format. The decoded key code is the sum of the block
mean and the residual in the row's scale. The attention weights enter the value product in one byte,
or in two on a page that holds more than 1/64 of a query's probability: one byte alone left row
errors of 1.3e-2 in heads that attend to a few rows.

Targets without INT8 tensor cores (`sm_70` and older) run the same products over the engine's
emulated fragments.

## Interfaces that do not take it

- `--kv-resident` with a number of positions: the streamed pool of the Qwen4 families holds
  4-position blocks, which share their block means. The whole cache stays on the device.
- `--tensor-attention positions` and `--graft`.
- Gemma 4. A full-attention block of it stores its values alone and derives each key by position
  from them. A sealed cache has to store the keys too: `sk4v4` would take 5,560 bytes a token on the
  26B and `sk2v2` 3,000, against 2,880 for `rk4v4`. Sealing the values alone at two bits would be
  smaller, but an emulation of it on the 26B (Google's QAT, eight windows of 8,192 code tokens)
  scored a perplexity of 23.56 against 21.02 in F16 and 20.40 with `rk4v4`. On the 150 look-ups of
  [Sealed KV](https://iamwavecut.github.io/ninfer-all/docs/memory.html#sealed-kv) it answered 104
  against 106 and 108.
- DeepSeek-V4.1-Flash and Hy4-Flash, which keep the caches of their releases.

MTP blocks and drafters beside a sealed cache keep `rk4v4` rows (`unsealed_kv_storage`): their
provisional rows are rewritten every round.

## Checks

`ninfer_kv_sealed_test` seals pages with the device kernel and compares every byte with an
independent host encoder, and compares dense and sparse attention with an FP64 evaluation over the
decoded rows, across page boundaries, taps, gates, relative bias and batches, and Mistral 5's
selected positions with their masks at 16 and 32 query heads. The real-artifact
tests of each family take `NINFER_TEST_KV`.
