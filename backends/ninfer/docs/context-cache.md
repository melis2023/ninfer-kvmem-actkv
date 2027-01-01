# Server context cache

Select a cache tier and control prefix reuse.

[Return to HTTP serving](https://iamwavecut.github.io/ninfer-all/docs/serving.html)

## Choose the cache

The Qwen3.5 server normally uses the [hybrid cache](https://iamwavecut.github.io/ninfer-all/docs/maintainer/hybrid-prefix-cache-spec.html).
It can reuse matching prompt blocks and recurrent snapshots. Use `--host-cache-mib` to set the host budget.
A value of zero keeps that cache on the GPU.

Select `--use-original-prefix-caching` for the [checkpoint catalog](https://iamwavecut.github.io/ninfer-all/docs/maintainer/resource-scheduling-and-context-cache.html).
Options specific to the catalog, including `--disk-kv-path`, also select it.
For other model families, see [whole-sequence reuse](#context-cache-of-the-other-families).
Check [cache flags](https://iamwavecut.github.io/ninfer-all/docs/server-options.html#prefix-caching) before combining policies.

### Host memory

The budget is a ceiling. On native Linux every cache pins a reserve at startup and more memory in
the background as its entries fill what it holds, so a light load leaves the rest of the budget to
other processes. The cache evicts only at the budget. It stops growing where more would leave the
host less than 1 GiB of available memory, and works within what it holds until the next start.
`ninfer:context_occupancy{pool="host_pinned_bytes"}` shows the memory a cache holds.

The growing part is host memory that the NVIDIA driver allocates, because the driver can add it
without holding up the GPU's work. The kernel does not count it in a container's memory use.
Drivers 550, 580, 595, 610 and 620 have it, driver 535 does not. Without it the caches pin the whole
budget at startup. On Windows and WSL2 the Qwen3.5 family does so too
([Windows](https://iamwavecut.github.io/ninfer-all/docs/build-windows.html#build)).

On an RTX 4090 with an EPYC 7742 and the default 8 GiB budget, Qwen3.8-27B was ready in 4.8 s
instead of 8.6 to 8.9 s and used 6.5 GiB of host memory instead of 9.1 GiB after six conversations.
Qwen4-35B-A3B with experts in host memory used 35.8 GiB instead of 43.3 GiB while idle, and 38.0 GiB
after a chat with images. Times over the five loads measured, with the cache growing beside
requests, stayed within 1% of the build before. With `--disk-kv-restore`, the first turn of each
conversation after a restart took 15 to 25 ms more, about 405 ms, while the cache grew for it
(2026-12-31).

## Disk tier

`--disk-kv-path DIR` adds a disk tier under the Host tier. When a private continuation is evicted,
by pressure or by the catalog limit, it is written there before its memory is released: its KV pages
as a prefix chain, the StateImage at its endpoint, and the tail page and StateImage of its rewrite
seam and of its three earliest long anchors. The continuations still resident at shutdown are
written the same way. Pages are keyed by the prefix digest at their last token and by the execution
profile, so an identical prefix is stored once, and the files survive restarts. Each artifact (and
each [DSpine](https://iamwavecut.github.io/ninfer-all/docs/maintainer/dspine.html) drafter beside it) gets its own subdirectory and each KV format,
stride and YaRN setting its own files, so one model or profile never restores another's KV. `--disk-kv-gib` (default 64) is the total budget, split
65/25/10 across Main KV, Backend KV and StateImages (85/15 without a backend); the least recently
used page goes first. The files are sparse until written, and a torn page fails its CRC and reads as
a miss. Gemma 4, Flint, Mistral 5 Nano, Muse Glimmer, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and
Qwen3.8-Flash-Next keep a disk tier of their own ([below](#context-cache-of-the-other-families)).

With `--disk-kv-restore`, a request with no resident prefix looks for the longest frontier `E` on
disk whose StateImage and KV chain match its own prompt, is admitted as reusing `E`, and has `[0, E)`
copied into its sequence before prefill starts at `E`; under MTP the StateImage's hidden state
extends the draft KV to `E`. A restore is abandoned after 8 seconds, and any miss or failure falls
back to recomputing the prompt, so a result never depends on the disk contents. Restores read with
eight threads and run on the engine thread, so other lanes pause during one; media prompts are never
restored. Without the flag the tier only writes. Writes of an evicted owner during admission proceed
a batch at a time between decode rounds; an owner released elsewhere is written within 20 seconds,
and shutdown writes for at most 60.

On Windows, a build configured with `-DNINFER_DIRECTSTORAGE=ON` fetches the DirectStorage 1.3
runtime and offers `--disk-kv-directstorage`: a restore then reads its pages into host memory
through a DirectStorage queue, every page of a staging batch in flight at once, instead of copying
from the mapped files. Each page is still checked against its CRC, and a batch that fails or does
not complete within 10 seconds falls back to the mapped reads. This path has been checked to compile
against Windows headers but has not been run.

## The tokens of earlier replies

The cache holds a reply as the tokens the model sampled. The next prompt brings that reply back as
text, and a model can spell a text in other tokens than the tokenizer does: one such place would end
the match there. In every family the server therefore keeps the sampled tokens of recent replies
and gives them back to the prompt where the returned text is the same:

- A reply counts as returned when the rendered conversation is the same from its start to the
  end of a run of ordinary text (the reasoning, the answer or a call's arguments between two of the
  model's marker tokens). An edit keeps the runs before it.
- The prompt's text never changes. Everything else takes the tokenizer's tokens: edited or trimmed
  text, a tool call whose JSON the client wrote again in another form, a reply another server
  wrote.
- Only the runs that differ from the tokenizer's are kept, in up to 16 MiB of host memory, the least
  recently used going first. A restart or `POST /v1/cache/clear` empties it, so the first turn
  after one can still read a reply again.
- A prompt that fits the context only in the tokenizer's tokens takes those.
- With `--no-prefix-reuse` a prompt takes the tokenizer's tokens only. So do the prompts of
  `/completion` and `/v1/completions`.

`sampled_tokens` in the [request log](https://iamwavecut.github.io/ninfer-all/docs/request-logs.html#structured-request-log) counts the prompt tokens taken this way.

## Context cache of the other families

Gemma 4, Flint, Mistral 5 Nano, Muse Glimmer, DeepSeek-V4.1, Hy4-Flash, Inkling 2 and
Qwen3.8-Flash-Next (with [dense Qwen4](https://iamwavecut.github.io/ninfer-all/docs/qwen4-dense.html)) keep a context cache of their own: images of a sequence's whole state
in pinned host memory, within
`--host-kv-mib` (or `--host-cache-mib`, 8 GiB by default). A sequence's state goes to an image
before another request takes the sequence, and so does the state where the frontend marks a prefix
that requests share, when copying it back costs less than computing it again; each family's guide
says what an image holds ([Gemma 4](https://iamwavecut.github.io/ninfer-all/docs/gemma4.html#prefix-reuse), [Flint](https://iamwavecut.github.io/ninfer-all/docs/flint.html#prefix-reuse),
[Mistral 5 Nano](https://iamwavecut.github.io/ninfer-all/docs/mistral5.html#prefix-reuse),
[DeepSeek-V4.1](https://iamwavecut.github.io/ninfer-all/docs/deepseek-v41.html#prefix-reuse), [Inkling 2](https://iamwavecut.github.io/ninfer-all/docs/inkling2.html#prefix-reuse),
[Qwen3.8-Flash-Next](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#sequences-kv-and-the-context-cache)). A prompt on any
sequence resumes from the longest image it starts with. If another request stores a longer match
before the first prefill step, the waiting request can advance to it even after it has loaded a
shorter prefix. The final reuse count includes only the longest match. Once the prompt has
computed any tokens, it keeps that state. Qwen4 and Flash-Next can also share the active
sequence's [complete KV pages](#shared-pages).

When space runs out, the store keeps prefixes with more recent branches first, then those with
more successful restores, then the most recently used. Several checkpoints along one branch
count once. A lookup or a duplicate save gives no hit. A new tail can be skipped if it would
displace a reused prefix. A requested restore or explicit session save can still make room.

The store ages this history as it handles new images and restores. One window is the number of
images of that size the host budget holds, with a minimum of eight. Each idle window halves the
hit count (at most 16), and a branch has weight only in its first window after use. Skipped
admissions also advance the clock. Leaving the server idle does not age the cache.

The store skips images larger than its budget, even with a disk tier. An image of a 6,434-token
prompt takes 3.1 GiB on Gemma 4 31B. Where a chat request's
last message ends, a sequence keeps a snapshot on the device instead of an image, which a repeat of
the prompt resumes from, and so does the next turn when the template renders what followed
differently; it goes to an image when another request takes the sequence. A next turn that keeps
what the template put after that message resumes past it: Gemma 4, Flint, Inkling 2 and Muse Glimmer take
the sequence back to where the new prompt departs from what it read, when their sliding-window rings
still hold that position's window; DeepSeek-V4.1, whose images take about 1 KB a position, keeps an
image where the last message ends and its snapshot where the prompt ends. Beyond that:

- **A document, then another question.** A prompt whose last message holds at least 768 tokens
  also keeps an image inside it, at the last multiple of 256 tokens at least 512 tokens before the
  message ends; with a shorter last message after one that long, at the boundary between them;
  never inside an image or video, and none within 64 tokens of another state the prompt keeps. A
  later prompt with the same document and a different question of up to 512 tokens resumes there,
  in the same message or the next. Inkling 2 on an RTX 3090, a record table and a question in one
  5,130-token user message: a different question reused 4,608 tokens, and its prompt took about
  480 ms instead of 2,565 ms. With experts in host memory or the artifact's files each prompt step
  copies or reads the experts it routes to, so a checkpoint between two step ends would cost every
  such prompt one more pass of them; the checkpoint then moves down to the end of a prompt step,
  counted from where the prompt resumes (every span of up to eight chunks, 16,384 tokens with host
  experts on an RTX 3090 or RTX 4090, every chunk where the device cache holds every expert, and
  the prompt's other kept states), and a prompt with no such end in reach keeps none. A prompt
  chunk's rows round with the chunk, so a prompt whose checkpoint lies off that grid can get
  another reply with its experts off the GPU than on it (a 2,305-token Gemma 4 prompt cut at 1,792
  tokens against 2,048). On
  DeepSeek-V4.1 with host experts, a checkpoint inside the span had made a 4,808-token prompt take
  7.4 s instead of 5.2 s, and a different question then 2.0 s instead of 4.6 s; Gemma 4, Flint and
  Inkling 2 measured the same trade ([prompt
  spans](https://iamwavecut.github.io/ninfer-all/docs/performance-gemma-flint.html#prompt-spans-with-host-and-disk-experts)). Qwen3.8-Flash-Next keeps the state inside its
  span and needs no move. The prompt that keeps a checkpoint pays for it: Inkling 2's first
  question above took 2,597 ms instead of 2,472 ms without one (its last chunk runs in two steps
  and the image is copied), and on DeepSeek-V4.1 a 20,459-token prompt with its checkpoint at
  16,384 took 17.0 s instead of 14.9 s, since the state kept there makes blocks 21 to 39 run the
  two chunks before it ([the prefill tail](https://iamwavecut.github.io/ninfer-all/docs/deepseek-execution.html#the-prefill-tail)); a different question
  then took 4.6 s instead of 13.7 s.
- **An edit before the last message.** A prompt that departs from what a sequence or an image
  read before its last message (an earlier message edited or dropped) resumes before that
  departure, and also keeps an image at the last multiple of 256 tokens at or before it, past where
  it resumed and at least 1,024 tokens in (128 on Qwen3.8-Flash-Next); never inside an image or
  video, and none within 64 tokens of another state the prompt keeps. The conversation's next
  prompt, which keeps that edit and departs after it, resumes there instead of at the shared
  prefix. Inkling 2 with host experts on an RTX 3060, three requests of a conversation whose
  fourth and then sixth message changed
  ([#547](https://github.com/iamwavecut/ninfer-all/issues/547)): the third, 60,444 tokens, reused
  30,464 instead of 11,162 and took 31.9 s instead of 49.3 s; the second, which keeps the image,
  took 48.7 s against 49.0 s.
- **Disk tier.** With `--disk-kv-path DIR` the lowest priority images go to files, one each,
  in a directory per artifact, KV format and drafter beneath `DIR`, within `--disk-kv-gib`;
  without it they are dropped. A clean stop writes the images still only in host memory there too.
  With `--disk-kv-restore` a prompt also resumes from a file, also one a previous run left; without
  it the tier only writes. Inkling 2 with a 400 MiB host budget: the
  different question read its 320 MiB image back from disk, and its prompt took about 690 ms.
- **Prefix cache file.** With `--prefix-cache-file PATH` the server writes every image to `PATH` at
  a clean stop, the highest priority first, and reads them back at startup while the host budget
  holds them; a file another build wrote is not read. Inkling 2 after the probe above: 29 images in
  8.46 GB.
- **Session slots.** `POST /slots/{id}` saves and restores a sequence's session through the same
  images ([Slots](https://iamwavecut.github.io/ninfer-all/docs/server-endpoints.html#slots)).

### Stable prefill

On Qwen4 and Flash-Next, a concurrent request can introduce a cache checkpoint in the
middle of a prompt chunk. A shorter matrix product can round differently. Even with
temperature zero, the next token can then change.

Use `--stable-prefill` to keep the same text prefill steps with and without prefix reuse.
The engine starts at token zero and runs one chunk at a time, including a shorter final
chunk when needed. It rounds cache markers and shared prefixes down to a whole number of
chunks. A repeat must still compute the chunk that contains the last prompt token to obtain
its logits. For a common prefix of 1,698 tokens and `--prefill-chunk 512`, readers can reuse
1,536 tokens and compute the remaining 162 prefix tokens with their own question.

This mode can increase time to first token. In particular, short prompts have no complete
chunk to reuse. The engine does not pack prompts together or resume from a generated
continuation. Media prompts and branched reads bypass prefix reuse in this mode. The cache
stores these text checkpoints separately for each effective chunk size.

For comparisons, keep the same weights, device split, chunk size, KV format and decoding
settings. This option controls prompt boundaries. It does not fix a sampling seed or make
different GPU kernels, model builds or speculative decoders numerically identical.

### Shared pages

With `--host-cache-sharing` (the default), concurrent Qwen4 and Flash-Next text requests can
share a prefix even inside an unmarked message. The first request saves the state at the fork.
While those pages are live, other sequences that restore the image refer to the same complete
64-token KV pages, their scales and the target indexer's 16 [pooled keys](https://iamwavecut.github.io/ninfer-all/docs/flash-memory.html#pooled-index-keys) per page. This
works with resident and streamed KV. A rewind into a shared page copies the page and its pooled
keys before the sequence writes to it. The incomplete index block, the MTP index, any page that
MTP can still update, recurrent state and streamed device replicas stay private.
`RuntimeStats::shared_kv_tokens` counts the duplicate positions avoided. Startup still reserves
enough space for unrelated requests. `--no-host-cache-sharing` disables both kinds of sharing.

An image starts with the append-only KV of its whole 1,024-token blocks, block after block, and a
later image of the same conversation takes the 8 MiB pages that such blocks fill from the earlier
image and copies only what follows: the new blocks, the part of the last page, and the state that
every token changes (recurrent state, sliding-window rings, the drafter's). A page goes back to the
pool with the last image that holds it. With `--no-host-cache-sharing` every image is a whole copy,
so a conversation whose sequence other requests take between its turns keeps its first tokens' KV
once a turn.

Two images share a page only where one sequence wrote it, or loaded it from the other image:
conversations that only start with the same tokens keep their own copies, and after an edited or
regenerated turn the images share the pages before it. The prefix cache file holds a shared page
once and shares it again when it is read back; the disk tier's and the slots' files hold whole
images. Images written with and without sharing do not load into each other. A resumed prompt
continues from the same bytes either way.

Two chats that took turns on one sequence, with a 12 GiB budget on an RTX 3090 (DeepSeek-V4.1
without its Engram table): the images' host memory after five turns of each chat, and the prefix
cache file after 18 requests, the later ones also on a branch of one chat.

| Model | Tokens a chat | Images, off | Images, on | File, off | File, on |
|---|---:|---:|---:|---:|---:|
| Qwen4-35B-A3B UD-IQ1_S, `int8` KV | 17.7K | 5.16 GiB | 2.54 GiB | 12.36 GB | 4.48 GB |
| Flint UD-Q4_K_XL, host experts | 10.8K | 3.87 GiB | 1.62 GiB | 11.23 GB | 3.33 GB |
| Gemma 4 26B-A4B | 17.4K | 8.17 GiB | 6.12 GiB | 12.46 GB | 11.43 GB |
| Inkling 2 Mini UD-IQ4_XS | 11.5K | 9.42 GiB | 6.73 GiB | 12.37 GB | 12.59 GB |
| DeepSeek-V4.1-Flash Coder IQ2_XXS, host experts | 10.8K | 0.25 GiB | 0.24 GiB | 0.49 GB | 0.37 GB |

By the 18th request Gemma 4 and Inkling 2 had dropped images for the budget without sharing and
none with it. They gain less because their sliding-window rings are not shared, and DeepSeek-V4.1
because its images are a few pages long. Answers and cached tokens were the same with and without
sharing in every request, also after a restart through the file. The 18 requests took 19.4 s
without it and 15.7 s with it on Qwen4-35B-A3B, 12.2 and 11.9 s on Gemma 4, 18.1 and 17.8 s on
Inkling 2, 100.0 and 100.1 s on DeepSeek-V4.1 (one run each), and 13.1 and 12.7 to 12.8 s on Flint
(two runs).

Restoring a state block by block takes longer, and saving one that shares its pages far less. Two
Qwen4-35B-A3B UD-IQ1_S chats of 119K and 228K tokens that took turns on one sequence of an RTX 3090
(`int8` KV, a 40 GiB budget, one run each way), in each chat's four later turns:

| | 119K tokens, whole copies | 119K, shared | 228K, whole copies | 228K, shared |
|---|---:|---:|---:|---:|
| Restore | 60-61 ms | 69-70 ms | 113-114 ms | 130-131 ms |
| Save | 62 ms | 2.8-3.6 ms | 115-116 ms | 3.2-3.6 ms |
| Time to first token | 1.36-1.58 s | 0.22 s | 0.42-0.93 s | 0.29-0.30 s |

A chat's first image is a whole copy either way: at 226,560 tokens it took 115 ms as it was and
144 ms in blocks. Without sharing the time to first token includes pinning host pages for the whole
copies.

A prompt resumed from an image read back from the disk tier, the prefix cache file or a slot file
gets the same greedy tokens and log probabilities as one resumed from the image the live server
kept (Inkling 2, four questions after a restart, each way).
