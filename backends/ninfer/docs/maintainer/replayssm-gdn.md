# ReplaySSM for Gated DeltaNet

During [speculative decoding](https://iamwavecut.github.io/ninfer-all/docs/drafting.html), the target verifies several inputs before it knows the accepted length.
ReplaySSM stores the inputs to each recurrent transition. It can then reconstruct the committed state from one checkpoint.
The replay must reproduce the finite-precision path of verification exactly.

## Select the committed inputs

For D proposed tokens, verification reads T = D + 1 inputs. The first is the pending anchor.
The remaining inputs are the draft tokens. With A accepted drafts, the target permits A + 1 outputs.
The last output is a correction or bonus token. It has not yet entered the recurrence.

Let m be the number of outputs retained after applying terminal conditions, from zero through A + 1.
Advance the state by **m inputs**. For D = 5, A = 3 and m = 2, replay the anchor and draft 1.
Draft 2 becomes the next pending anchor. With m = 0, keep the checkpoint.

## Record and replay

For each value head h, select its grouped key and query head with `floor(h / (Hv / Hq))`.
Store raw K and V at their original precision and the gate inputs g and beta at their original rounding boundary.
The query contributes to the output only. Each value head has its own state S.

```text
k       = raw_k / sqrt(sum(raw_k * raw_k) + epsilon)
q       = raw_q / sqrt(sum(raw_q * raw_q) + epsilon)
decayed = exp(g) * S
read    = decayed @ k
delta   = beta * (v - read)
S       = decayed + outer(delta, k)
output  = (S @ q) / sqrt(128)
```

Verification emits outputs and records without overwriting the committed checkpoint.
Replay starts at the same checkpoint and consumes exactly the first m records in order.
It can omit query normalization and output projection. Each correction still reads the state from the previous replay step.

Keep the normalization reduction, gate evaluation, accumulation order, tile shape, FMA contraction and state casts identical.
Moving decay through the reduction or storing a rounded intermediate changes the transition.
A one-step discrepancy can affect every later token. If the checkpoint and each transition match bitwise,
induction gives the same state at every accepted prefix.

For a causal convolution of width W, record each projected column. Keep the final W − 1 columns
of the old history followed by the first m new columns. Discard the rejected suffix.
Commit this history and the recurrent state at the same [transaction boundary](https://iamwavecut.github.io/ninfer-all/docs/maintainer/engine-architecture.html#commit-and-publication).

## Memory per sequence

Let L count GDN layers, Hq and Hv count query and value heads, K and V denote head dimensions,
and C count projected convolution channels. For FP32 state, BF16 columns, BF16 raw K/V and FP32 gates, sizes in bytes are

```text
one recurrent image = 4 * L * Hv * V * K
convolution history = 2 * L * C * (W - 1)
one GDN record      = 2 * L * (Hq * K + Hv * V) + 8 * L * Hv
one column record   = 2 * L * C
verification log    = T * (one GDN record + one column record)
```

Both examples have K = V = 128 and W = 4. The snapshot column includes convolution history.
The log covers every verified position, even when the final accepted prefix is short.

| Model | L / Hq / Hv / C | Snapshot MiB | Record MiB | Log at T = 6 (MiB) | Log at T = 16 (MiB) |
|---|---|---:|---:|---:|---:|
| Qwen 27B | 48 / 16 / 48 / 10,240 | 146.8125 | 1.705078 | 10.230469 | 27.281250 |
| Qwen 35B-A3B | 30 / 16 / 32 / 8,192 | 61.40625 | 0.827637 | 4.965820 | 13.242188 |

The record uses about 1/86 and 1/74 of the respective snapshot space per position.
Commit adds m sequential transitions and one final state write. These ratios describe storage only.
Test every accepted length, including empty and full prefixes, and carry the result into another round.
Check both the independent [Op oracle](https://iamwavecut.github.io/ninfer-all/docs/maintainer/op-development.html) and exact replay against the verification trajectory.

## References

- [SGLang and Miles Add Day-0 Support for Kimi K3](https://www.lmsys.org/blog/2026-07-27-kimi-k3-day0-support)
- [SGLang GDN exact fold](https://github.com/sgl-project/sglang/blob/bc285b2064c0373227cfb6ada77a37e7b8c43510/python/sglang/kernels/ops/attention/fla/gdn_replayssm_spec_fold.py)
- [ReplaySSM: Cache SSM Inputs, Not State](https://tridao.me/blog/2026/replayssm/)
- [Gated Delta Networks](https://arxiv.org/abs/2412.06464)
