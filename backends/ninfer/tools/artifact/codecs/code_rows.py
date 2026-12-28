"""Values of the code_rows_v1 formats, decoded from the stored bytes (tools/artifact/formats.py)."""

from __future__ import annotations

import torch

from ..formats import CODE_ROW_FORMATS, NF_CENTROIDS, TCQ_COLUMNS, CodeRowFormat

TCQ_STEPS = TCQ_COLUMNS // 4
# A table's codes over the value they stand for.
TCQ_UNIT = 36.0
TCQ_TABLE = 1024  # rows of four codes


def _format(name: str, groups: bool) -> CodeRowFormat:
    spec = CODE_ROW_FORMATS.get(name)
    if spec is None or (spec.group_size is not None) != groups:
        raise ValueError(f"{name!r} is not one of the {'nf' if groups else 'tcq'} formats")
    return spec


def nf_centroids(bits: int) -> torch.Tensor:
    positive = torch.tensor(NF_CENTROIDS[bits], dtype=torch.float32)
    return torch.cat((-positive.flip(0), positive))


def decode_nf(codes: torch.Tensor, scales: torch.Tensor, format: str) -> torch.Tensor:
    """Rows of FP32 values from uint8 ``codes`` ``[n, bytes]`` and FP16 ``scales`` ``[n, groups]``."""
    spec = _format(format, True)
    bits, rows = spec.rate // 4, codes.shape[0]
    # Eight codes are `bits` whole bytes.
    groups = codes.reshape(rows, -1, bits).to(torch.int64)
    word = sum(groups[..., i] << (8 * i) for i in range(bits))
    index = torch.stack([(word >> (bits * j)) & ((1 << bits) - 1) for j in range(8)], -1)
    values = nf_centroids(bits)[index].reshape(rows, scales.shape[1], spec.group_size)
    return (values * scales.to(torch.float32).unsqueeze(-1)).reshape(rows, -1)


def trellis_states(codes: torch.Tensor, format: str) -> torch.Tensor:
    """The hashed 16-bit window of every step, ``[n, trellises, 144]``."""
    rate = _format(format, False).rate
    stream = codes.reshape(codes.shape[0], -1, TCQ_STEPS * rate // 8).to(torch.int64)
    size = stream.shape[-1]
    end = torch.arange(1, TCQ_STEPS + 1) * rate  # of a step's bits, the last one's place excluded
    last = (end - 1) // 8
    word = (stream[..., (last - 2) % size] << 16) | (stream[..., (last - 1) % size] << 8) | (
        stream[..., last]
    )
    x = (word >> (8 * (last + 1) - end)) & 0xFFFF
    x = x ^ (x >> 8)
    x = (x * 34997) & 0xFFFF
    x = x ^ (x >> 7)
    x = (x * 56109) & 0xFFFF
    return x ^ (x >> 9)


def tcq_codes(codes: torch.Tensor, format: str, table: torch.Tensor) -> torch.Tensor:
    """The signed code of every weight, ``[n, k]``, from the INT8 ``table`` ``[1024, 4]``."""
    state = trellis_states(codes, format)
    turn = (torch.arange(4) + (state >> 14).unsqueeze(-1)) & 3
    picked = table.to(torch.int64)[state & (TCQ_TABLE - 1)].gather(-1, turn)
    negative = (state.unsqueeze(-1) >> (10 + torch.arange(4))) & 1
    return torch.where(negative != 0, -picked, picked).reshape(codes.shape[0], -1)


def decode_tcq(
    codes: torch.Tensor, scales: torch.Tensor, format: str, table: torch.Tensor
) -> torch.Tensor:
    """Rows of FP32 values from uint8 ``codes`` ``[n, bytes]`` and FP16 ``scales`` ``[n, 1]``."""
    values = tcq_codes(codes, format, table).to(torch.float32) / TCQ_UNIT
    return values * scales.to(torch.float32).reshape(-1, 1)
