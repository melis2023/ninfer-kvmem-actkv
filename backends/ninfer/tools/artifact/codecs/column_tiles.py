"""MXFP4 blocks between their rows (gguf_blocks_v1) and column_tiles_m64_v1."""

from __future__ import annotations

import numpy as np

from ..layouts import COLUMN_TILE_ROWS, column_tiles_geometry


def _shaped(data, shape: tuple[int, int]) -> tuple[np.ndarray, int]:
    geometry = column_tiles_geometry("gguf_mxfp4", shape)
    words = np.frombuffer(data, np.uint8)
    if words.size != geometry.payload_bytes:
        raise ValueError(f"expected {geometry.payload_bytes} bytes of MXFP4 blocks, got {words.size}")
    return words, geometry.blocks_per_row


def encode_column_tiles(rows, shape: tuple[int, int]) -> bytes:
    """The stored rows of whole 64-row tiles as those tiles."""
    words, blocks = _shaped(rows, shape)
    stored = words.reshape(-1, COLUMN_TILE_ROWS, blocks, 17).transpose(0, 2, 1, 3)
    out = np.empty((len(stored), blocks, COLUMN_TILE_ROWS * 17), np.uint8)
    out[..., :COLUMN_TILE_ROWS] = stored[..., 0]
    # [tile, block, eight rows, half of them, row, byte]: one code byte has two columns of a row.
    codes = stored[..., 1:].reshape(len(stored), blocks, -1, 2, 4, 16)
    first, second = codes[:, :, :, 0], codes[:, :, :, 1]
    columns = np.concatenate(((first & 15) | (second << 4), (first >> 4) | (second & 240)), axis=-1)
    out[..., COLUMN_TILE_ROWS:] = np.moveaxis(columns, -1, 2).reshape(len(stored), blocks, -1)
    return out.tobytes()


def decode_column_tiles(tiles, shape: tuple[int, int]) -> bytes:
    """encode_column_tiles' rows again."""
    words, blocks = _shaped(tiles, shape)
    stored = words.reshape(-1, blocks, COLUMN_TILE_ROWS * 17)
    out = np.empty((len(stored), COLUMN_TILE_ROWS, blocks, 17), np.uint8)
    out[..., 0] = stored[..., :COLUMN_TILE_ROWS].transpose(0, 2, 1)
    columns = stored[..., COLUMN_TILE_ROWS:].reshape(len(stored), blocks, 32, -1, 4)
    low, high = np.split(np.moveaxis(columns, 2, -1), 2, axis=-1)  # columns j and j + 16
    codes = np.stack(((low & 15) | (high << 4), (low >> 4) | (high & 240)), axis=3)
    out[..., 1:] = codes.reshape(len(stored), blocks, COLUMN_TILE_ROWS, 16).transpose(0, 2, 1, 3)
    return out.tobytes()
