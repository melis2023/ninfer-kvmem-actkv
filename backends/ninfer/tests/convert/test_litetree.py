"""The LiteTree head's arithmetic: shape, normalization and a valid tree."""

from pathlib import Path

import numpy as np
import pytest

from tools.convert.litetree import K, R, ROWS, SLOTS, build_tree, head_scores

RELEASED = Path(r"I:\model\loras\solospec\litetree\head.safetensors")


@pytest.fixture(scope="module")
def state():
    if not RELEASED.exists():
        pytest.skip("the released LiteTree head is not downloaded")
    from safetensors.numpy import load_file

    return {name: value.astype(np.float32) for name, value in load_file(str(RELEASED)).items()}


def inputs(seed=5, vocab=100):
    rng = np.random.default_rng(seed)
    ids = rng.integers(0, vocab - 1, size=(ROWS, K)).astype(np.int64)
    logits = rng.normal(size=(ROWS, K)).astype(np.float32)
    lp = logits - np.log(np.exp(logits).sum(-1, keepdims=True))
    hidden = rng.normal(size=(ROWS, 5120)).astype(np.float32)
    unary = rng.normal(size=vocab).astype(np.float32)
    child = rng.normal(size=(vocab, R)).astype(np.float32)
    parent = rng.normal(size=(vocab, R)).astype(np.float32)
    return ids, lp, 3, hidden, unary, child, parent


def test_head_scores_are_normalized(state):
    ids, lp, root, hidden, unary, child, parent = inputs()
    scores = head_scores(state, ids, lp, root, hidden, unary, child, parent)
    assert scores.shape == (ROWS, SLOTS, K)
    assert np.isfinite(scores).all()
    mass = np.exp(scores).sum(-1)
    assert (mass > 0.0).all() and (mass < 1.0).all()


def test_tree_is_a_valid_best_first_tree(state):
    ids, lp, root, hidden, unary, child, parent = inputs()
    scores = head_scores(state, ids, lp, root, hidden, unary, child, parent)
    tokens, parents, depths = build_tree(scores, ids, seed=root)
    assert tokens.shape == parents.shape == depths.shape == (32,)
    assert tokens[0] == root and parents[0] == -1 and depths[0] == 0
    assert set(tokens[1:].tolist()) <= set(ids.reshape(-1).tolist())
    for node in range(1, 32):
        assert 0 <= parents[node] < node
        assert depths[node] == depths[parents[node]] + 1
