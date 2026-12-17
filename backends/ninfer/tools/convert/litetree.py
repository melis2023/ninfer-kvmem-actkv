"""The LiteTree head's arithmetic, as the reference kernels define it.

This is the readable form of `_head_scores_kernel`, `_lattice_sort_kernel` and
`_lattice_tree_lazy_kernel` in NVlabs/SoloSpec's `litetree_kernels.py`: one
score lattice of 31 draft rows by 21 slots by K children, then a best-first
32-node verification tree. Everything is float32 unless a step says otherwise.
"""

import numpy as np

K = 20
SLOTS = K + 1
ROWS = 31
R = 512
MH = 32
HID = 512
NO = 22
NONE_FLOOR = 1e-6
BUDGET = 32


def bf16(values: np.ndarray) -> np.ndarray:
    """Round float32 to BF16 (nearest even), as the kernels' stores do."""
    u = np.ascontiguousarray(values, dtype=np.float32).view(np.uint32)
    lsb = (u >> 16) & 1
    rounded = (u + np.uint32(0x7FFF) + lsb) >> 16 << 16
    return rounded.view(np.float32)


def none_mass(lp: np.ndarray) -> np.ndarray:
    """`none0` of the tail kernel: log of the mass the top-k leaves out."""
    m = lp.max(-1)
    m = np.where(np.isinf(np.abs(m)), 0.0, m)
    e = np.exp(lp - m[:, None])
    mass = np.minimum(np.log(e.sum(-1)) + m, 0.0)
    return np.log(np.maximum(-np.expm1(mass), NONE_FLOOR))


def head_scores(state: dict, ids: np.ndarray, lp: np.ndarray, root: int,
                hidden: np.ndarray, unary: np.ndarray, child: np.ndarray,
                parent: np.ndarray) -> np.ndarray:
    """The normalized log-scores [31, 21, 20] the tree builder consumes.

    ids [31, K] and lp [31, K] are the proposal and its log-probabilities,
    hidden [31, R] the draft hidden states, and unary [V], child [V, R] and
    parent [V, R] the vocabulary projections of the target embedding.
    """
    hidden = np.ascontiguousarray(hidden, dtype=np.float32)
    square = hidden.astype(np.float64) ** 2
    mean_square = square.mean(-1)
    norm = bf16(hidden / np.sqrt(mean_square[..., None] + 1e-5).astype(np.float32))
    none0 = none_mass(lp)

    raw = norm @ state["Wh.weight"].T  # [31, R]
    mu = raw.mean(-1, keepdims=True)
    variance = ((raw - mu) ** 2).mean(-1, keepdims=True)
    hp = (raw - mu) / np.sqrt(variance + 1e-5)  # the layer norm the mix reads and keeps
    mix = np.concatenate((state["M.weight"], state["Wm.weight"]), axis=0).T
    mixed = hp @ mix

    row_weight = np.concatenate(
        (state["mlp.0.weight"][:, :72], state["mlp.0.weight"][:, 2 * K + 1 + 21 + 1 + 21:]),
        axis=1).T
    slot_weight = state["mlp.0.weight"][:, 72:72 + SLOTS].T
    parent_log_p = state["mlp.0.weight"][:, 72 + SLOTS].reshape(-1)
    parent_rank = state["mlp.0.weight"][:, 73 + SLOTS:73 + SLOTS + SLOTS].T
    second_weight = state["mlp.2.weight"].T
    w_plp = parent_log_p
    q_next, q_previous = state["q.weight"][0][:21], state["q.weight"][0][21:]

    result = np.empty((ROWS, SLOTS, K), dtype=np.float32)
    for j in range(ROWS):
        xa = np.zeros(64, dtype=np.float32)
        xa[:K] = lp[j]
        if j >= 1:
            xa[K:2 * K] = lp[j - 1]
        xa[2 * K] = none0[j]
        ia = np.where(np.arange(64) <= 2 * K, np.arange(64), 0)
        xh = mixed[j, R:R + MH]

        ids_j = ids[j]
        lp_j = lp[j]
        s_idx = np.arange(SLOTS)
        has_par = (j >= 1) & (s_idx < K)
        ptok = np.where(has_par, ids[j - 1][np.minimum(s_idx, K - 1)], root)
        plp = np.where(has_par, lp[j - 1][np.minimum(s_idx, K - 1)], 0.0)
        eqm = ptok[:, None] == ids_j[None, :]
        pin = np.where(eqm, np.arange(K)[None, :], K).min(axis=1)

        ids_next = ids[j + 1] if j + 1 < ROWS else np.full(K, -1)
        ids_prev = ids[j - 1] if j >= 1 else np.full(K, -1)
        en = ids_j[:, None] == ids_next[None, :]
        ep = (ids_j[:, None] == ids_prev[None, :]) & (j >= 1)
        rn = np.where(en, np.arange(K)[None, :], K).min(axis=1)
        rp = np.where(ep, np.arange(K)[None, :], K).min(axis=1)
        qcf = q_next[rn] + q_previous[rp]

        a = state["mlp.0.bias"].astype(np.float32) + row_weight[2 * K + 1 + j]
        a = a + (xa[:, None] * row_weight[ia]).sum(0)
        a = a + (xh[:, None] * row_weight[2 * K + 1 + ROWS:2 * K + 1 + ROWS + MH]).sum(0)
        live = s_idx < K
        ws = np.zeros((SLOTS, HID), dtype=np.float32)
        wp = np.zeros((SLOTS, HID), dtype=np.float32)
        ws[live] = slot_weight[s_idx[live]]
        wp[live] = parent_rank[pin[live]]
        pre = a[None, :] + ws + plp[:, None] * w_plp[None, :] + wp
        act = pre * (1.0 / (1.0 + np.exp(-pre)))
        acc = act @ second_weight + state["mlp.2.bias"]

        t = acc[:, K + 1]
        onone = acc[:, K]

        q = (parent[ptok] * (state["g"][j] + mixed[j, :R])[None, :]
             + (state["gh"][j] * hp[j])[None, :])
        acc_q = q @ child[ids_j].T

        temp = np.exp(state["log_a"][j] + t)
        tw = unary[ids_j]
        tl = state["T"][j]
        z = (temp[:, None] * lp_j[None, :] + acc[:, :K] + tl + (tw + qcf)[None, :])
        z = z + state["eq"][j] * eqm
        z = z + acc_q * (1.0 / np.sqrt(R))
        zn = none0[j] + state["bn"][j] + onone
        m = np.maximum(z.max(axis=1), zn)
        lse = m + np.log(np.exp(z - m[:, None]).sum(axis=1) + np.exp(zn - m))
        result[j] = z - lse[:, None]
    return result


def lattice_sort(scores: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per row and slot, the children's rank and score in descending order."""
    ranks = np.zeros(scores.shape, dtype=np.int32)
    ordered = np.zeros(scores.shape, dtype=np.float32)
    for j in range(scores.shape[0]):
        for s in range(SLOTS):
            row = scores[j, s]
            order = sorted(range(K), key=lambda c: (-row[c], c))
            for rank, c in enumerate(order):
                ranks[j, s, c] = rank
                ordered[j, s, c] = row[c]
    return ranks, ordered


def build_tree(scores: np.ndarray, ids: np.ndarray, seed: int,
               budget: int = BUDGET) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The best-first verification tree: token ids, parents and depths."""
    ranks, ordered = lattice_sort(scores)
    ranks = ranks.reshape(-1)
    ordered = ordered.reshape(-1)
    tokens = np.zeros(budget, dtype=np.int64)
    parents = np.zeros(budget, dtype=np.int32)
    depths = np.zeros(budget, dtype=np.int64)
    tokens[0] = seed
    parents[0] = -1

    entries = budget
    sc = np.full(entries, -np.inf, dtype=np.float64)
    cum = np.zeros(entries, dtype=np.float64)
    row = np.zeros(entries, dtype=np.int32)
    slot = np.zeros(entries, dtype=np.int32)
    ptr = np.zeros(entries, dtype=np.int32)
    rk = np.zeros(entries, dtype=np.int32)

    sc[0] = ordered[((ROWS - 1) * SLOTS + SLOTS - 1) * K]
    slot[0] = SLOTS - 1
    rk[0] = ranks[((ROWS - 1) * SLOTS + SLOTS - 1) * K]

    for node in range(1, budget):
        best = int(np.argmax(sc))
        rank = int(rk[best])
        r_w, s_w, p_w, c_w = int(row[best]), int(slot[best]), int(ptr[best]), float(cum[best])
        depth = r_w + 1
        tokens[node] = ids[r_w, rank]
        parents[node] = best
        depths[node] = depth
        mx = sc[best]

        nxt = p_w + 1
        has_next = nxt < K
        base = (r_w * SLOTS + s_w) * K
        nr = int(ranks[base + nxt]) if has_next else 0
        ns = float(ordered[base + nxt]) if has_next else 0.0
        has_child = depth < ROWS
        cbase = (depth * SLOTS + rank) * K
        cr = int(ranks[cbase]) if has_child else 0
        cs = float(ordered[cbase]) if has_child else 0.0

        sc[best] = c_w + ns if has_next else -np.inf
        rk[best] = nr
        ptr[best] = nxt
        sc[node] = mx + cs if has_child else -np.inf
        cum[node] = mx
        row[node] = depth
        slot[node] = rank
        ptr[node] = 0
        rk[node] = cr
    return tokens, parents, depths
