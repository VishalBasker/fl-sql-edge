"""Privacy and cost tools: DP noise, secure-aggregation masks, quantization."""
import numpy as np


def dp_noise(w_local, w_global, clip, sigma, rng):
    delta = np.asarray(w_local) - np.asarray(w_global)
    norm = np.linalg.norm(delta)
    if norm > clip:
        delta *= clip / norm
    delta += rng.normal(0, sigma * clip, size=delta.shape)
    return np.asarray(w_global) + delta


def pairwise_masks(node_ids, dim, rnd, scale=1e9):
    masks = {i: np.zeros(dim) for i in node_ids}
    ids = sorted(node_ids)
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            i, j = ids[a], ids[b]
            m = np.random.default_rng([rnd, i, j]).normal(0, scale, dim)
            masks[i] += m
            masks[j] -= m
    return masks


def quantize(w, bits=8):
    w = np.asarray(w, dtype=float)
    levels = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(w)) / levels or 1.0
    q = np.round(w / scale)
    return q * scale, int(np.ceil(len(w) * bits / 8)) + 4
