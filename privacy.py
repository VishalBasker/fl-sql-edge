"""Constraint mitigations applied at the node before an update is sent."""
import numpy as np


def dp_noise(w_local, w_global, clip, sigma, rng):
    """Differential privacy: clip the update's size, then add Gaussian noise.

    Reported as (clip, sigma). A formal epsilon needs a privacy accountant,
    which is out of scope for the prototype.
    """
    delta = np.asarray(w_local) - np.asarray(w_global)
    norm = np.linalg.norm(delta)
    if norm > clip:
        delta *= clip / norm
    delta += rng.normal(0, sigma * clip, size=delta.shape)
    return np.asarray(w_global) + delta


def pairwise_masks(node_ids, dim, rnd, scale=1e9):
    """Secure aggregation by pairwise masking.

    Every pair (i, j) shares a random vector m_ij (simulating a key agreement).
    Node i adds +m_ij and node j adds -m_ij, so all masks cancel in the sum.
    The server sees each node's payload only as noise, but the total is exact.
    The scale must swamp the real payloads (n_k * w_k can reach ~1e5 here);
    real systems use modular arithmetic so masks hide values perfectly.
    Requires every masked node to report; a dropout leaves masks uncancelled.
    """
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
    """Symmetric uniform quantization. Returns (dequantized weights, bytes)."""
    w = np.asarray(w, dtype=float)
    levels = 2 ** (bits - 1) - 1
    scale = np.max(np.abs(w)) / levels or 1.0
    q = np.round(w / scale)
    return q * scale, int(np.ceil(len(w) * bits / 8)) + 4   # + 4-byte scale