"""Orchestration: the federated run and the two baselines."""
import os
import time

import numpy as np
import pandas as pd

from node import EdgeNode, transfer_ms
from privacy import dp_noise, pairwise_masks, quantize

FLOAT = 8  # bytes per float64 on the wire


def _make_nodes(dfs, features, label, db_dir, run_id, bandwidths, slowdowns):
    nodes = []
    for i, df in enumerate(dfs):
        path = ":memory:"
        if db_dir:
            os.makedirs(db_dir, exist_ok=True)
            path = os.path.join(db_dir, f"{run_id}_node{i}.duckdb")
            if os.path.exists(path):
                os.remove(path)
        node = EdgeNode(i, df, features, label, path,
                        bandwidth_mbps=bandwidths.get(i, 10.0))
        node.slowdown = slowdowns.get(i, 1.0)  # simulated weak hardware
        nodes.append(node)
    return nodes


def run_federated(server, dfs, features, label, run_id, description,
                  rounds=30, steps=5, lr=0.5, sample_pct=None,
                  dp=None, secure_agg=False, quant_bits=None,
                  deadline_factor=None, bandwidths=None, slowdowns=None,
                  db_dir=None, seed=0):
    """FedAvg where node training and server aggregation both run in SQL.

    dp=(clip, sigma)       differential-privacy noise on each update
    secure_agg=True        pairwise masking; server only learns the sum
    quant_bits=8           quantize weights before upload
    deadline_factor=3      per round, drop nodes slower than 3x the median
    """
    if secure_agg and (deadline_factor or quant_bits):
        raise ValueError("Pairwise masking needs every node, unquantized.")
    rng = np.random.default_rng(seed)
    server.clear_run(run_id)
    nodes = _make_nodes(dfs, features, label, db_dir, run_id,
                        bandwidths or {}, slowdowns or {})
    F, d = len(features), len(features) + 1
    total_bytes, sim_ms, node_compute = 0, 0.0, 0.0

    # Phase 1: federated preprocessing (one extra exchange)
    stats = {n.id: n.local_stats() for n in nodes}
    norm = server.merge_stats(run_id, stats)
    for n in nodes:
        n.apply_normalization(norm)
    up, down = FLOAT + 2 * F * FLOAT, 2 * F * FLOAT
    total_bytes += len(nodes) * (up + down)
    sim_ms += max(n.transfer_ms(up) + n.transfer_ms(down) for n in nodes)

    # Phase 2: initial global model
    w = np.zeros(d)
    server.save_model(run_id, 0, w)
    acc, f1 = server.evaluate(w, norm)
    round_rows = [(run_id, 0, 0.0, 0, acc, f1)]

    # Phase 3: training rounds
    for r in range(1, rounds + 1):
        updates, logs = {}, []
        for n in nodes:
            w_k, loss, cms = n.local_train(w, steps, lr, sample_pct, seed=r * 100 + n.id)
            cms *= n.slowdown
            node_compute += cms
            if dp:
                w_k = dp_noise(w_k, w, dp[0], dp[1], rng)
            up_bytes = d * FLOAT
            if quant_bits:
                w_k, up_bytes = quantize(w_k, quant_bits)
            up_bytes += FLOAT                        # n_rows
            rt = n.transfer_ms(d * FLOAT) + cms + n.transfer_ms(up_bytes)
            updates[n.id] = (w_k, n.n_rows)
            logs.append([run_id, r, n.id, n.n_rows, loss, cms, up_bytes, d * FLOAT, rt, True])

        rts = np.array([l[8] for l in logs])
        cutoff = np.median(rts) * deadline_factor if deadline_factor else np.inf
        for l in logs:
            l[9] = bool(l[8] <= cutoff)
        included = [l[2] for l in logs if l[9]]

        masks = pairwise_masks(included, d, r) if secure_agg else {}
        for nid in included:
            w_k, n_rows = updates[nid]
            payload = n_rows * np.asarray(w_k) + masks.get(nid, 0)
            server.receive_update(run_id, r, nid, payload, n_rows)

        t0 = time.perf_counter()
        w = np.array(server.fedavg(run_id, r, included))
        agg_ms = (time.perf_counter() - t0) * 1000

        # Synchronous round lasts as long as the slowest included node;
        # with a deadline the server stops waiting at the cutoff.
        wait = min(rts.max(), cutoff)
        sim_ms += wait + agg_ms
        total_bytes += sum(l[6] + l[7] for l in logs)
        server._insert("node_round_log", pd.DataFrame(logs, columns=[
            "run_id", "round", "node_id", "n_rows", "local_loss", "compute_ms",
            "bytes_up", "bytes_down", "round_trip_ms", "included"]))
        acc, f1 = server.evaluate(w, norm)
        round_rows.append((run_id, r, wait + agg_ms, len(included), acc, f1))

    server._insert("round_log", pd.DataFrame(round_rows, columns=[
        "run_id", "round", "sim_round_ms", "nodes_included", "test_acc", "test_f1"]))
    server._insert("run_summary", pd.DataFrame([(
        run_id, description, acc, f1, f1, total_bytes, sim_ms, node_compute)],
        columns=["run_id", "description", "test_acc", "test_f1", "node0_f1",
                 "total_bytes", "sim_time_ms", "node_compute_ms"]))
    return w


def run_centralized(server, dfs, features, label, rounds=30, steps=5, lr=0.5,
                    bandwidths=None):
    """Baseline: ship every raw row to one place and train there."""
    run_id = "centralized"
    server.clear_run(run_id)
    bandwidths = bandwidths or {}
    pooled = pd.concat(dfs, ignore_index=True)
    center = EdgeNode(-1, pooled, features, label)
    st = center.local_stats()
    norm = {f: (s / n, np.sqrt(ss / n - (s / n) ** 2)) for f, (n, s, ss) in st.items()}
    center.apply_normalization(norm)

    row_bytes = (len(features) + 1) * FLOAT
    total_bytes = len(pooled) * row_bytes
    # Each node uploads its raw table over its own link, in parallel.
    sim_ms = max(transfer_ms(len(df) * row_bytes, bandwidths.get(i, 10.0))
                 for i, df in enumerate(dfs))

    w = np.zeros(len(features) + 1)
    rows = [(run_id, 0, 0.0, 0, *server.evaluate(w, norm))]
    compute = 0.0
    for r in range(1, rounds + 1):
        w, _, cms = center.local_train(w, steps, lr)
        compute += cms
        rows.append((run_id, r, cms, 1, *server.evaluate(w, norm)))
    sim_ms += compute
    acc, f1 = rows[-1][4], rows[-1][5]
    server._insert("round_log", pd.DataFrame(rows, columns=[
        "run_id", "round", "sim_round_ms", "nodes_included", "test_acc", "test_f1"]))
    server._insert("run_summary", pd.DataFrame([(
        run_id, "Centralized (all raw data shipped)", acc, f1, f1, total_bytes,
        sim_ms, 0.0)], columns=["run_id", "description", "test_acc", "test_f1",
                                "node0_f1", "total_bytes", "sim_time_ms",
                                "node_compute_ms"]))
    return w


def run_local_only(server, dfs, features, label, rounds=30, steps=5, lr=0.5):
    """Baseline: every node trains alone on its own data; nothing is shared."""
    run_id = "local_only"
    server.clear_run(run_id)
    accs, f1s, compute = [], [], 0.0
    for i, df in enumerate(dfs):
        node = EdgeNode(i, df, features, label)
        st = node.local_stats()
        norm = {f: (s / n, max(np.sqrt(ss / n - (s / n) ** 2), 1e-9))
                for f, (n, s, ss) in st.items()}
        node.apply_normalization(norm)
        w = np.zeros(len(features) + 1)
        for _ in range(rounds):
            w, _, cms = node.local_train(w, steps, lr)
            compute += cms
        acc, f1 = server.evaluate(w, norm)
        accs.append(acc)
        f1s.append(f1)
    server._insert("run_summary", pd.DataFrame([(
        run_id, "Local-only (no sharing), mean over nodes", float(np.mean(accs)),
        float(np.mean(f1s)), f1s[0], 0, compute / len(dfs), compute)],
        columns=["run_id", "description", "test_acc", "test_f1", "node0_f1",
                 "total_bytes", "sim_time_ms", "node_compute_ms"]))
    return accs, f1s