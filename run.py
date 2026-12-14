"""Runs the full experiment suite and writes results to ./results.

Usage:  python run.py
Everything is also logged in results/server.duckdb, so any result can be
re-queried with SQL afterwards (see README for example queries).
"""
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data import FEATURES, LABEL, make_iid, make_nodes, make_test
from fl import run_centralized, run_federated, run_local_only
from server import Server

OUT = "results"
ROUNDS, STEPS, LR = 30, 5, 0.5


def main():
    os.makedirs(OUT, exist_ok=True)
    db = os.path.join(OUT, "server.duckdb")
    if os.path.exists(db):
        os.remove(db)

    noniid = make_nodes(k=8, rows_per_node=200_000)
    iid = make_iid(noniid)
    server = Server(make_test(), FEATURES, LABEL, db)
    common = dict(features=FEATURES, label=LABEL, rounds=ROUNDS, steps=STEPS, lr=LR)

    print("Baselines ...")
    run_centralized(server, noniid, **common)
    run_local_only(server, noniid, **common)

    print("Core federated runs ...")
    w_plain = run_federated(server, noniid, run_id="fedavg_noniid",
                            description="FedAvg, non-IID nodes",
                            db_dir=os.path.join(OUT, "node_dbs"), **common)
    run_federated(server, iid, run_id="fedavg_iid",
                  description="FedAvg, IID nodes", **common)

    print("Privacy ...")
    w_sec = run_federated(server, noniid, run_id="secure_agg",
                          description="FedAvg + secure aggregation (masking)",
                          secure_agg=True, **common)
    gap = np.max(np.abs(w_plain - w_sec))
    print(f"  secure aggregation vs plain FedAvg, max weight difference: {gap:.2e}")
    for sigma in (0.05, 0.2):
        run_federated(server, noniid, run_id=f"dp_sigma{sigma}",
                      description=f"FedAvg + DP noise (clip 1.0, sigma {sigma})",
                      dp=(1.0, sigma), **common)

    print("Computational cost ...")
    run_federated(server, noniid, run_id="sampled_20pct",
                  description="FedAvg, local training on 20% SQL sample",
                  sample_pct=20, **common)
    run_federated(server, noniid, run_id="quant_8bit",
                  description="FedAvg, 8-bit quantized uploads",
                  quant_bits=8, **common)

    print("Latency (node 3 on 20x slower hardware) ...")
    slow = {3: 20.0}
    run_federated(server, noniid, run_id="straggler_sync",
                  description="FedAvg, straggler, wait for all nodes",
                  slowdowns=slow, **common)
    run_federated(server, noniid, run_id="straggler_deadline",
                  description="FedAvg, straggler, deadline = 3x median",
                  slowdowns=slow, deadline_factor=3, **common)

    summary = server.con.execute("""
        SELECT run_id, description,
               ROUND(test_acc, 3) AS acc, ROUND(test_f1, 3) AS f1,
               ROUND(node0_f1, 3) AS node0_f1,
               total_bytes, ROUND(sim_time_ms) AS sim_time_ms,
               ROUND(node_compute_ms) AS node_compute_ms
        FROM run_summary ORDER BY rowid""").df()
    summary.to_csv(os.path.join(OUT, "summary.csv"), index=False)
    server.con.execute("SELECT * FROM round_log ORDER BY run_id, round").df().to_csv(
        os.path.join(OUT, "rounds.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        print(summary.drop(columns="description").to_string(index=False))

    plot_convergence(server, os.path.join(OUT, "f1_vs_round.png"))
    print(f"\nResults written to ./{OUT}")


def plot_convergence(server, path):
    rounds = server.con.execute(
        "SELECT run_id, round, test_f1 FROM round_log").df()
    node0 = server.con.execute(
        "SELECT node0_f1 FROM run_summary WHERE run_id = 'local_only'").fetchall()[0][0]
    series = [("centralized", "Centralized", "#00b894"),
              ("fedavg_iid", "FedAvg, IID", "#f47230"),
              ("fedavg_noniid", "FedAvg, non-IID", "#257de0")]
    fig, ax = plt.subplots(figsize=(7.5, 4.2), dpi=150)
    for run_id, name, color in series:
        d = rounds[rounds.run_id == run_id].sort_values("round")
        ax.plot(d["round"], d["test_f1"], color=color, lw=2, label=name)
    # The three curves converge on top of each other, so they share the legend
    # instead of direct labels (which would collide).
    ax.axhline(node0, color="#9c9c9c", lw=1.5, ls="--",
               label="Node 0 trained alone")
    ax.annotate(f"Node 0 alone: F1 {node0:.2f}", (ROUNDS, node0), xytext=(-4, 8),
                textcoords="offset points", ha="right", fontsize=8, color="#333333")
    ax.set_xlabel("Round", fontsize=9)
    ax.set_ylabel("Test F1 (fault class)", fontsize=9)
    ax.set_title("FedAvg matches centralized F1; node 0 alone never learns faults",
                 fontsize=10, loc="left")
    ax.set_ylim(-0.02, 1)
    ax.set_xlim(0, ROUNDS)
    ax.grid(axis="y", color="#e6e6e6", lw=0.8)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors="#555555")
    ax.legend(fontsize=8, frameon=False, loc="center right")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()