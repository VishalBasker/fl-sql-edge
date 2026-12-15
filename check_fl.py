"""Step 6 check: short federated run plus both baselines."""
import os

import numpy as np

from data import FEATURES, LABEL, make_nodes, make_test
from fl import run_centralized, run_federated, run_local_only
from server import Server

DB = "fl_demo.duckdb"
if os.path.exists(DB):
    os.remove(DB)

dfs = make_nodes()
server = Server(make_test(), FEATURES, LABEL, db_path=DB)
common = dict(features=FEATURES, label=LABEL, rounds=10, steps=5, lr=0.5)

w_fl = run_federated(server, dfs, run_id="fedavg", description="FedAvg", **common)
print("1. FEDERATED LEARNING, 10 rounds (round_log table)")
print(server.con.execute("""
    SELECT round, nodes_included, ROUND(test_acc, 3) AS acc, ROUND(test_f1, 3) AS f1
    FROM round_log WHERE run_id = 'fedavg' ORDER BY round""").df().to_string(index=False))
print("   Final weights:", dict(zip(["bias"] + FEATURES, np.round(w_fl, 3).tolist())))

run_centralized(server, dfs, **common)
run_local_only(server, dfs, **common)

w_sec = run_federated(server, dfs, run_id="secure", description="FedAvg + secure aggregation",
                      secure_agg=True, **common)
print(f"\n2. SECURE AGGREGATION vs plain FedAvg: max weight difference {np.max(np.abs(w_fl - w_sec)):.1e}")

print("\n3. COMPARISON (run_summary table)")
print(server.con.execute("""
    SELECT run_id, ROUND(test_f1, 3) AS f1, ROUND(node0_f1, 3) AS node0_f1,
           total_bytes
    FROM run_summary ORDER BY rowid""").df().to_string(index=False))

server.con.close()
