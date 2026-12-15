"""Step 4 check: one server, 8 nodes, and one federated round done by hand."""
import os

import numpy as np
import pandas as pd

from data import FEATURES, LABEL, make_nodes, make_test
from node import EdgeNode
from server import Server

DB = "server_demo.duckdb"
if os.path.exists(DB):
    os.remove(DB)

RUN = "demo"
dfs = make_nodes()
server = Server(make_test(), FEATURES, LABEL, db_path=DB)
nodes = [EdgeNode(i, df, FEATURES, LABEL) for i, df in enumerate(dfs)]
print(f"Server database: {DB}   Nodes: {len(nodes)}")

# 1. Federated normalization: nodes send (n, s, ss), server merges with SQL
norm = server.merge_stats(RUN, {n.id: n.local_stats() for n in nodes})
pooled = pd.concat(dfs)
print("\n1. GLOBAL MEAN / STD (server SQL)  vs  pandas on pooled raw data")
for f in FEATURES:
    print(f"  {f:<12} SQL {norm[f][0]:8.3f} / {norm[f][1]:7.3f}"
          f"    pandas {pooled[f].mean():8.3f} / {pooled[f].std(ddof=0):7.3f}")
for n in nodes:
    n.apply_normalization(norm)

# 2. One federated round, by hand
w_global = np.zeros(len(FEATURES) + 1)
server.save_model(RUN, 0, w_global)
acc, f1 = server.evaluate(w_global, norm)
print(f"\n2. ROUND 0 (all-zero model): test accuracy {acc:.3f}, F1 {f1:.3f}")

print("\n   Each node trains 5 SQL steps from the global model, then sends n*w:")
for n in nodes:
    w_k, loss, _ = n.local_train(w_global, steps=5, lr=0.5)
    server.receive_update(RUN, 1, n.id, n.n_rows * w_k, n.n_rows)
    print(f"   node {n.id}: rows {n.n_rows:>5}  local weights {np.round(w_k, 3)}")

w_global = np.array(server.fedavg(RUN, 1, [n.id for n in nodes]))
print(f"\n   FedAvg (SQL GROUP BY) -> global weights {np.round(w_global, 3)}")
acc, f1 = server.evaluate(w_global, norm)
print(f"   ROUND 1: test accuracy {acc:.3f}, F1 {f1:.3f}")

# 3. What the server's database now holds
print("\n3. SERVER TABLES (rows)")
for t in ["test_set", "node_stats", "global_norm", "node_updates", "global_model"]:
    print(f"  {t:<14} {server.con.execute(f'SELECT COUNT(*) FROM {t}').fetchall()[0][0]}")

print("\n   Model version history (global_model):")
print(server.con.execute("""
    SELECT round, LIST(ROUND(value, 3) ORDER BY param_idx) AS weights
    FROM global_model GROUP BY round ORDER BY round""").df().to_string(index=False))

server.con.close()