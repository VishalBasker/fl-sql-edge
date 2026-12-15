"""Step 3 check: build one edge node with its own database file and train it."""
import os

import numpy as np

from data import FEATURES, LABEL, make_nodes
from node import EdgeNode

DB = "node_demo.duckdb"
if os.path.exists(DB):
    os.remove(DB)

# 1. Create the node: its data goes into its own DuckDB file
node = EdgeNode(3, make_nodes()[3], FEATURES, LABEL, db_path=DB)
print(f"Node {node.id} created with {node.n_rows} rows in {DB}")

# 2. What the node would send to the server for normalization
stats = node.local_stats()
print("\nlocal_stats() -> (n, sum, sum of squares) per feature:")
for f, (n, s, ss) in stats.items():
    print(f"  {f:<12} n={n}  s={s:,.1f}  ss={ss:,.1f}")

# 3. Normalize. (Here we use the node's own stats; in federated runs the
#    server sends back the GLOBAL mean/std from all nodes.)
norm = {f: (s / n, np.sqrt(ss / n - (s / n) ** 2)) for f, (n, s, ss) in stats.items()}
node.apply_normalization(norm)

# 4. Train: 10 calls of local_train, 5 SQL gradient steps each
w = np.zeros(len(FEATURES) + 1)
print("\nTraining (each call = 5 SQL queries):")
for call in range(1, 11):
    w, loss, ms = node.local_train(w, steps=5, lr=0.5)
    print(f"  call {call:>2}: loss {loss:.4f}")
print("Weights:", dict(zip(["bias"] + FEATURES, np.round(w, 3).tolist())))

# 5. What is inside the node's database?
print("\nObjects in the node's database:")
for name, kind in node.con.execute(
        "SELECT table_name, table_type FROM information_schema.tables").fetchall():
    print(f"  {name:<12} {kind}")

# 6. Simulated network cost: sending weights vs sending raw data
weights_bytes = (len(FEATURES) + 2) * 8          # 5 weights + row count, 8 bytes each
raw_bytes = node.n_rows * (len(FEATURES) + 1) * 8
print(f"\nSend weights : {weights_bytes:>7} bytes -> {node.transfer_ms(weights_bytes):7.2f} ms")
print(f"Send raw data: {raw_bytes:>7} bytes -> {node.transfer_ms(raw_bytes):7.2f} ms")

node.con.close()   # release the file so other tools can open it