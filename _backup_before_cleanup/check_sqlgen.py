"""Step 2 check: print each generated SQL query and run it on real node data."""
import duckdb
import numpy as np

import sqlgen
from data import FEATURES, LABEL, make_nodes

# One node's data, loaded into an in-memory DuckDB table called `readings`
con = duckdb.connect()
con.register("incoming", make_nodes()[3])
con.execute("CREATE TABLE readings AS SELECT * FROM incoming")

# ---- 1. Statistics query ---------------------------------------------------
q = sqlgen.stats_query(FEATURES, "readings")
print("=" * 70, "\n1. STATS QUERY\n", q)
row = con.execute(q).fetchall()[0]
print("\nResult:", [round(v, 1) for v in row])
n = row[0]
norm = {}
for i, f in enumerate(FEATURES):
    s, ss = row[1 + 2 * i], row[2 + 2 * i]
    mean = s / n
    norm[f] = (mean, (ss / n - mean ** 2) ** 0.5)
print("Mean / std per feature:",
      {f: (round(m, 2), round(sd, 2)) for f, (m, sd) in norm.items()})

# ---- 2. Normalized view ----------------------------------------------------
q = sqlgen.normalized_view(FEATURES, LABEL, norm)
print("=" * 70, "\n2. NORMALIZED VIEW\n", q)
con.execute(q)
print("\nFirst 3 rows of train_view:")
print(con.execute("SELECT * FROM train_view LIMIT 3").df().round(3).to_string())

# ---- 3. Gradient query -----------------------------------------------------
q = sqlgen.gradient_query(FEATURES, LABEL, "train_view")
print("=" * 70, "\n3. GRADIENT QUERY\n", q)
w = np.zeros(len(FEATURES) + 1)
print("\nThree training steps, each one a single SQL query:")
for step in range(1, 4):
    row = con.execute(q, {f"w{i}": float(v) for i, v in enumerate(w)}).fetchall()[0]
    grad, loss = np.array(row[1:-1]), row[-1]
    print(f"  step {step}: loss {loss:.4f}   gradient {np.round(grad, 3)}")
    w -= 0.5 * grad
for step in range(4, 201):          # 197 more steps, same query, no printing
    row = con.execute(q, {f"w{i}": float(v) for i, v in enumerate(w)}).fetchall()[0]
    w -= 0.5 * np.array(row[1:-1])
print(f"  ... step 200: loss {row[-1]:.4f}")
print("Weights after 200 steps [bias, temp, vib, hum, press]:", np.round(w, 3))

# ---- 4. Evaluation query ---------------------------------------------------
q = sqlgen.eval_query(FEATURES, LABEL, norm, "readings")
print("=" * 70, "\n4. EVALUATION QUERY\n", q)
n, tp, fp, fn, correct = con.execute(
    q, {f"w{i}": float(v) for i, v in enumerate(w)}).fetchall()[0]
print(f"\nRows {n}, true positives {tp}, false positives {fp}, "
      f"false negatives {fn}, accuracy {correct / n:.3f}, F1 {2 * tp / (2 * tp + fp + fn):.3f}")
