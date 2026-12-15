"tool checking for all duckdb features, that are needed for the project to work"
import sys
import duckdb
import matplotlib
import numpy as np
import pandas as pd

print(f"Python {sys.version.split()[0]}")
print(f"DuckDB {duckdb.__version__}")
print(f"DuckDB {matplotlib.__version__}")
print(f"DuckDB {np.__version__}")
print(f"DuckDB {pd.__version__}")
print()

con = duckdb.connect()

# load pandas db into duckdb
df=pd.DataFrame({"x":np.arange(10_000,dtype=float),"y":np.ones(10_000)})
con.register("incoming", df)
con.execute("CREATE TABLE readings AS SELECT * FROM incoming")
n = con.execute("SELECT COUNT(*) FROM readings").fetchall()[0][0]
print(f"[1] table load            OK  ({n} rows)")

# Named parameters (how weights are passed into the gradient query)
r = con.execute("SELECT $w0 + $w1 * 2", {"w0": 1.0, "w1": 3.0}).fetchall()[0][0]
assert r == 7.0
print(f"[2] named parameters      OK  (1 + 3*2 = {r})")

# Views (how normalization works without copying data)
con.execute("CREATE VIEW scaled AS SELECT x / 100 AS x, y FROM readings")
m = con.execute("SELECT MAX(x) FROM scaled").fetchall()[0][0]
print(f"[3] views                 OK  (max scaled x = {m})")

# Aggregates with EXP / LN (what the gradient query uses)
g = con.execute("SELECT AVG(1 / (1 + EXP(-x / 1000))), AVG(LN(x + 1)) FROM readings").fetchall()[0]
print(f"[4] aggregate math        OK  ({g[0]:.4f}, {g[1]:.4f})")

# Seeded block sampling (the compute-saving option)
s = con.execute("SELECT COUNT(*) FROM readings USING SAMPLE 20% (system, 42)").fetchall()[0][0]
print(f"[5] SQL sampling          OK  ({s} of {n} rows sampled)")

# A database file on disk (each node gets its own file)
fcon = duckdb.connect("verify_test.duckdb")
fcon.execute("CREATE OR REPLACE TABLE t AS SELECT 42 AS answer")
fcon.close()
print("[6] on-disk database      OK  (verify_test.duckdb)")
print("\nAll checks passed. Setup is ready.")