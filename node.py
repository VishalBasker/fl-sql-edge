"""An edge node: one local DuckDB database plus a thin Python driver.

Database role on the node:
  * stores the sensor readings          (table `readings`)
  * computes mergeable statistics       (SQL aggregate)
  * presents normalized data            (SQL view `train_view`)
  * computes every training gradient    (SQL aggregate)
Python only holds the current weights and applies w <- w - lr * gradient.
"""
import time

import duckdb
import numpy as np

import sqlgen


class EdgeNode:
    def __init__(self, node_id, df, features, label, db_path=":memory:",
                 bandwidth_mbps=10.0, link_delay_ms=20.0):
        self.id = node_id
        self.features, self.label = features, label
        self.bandwidth_mbps, self.link_delay_ms = bandwidth_mbps, link_delay_ms
        self.con = duckdb.connect(db_path)
        self.con.register("incoming", df)
        self.con.execute("CREATE OR REPLACE TABLE readings AS SELECT * FROM incoming")
        self.con.unregister("incoming")
        self.n_rows = self.con.execute("SELECT COUNT(*) FROM readings").fetchall()[0][0]

    # ---- Phase 1: federated preprocessing ---------------------------------
    def local_stats(self):
        """(n, s, ss) per feature. Only these numbers leave the node."""
        row = self.con.execute(sqlgen.stats_query(self.features, "readings")).fetchall()[0]
        n, rest = row[0], row[1:]
        return {f: (n, rest[2 * i], rest[2 * i + 1]) for i, f in enumerate(self.features)}

    def apply_normalization(self, norm):
        self.norm = norm
        self.con.execute(sqlgen.normalized_view(self.features, self.label, norm))

    # ---- Phase 3: local training ------------------------------------------
    def local_train(self, weights, steps, lr, sample_pct=None, seed=0):
        """Run `steps` gradient-descent steps; every gradient comes from SQL."""
        w = np.array(weights, dtype=float)
        t0 = time.perf_counter()
        loss = None
        # Block sampling needs enough blocks (DuckDB vectors of 2048 rows) to be
        # representative; tiny tables fall back to row-level sampling.
        method = "system" if self.n_rows >= 10 * 2048 else "bernoulli"
        for s in range(steps):
            q = sqlgen.gradient_query(self.features, self.label, "train_view",
                                      sample_pct, seed=seed * 1000 + s,
                                      sample_method=method)
            row = self.con.execute(q, {f"w{i}": float(v) for i, v in enumerate(w)}).fetchall()[0]
            n, grad, loss = row[0], np.array(row[1:-1], dtype=float), row[-1]
            if n == 0:
                continue
            w -= lr * grad
        compute_ms = (time.perf_counter() - t0) * 1000
        return w, loss, compute_ms

    def transfer_ms(self, n_bytes):
        return transfer_ms(n_bytes, self.bandwidth_mbps, self.link_delay_ms)


def transfer_ms(n_bytes, bandwidth_mbps=10.0, link_delay_ms=20.0):
    """Simulated network time: fixed link delay + size / bandwidth."""
    return link_delay_ms + n_bytes * 8 / (bandwidth_mbps * 1e6) * 1000