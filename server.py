"""The central server: aggregation and bookkeeping, both done in its own DuckDB.

Database role on the server:
  * merges node statistics into global mean/std     (SQL GROUP BY)
  * aggregates node updates with FedAvg             (SQL GROUP BY)
  * versions every global model                     (table global_model)
  * logs every node's contribution per round        (table node_round_log)
  * evaluates models on the held-out test set       (SQL aggregate)
The server never receives a raw reading.
"""
import duckdb
import pandas as pd

import sqlgen

SCHEMA = """
CREATE TABLE IF NOT EXISTS node_stats (
    run_id VARCHAR, node_id INT, feature VARCHAR, n BIGINT, s DOUBLE, ss DOUBLE);
CREATE TABLE IF NOT EXISTS global_norm (
    run_id VARCHAR, feature VARCHAR, mean DOUBLE, std DOUBLE);
CREATE TABLE IF NOT EXISTS node_updates (          -- what each node sent
    run_id VARCHAR, round INT, node_id INT, param_idx INT,
    payload DOUBLE,                                -- n_k * w_k (masked if secure agg)
    n_rows BIGINT);
CREATE TABLE IF NOT EXISTS global_model (          -- model version history
    run_id VARCHAR, round INT, param_idx INT, value DOUBLE);
CREATE TABLE IF NOT EXISTS node_round_log (
    run_id VARCHAR, round INT, node_id INT, n_rows BIGINT, local_loss DOUBLE,
    compute_ms DOUBLE, bytes_up BIGINT, bytes_down BIGINT, round_trip_ms DOUBLE,
    included BOOLEAN);
CREATE TABLE IF NOT EXISTS round_log (
    run_id VARCHAR, round INT, sim_round_ms DOUBLE, nodes_included INT,
    test_acc DOUBLE, test_f1 DOUBLE);
CREATE TABLE IF NOT EXISTS run_summary (
    run_id VARCHAR, description VARCHAR, test_acc DOUBLE, test_f1 DOUBLE,
    node0_f1 DOUBLE, total_bytes BIGINT, sim_time_ms DOUBLE, node_compute_ms DOUBLE);
"""


class Server:
    def __init__(self, test_df, features, label, db_path="server.duckdb"):
        self.features, self.label = features, label
        self.con = duckdb.connect(db_path)
        self.con.execute(SCHEMA)
        self.con.register("incoming", test_df)
        self.con.execute("CREATE OR REPLACE TABLE test_set AS SELECT * FROM incoming")
        self.con.unregister("incoming")

    def _insert(self, table, df):
        self.con.register("incoming", df)
        self.con.execute(f"INSERT INTO {table} SELECT * FROM incoming")
        self.con.unregister("incoming")

    def clear_run(self, run_id):
        for t in ["node_stats", "global_norm", "node_updates", "global_model",
                  "node_round_log", "round_log", "run_summary"]:
            self.con.execute(f"DELETE FROM {t} WHERE run_id = ?", [run_id])

    # ---- Phase 1: merge statistics -----------------------------------------
    def merge_stats(self, run_id, stats_by_node):
        rows = [(run_id, nid, f, n, s, ss)
                for nid, st in stats_by_node.items() for f, (n, s, ss) in st.items()]
        self._insert("node_stats", pd.DataFrame(
            rows, columns=["run_id", "node_id", "feature", "n", "s", "ss"]))
        self.con.execute("""
            INSERT INTO global_norm
            SELECT run_id, feature,
                   SUM(s) / SUM(n)                                   AS mean,
                   SQRT(SUM(ss) / SUM(n) - POWER(SUM(s) / SUM(n), 2)) AS std
            FROM node_stats WHERE run_id = ?
            GROUP BY run_id, feature""", [run_id])
        out = self.con.execute(
            "SELECT feature, mean, std FROM global_norm WHERE run_id = ?", [run_id]).fetchall()
        return {f: (m, s) for f, m, s in out}

    # ---- Phase 3: FedAvg ---------------------------------------------------
    def receive_update(self, run_id, rnd, node_id, payload, n_rows):
        self._insert("node_updates", pd.DataFrame({
            "run_id": run_id, "round": rnd, "node_id": node_id,
            "param_idx": range(len(payload)), "payload": payload, "n_rows": n_rows}))

    def fedavg(self, run_id, rnd, node_ids):
        """w_new = SUM(n_k * w_k) / SUM(n_k), one GROUP BY over the updates."""
        ids = ",".join(str(int(i)) for i in node_ids)
        self.con.execute(f"""
            INSERT INTO global_model
            SELECT run_id, round, param_idx, SUM(payload) / SUM(n_rows)
            FROM node_updates
            WHERE run_id = ? AND round = ? AND node_id IN ({ids})
            GROUP BY run_id, round, param_idx""", [run_id, rnd])
        return self.model(run_id, rnd)

    def save_model(self, run_id, rnd, weights):
        self._insert("global_model", pd.DataFrame({
            "run_id": run_id, "round": rnd, "param_idx": range(len(weights)),
            "value": weights}))

    def model(self, run_id, rnd):
        rows = self.con.execute("""SELECT value FROM global_model
            WHERE run_id = ? AND round = ? ORDER BY param_idx""", [run_id, rnd]).fetchall()
        return [r[0] for r in rows]

    # ---- Phase 4: evaluation -----------------------------------------------
    def evaluate(self, weights, norm):
        q = sqlgen.eval_query(self.features, self.label, norm, "test_set")
        n, tp, fp, fn, correct = self.con.execute(
            q, {f"w{i}": float(v) for i, v in enumerate(weights)}).fetchall()[0]
        f1 = 2 * tp / (2 * tp + fp + fn) if tp else 0.0
        return correct / n, f1