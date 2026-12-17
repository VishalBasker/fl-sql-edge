# In-Database Federated Learning at the Edge

Federated learning where the **database does the computation**. Each edge node trains a shared fault-prediction model inside its own DuckDB database, with **one SQL aggregate query per gradient step**. The central server merges statistics and runs **FedAvg as a SQL `GROUP BY`**, and keeps every model version in relational tables. Raw sensor data never leaves a node.

The system addresses three constraints:

- **Privacy:** differential-privacy noise and secure aggregation
- **Latency:** deadline-based rounds that drop slow nodes
- **Computational cost:** SQL block sampling and 8-bit quantization

The full write-up is in [`report/report.pdf`](report/report.pdf).

## Results

8 non-IID nodes, 1.4M training rows, 30 rounds:

| Finding | Result |
|---|---|
| Accuracy vs centralized training | F1 **0.707** vs 0.708 |
| Data shipped | **22 KB** vs 56 MB (about 2,500× less) |
| Knowledge transfer (data-poor node 0) | F1 **0.001** alone → **0.707** with FL |
| Secure aggregation | Same model (weight difference ~2e-12) |
| Differential privacy (σ = 0.05 / 0.2) | F1 0.705 / 0.704 |
| 20% SQL block sampling | Node compute −34%, same F1 |
| 8-bit quantization | Bytes −33%, same F1 |
| Deadline with a 20× slower node | Rounds 3.4× faster, same F1 |

![F1 per round](report/figures/f1_vs_round.png)

## How it works

```
Each node (own DuckDB)                       Server (own DuckDB)
──────────────────────                       ───────────────────
readings table
SQL: COUNT / SUM / SUM(x²)  ──(n, s, ss)──►  GROUP BY → global mean / std
SQL view: normalized data   ◄──(mean, std)──
repeat each round:
  SQL aggregate → gradient
  w ← w − lr · gradient
                            ──(n·w, n)────►  GROUP BY → FedAvg, new model version
                            ◄──(new w)─────  logs: updates, rounds, run summary
```

| Where | SQL used for |
|---|---|
| Node | Storing readings, mergeable stats, normalization view, gradient query, `USING SAMPLE` |
| Server | Global normalization, FedAvg, model version history, per-round logs, evaluation |

## Project structure

| File | Role |
|---|---|
| `data.py` | Synthetic sensor data: non-IID nodes, an IID reshuffle, a test set |
| `sqlgen.py` | Builds the SQL for stats, normalization, gradients and evaluation |
| `node.py` | Edge node with its own DuckDB database |
| `server.py` | Central server: stats merge, FedAvg, model history |
| `privacy.py` | DP noise, secure-aggregation masks, quantization |
| `fl.py` | Federated loop plus centralized and local-only baselines |
| `run.py` | Runs all 11 experiments, writes results and chart |
| `check_*.py` | One verification script per step |
| `verify_setup.py` | Checks the environment and DuckDB features |
| `report/` | LaTeX report, figures and PDF |

## Setup (Windows)

```powershell
git clone <this-repo-url>
cd <repo-folder>
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python verify_setup.py
```

If activation fails with "running scripts is disabled", run this once, then activate again:

```powershell
Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned
```

On macOS/Linux, activate with `source .venv/bin/activate` instead.

## Run

Step-by-step checks (each runs in seconds):

```powershell
python check_data.py
python check_sqlgen.py
python check_node.py
python check_server.py
python check_privacy.py
python check_fl.py
```

Full experiment suite (2–4 minutes):

```powershell
python -u run.py
```

This writes to `results/`:

- `server.duckdb`: every experiment, model version and node update
- `summary.csv`: the final comparison table
- `rounds.csv`: accuracy and F1 per round
- `f1_vs_round.png`: the convergence chart
- `node_dbs/`: the 8 node databases from the main run

All randomness is seeded, so accuracy, F1 and byte counts are reproducible. Timings vary by machine.

## Query the results with SQL

```powershell
duckdb results\server.duckdb
```

```sql
-- all experiments
SELECT run_id, ROUND(test_f1, 3) AS f1, total_bytes FROM run_summary;

-- model version history
SELECT round, LIST(ROUND(value, 3) ORDER BY param_idx) AS weights
FROM global_model WHERE run_id = 'fedavg_noniid' GROUP BY round ORDER BY round;

-- which node the deadline dropped
SELECT node_id, COUNT(*) FILTER (WHERE NOT included) AS rounds_dropped
FROM node_round_log WHERE run_id = 'straggler_deadline' GROUP BY node_id ORDER BY node_id;
```

## Limitations

- Synthetic data (a known fault rule, so correctness can be checked). A real dataset such as AI4I 2020 only requires replacing `data.py`.
- Mild heterogeneity: every node shares the same fault rule.
- The model is logistic regression, chosen because its gradient is a plain SQL aggregate.
- The network is simulated and all nodes run on one machine.
- DP is reported as (clip, σ) without a formal ε, and secure aggregation is a simulation, not cryptographic.

## Tech stack

Python, DuckDB, NumPy, pandas, Matplotlib
