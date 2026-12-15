import numpy as np
import pandas as pd

FEATURES = ["temperature", "vibration", "humidity", "pressure"]
LABEL = "fault"

def _readings(rng, n, temp_mean, vib_mean):
    temp = rng.normal(temp_mean, 10, n)
    vib = np.clip(rng.normal(vib_mean, 0.8, n), 0, None)
    hum = rng.normal(50, 15, n)
    press = rng.normal(100, 5, n)
    # Ground-truth fault mechanism (unknown to the model)
    z = -3 + 0.12 * (temp - 70) + 1.5 * (vib - 2.5) + 0.01 * (hum - 50)
    fault = (rng.random(n) < 1 / (1 + np.exp(-z))).astype(int)
    return pd.DataFrame({"temperature": temp, "vibration": vib,
                         "humidity": hum, "pressure": press, "fault": fault})
# ----------------------------------------------------------------------------------
"""
Non-IID split: each node runs in its own operating regime.
Node 0 is deliberately data poor & runs cold & calm, so it sees almost no faults locally. It is KT test case
"""
def make_nodes(k=8, rows_per_node=5000, poor_rows=300, seed=0):
    rng = np.random.default_rng(seed)
    temps = np.linspace(55, 85, k)
    vibs = np.linspace(1.5, 3.5, k)
    nodes = [_readings(rng, poor_rows, 50, 1.2)]
    for i in range(1, k):
        nodes.append(_readings(rng, rows_per_node, temps[i], vibs[i]))
    return nodes
# ----------------------------------------------------------------------------------

def make_iid(nodes, seed=0):
    """Same rows, reshuffled so every node looks statistically alike."""
    pooled = pd.concat(nodes, ignore_index=True).sample(frac=1, random_state=seed)
    out, start = [], 0
    for df in nodes:
        out.append(pooled.iloc[start:start + len(df)].reset_index(drop=True))
        start += len(df)
    return out

# ----------------------------------------------------------------------------------

def make_test(n=20000, seed=99):
    """Held-out test set covering every operating regime."""
    rng = np.random.default_rng(seed)
    parts = [_readings(rng, n // 4, t, v)
             for t, v in [(50, 1.2), (60, 2.0), (72, 2.6), (85, 3.5)]]
    return pd.concat(parts, ignore_index=True)
# ----------------------------------------------------------------------------------

