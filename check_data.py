"""Step 1 check: inspect the generated node data."""
from data import FEATURES, LABEL, make_iid, make_nodes, make_test

nodes = make_nodes()
print("NON-IID NODES")
print(f"{'node':>4} {'rows':>6} {'avg temp':>9} {'avg vib':>8} {'fault rate':>11}")
for i, d in enumerate(nodes):
    print(f"{i:>4} {len(d):>6} {d.temperature.mean():>9.1f} "
          f"{d.vibration.mean():>8.2f} {d.fault.mean():>11.3f}")

print("\nIID NODES (same rows, shuffled) - fault rates should all be similar")
print([round(float(d.fault.mean()), 3) for d in make_iid(nodes)])

test = make_test()
print(f"\nTEST SET: {len(test)} rows, fault rate {test.fault.mean():.3f}")

print("\nFIRST 3 ROWS OF NODE 1")
print(nodes[1].head(3).round(2).to_string())
print("\nColumns:", FEATURES + [LABEL])
