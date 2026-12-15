"""Step 5 check: see each constraint mitigation on small, readable numbers."""
import numpy as np

from privacy import dp_noise, pairwise_masks, quantize

np.set_printoptions(suppress=True)

# ---- 1. Differential privacy: clip the update, then add noise --------------
print("1. DIFFERENTIAL PRIVACY (clip 1.0)")
w_global = np.array([-0.5, 0.3, 0.3, 0.03, 0.0])
w_local = np.array([-0.8, 1.5, 1.2, 0.05, 0.01])   # a node's trained weights
print("   global          ", w_global)
print("   local (honest)  ", w_local)
print("   update size     ", round(float(np.linalg.norm(w_local - w_global)), 3), "-> clipped to 1.0")
for sigma in (0.0, 0.05, 0.2):
    rng = np.random.default_rng(0)
    print(f"   sent, sigma={sigma:<4}", np.round(dp_noise(w_local, w_global, 1.0, sigma, rng), 3))

# ---- 2. Secure aggregation: masks hide each node, cancel in the sum --------
print("\n2. SECURE AGGREGATION (3 nodes, one weight each, payload = n * w)")
payloads = {0: np.array([150.0]), 1: np.array([3150.0]), 2: np.array([1325.0])}
masks = pairwise_masks([0, 1, 2], dim=1, rnd=1)
for i in payloads:
    print(f"   node {i}: real {payloads[i][0]:>8.1f}   sent {payloads[i][0] + masks[i][0]:>16,.1f}")
real_sum = sum(p[0] for p in payloads.values())
masked_sum = sum(payloads[i][0] + masks[i][0] for i in payloads)
print(f"   sum of real payloads             {real_sum:,.4f}")
print(f"   server adds the masked payloads: {masked_sum:,.4f}   <- same total")

# ---- 3. Quantization: 8-bit uploads ----------------------------------------
print("\n3. QUANTIZATION (8 bits per weight instead of 64)")
w = np.array([-3.276, 1.12, 1.076, 0.14, -0.014])
wq, nbytes = quantize(w, bits=8)
print("   original   ", w, f"  {len(w) * 8} bytes")
print("   quantized  ", np.round(wq, 4), f"  {nbytes} bytes")
print("   max error  ", round(float(np.max(np.abs(w - wq))), 4))