import matplotlib.pyplot as plt

INK, MUTED, GRID = "#333333", "#555555", "#e6e6e6"
BLUE, GRAY = "#257de0", "#9c9c9c"


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(labelsize=8, colors=MUTED)


# Figure: bytes shipped (log scale)
fig, ax = plt.subplots(figsize=(6.5, 2.2), dpi=200)
labels = ["Centralized (raw data)", "FedAvg", "FedAvg + 8-bit uploads"]
vals = [56_012_000, 22_208, 14_768]
ax.barh(labels, vals, color=[GRAY, BLUE, BLUE], height=0.55)
ax.set_xscale("log")
ax.invert_yaxis()
for y, v in enumerate(vals):
    ax.text(v * 1.25, y, f"{v:,} B", va="center", fontsize=8, color=INK)
ax.set_xlim(5e3, 5e8)
ax.set_xlabel("Total bytes shipped over 30 rounds (log scale)", fontsize=8, color=INK)
ax.grid(axis="x", color=GRID, lw=0.6)
ax.set_axisbelow(True)
style(ax)
fig.tight_layout()
fig.savefig("figures/fig_bytes.png")
plt.close(fig)

# Figure: latency and compute (two separate panels, one axis each)
fig, axes = plt.subplots(1, 2, figsize=(6.5, 2.4), dpi=200)
panels = [
    (axes[0], ["Wait for all", "3x-median deadline"], [765, 227],
     "Mean round time (ms)", "(a) Latency with one 20x-slower node"),
    (axes[1], ["Full scan", "20% block sample"], [36, 24],
     "Mean node compute per round (ms)", "(b) Compute cost of local training"),
]
for ax, lab, val, xl, title in panels:
    ax.bar(lab, val, color=[GRAY, BLUE], width=0.5)
    for x, v in enumerate(val):
        ax.text(x, v, f"{v}", ha="center", va="bottom", fontsize=8, color=INK)
    ax.set_ylabel(xl, fontsize=8, color=INK)
    ax.set_title(title, fontsize=9, loc="left", color=INK)
    ax.set_ylim(0, max(val) * 1.18)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    style(ax)
fig.tight_layout()
fig.savefig("figures/fig_constraints.png")
plt.close(fig)
print("ok")
