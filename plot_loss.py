import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

run = sys.argv[1] if len(sys.argv) > 1 else "runs/ddpm64"
d = np.loadtxt(f"{run}/loss.csv", delimiter=",")
step, loss = d[:, 0], d[:, 1]
# centered rolling mean over 21 logged points (2.1k steps); window shrinks at the edges
k = 10
ema = np.convolve(loss, np.ones(2 * k + 1) / (2 * k + 1), mode="same")
full = (np.arange(len(loss)) >= k) & (np.arange(len(loss)) < len(loss) - k)

fig, ax = plt.subplots(1, 2, figsize=(7, 1.95))
ax[0].plot(step, loss, color="#14508c", lw=0.8, label="avg. per 100 steps")
ax[0].set_yscale("log"); ax[0].set_title("full run (log scale)", fontsize=9)
ax[0].set_ylabel("loss  (MSE on $\\epsilon$)")
m = (step >= 2000) & full
ax[1].plot(step[step >= 2000], loss[step >= 2000], color="#9ab", lw=0.6, label="avg. per 100 steps")
ax[1].plot(step[m], ema[m], color="#14508c", lw=1.4, label="centered rolling mean (2.1k steps)")
ax[1].legend(fontsize=7, frameon=False, loc="upper right")
ax[1].set_title("after warm-up (linear scale)", fontsize=9)
for a in ax:
    a.set_xlabel("training step"); a.grid(alpha=0.3)
fig.tight_layout()
fig.savefig(f"{run}/loss.pdf"); fig.savefig(f"{run}/loss.png", dpi=150)
for s in [1000, 2000, 5000, 10000, 20000, 30000, 40000]:
    i = np.searchsorted(step, s)
    i = min(max(i, k), len(ema) - k - 1); print(f"step {s}: smoothed loss {ema[i]:.4f}")
print("final avg loss (last 2k steps): %.4f" % loss[-20:].mean())
