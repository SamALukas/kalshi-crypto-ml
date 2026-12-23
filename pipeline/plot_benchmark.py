"""Draw the per-coin model-vs-market chart from segments_vs_market.csv."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="model_results/market_benchmark")
ap.add_argument("--out", default="../results/market_benchmark/model_vs_market.png")
a = ap.parse_args()

src = Path(a.results)
s = pd.read_csv(src / "segments_vs_market.csv")
m = pd.read_csv(src / "models_vs_market.csv")
s = s[s.kind == "coin"].sort_values("improvement")
al = m[(m.split == "test") & m.chosen_on_validation].assign(segment="All coins")
d = pd.concat([al, s], ignore_index=True)
INK, MUTED, BLUE = "#1f1f1e", "#6b6a66", "#2a78d6"

fig, ax = plt.subplots(figsize=(9, 5.4), facecolor="white")
for i, r in d.iterrows():
    ax.plot([r.ci_low * 1e3, r.ci_high * 1e3], [i, i], color=BLUE, lw=2, alpha=.55, solid_capstyle="round")
    ax.plot(r.improvement * 1e3, i, "o", ms=9 if i else 11, color=BLUE, mec="white", mew=2)
ax.axvline(0, color=INK, lw=1)
ax.axhline(.5, color="#e4e3df", lw=1)
ax.set_yticks(range(len(d)), d.segment, color=INK, fontsize=11)
lim = max(abs(d.ci_low.min()), d.ci_high.max()) * 1e3 * 1.12
ax.set_xlim(-lim, lim)
ax.set_ylim(-.7, len(d) - .1)
ax.text(-.04 * lim, len(d) - .45, "market better", ha="right", color=MUTED, fontsize=10)
ax.text(.04 * lim, len(d) - .45, "model better", ha="left", color=MUTED, fontsize=10)
ax.set_xlabel("Improvement in log loss over the market price, × 1,000 (bars: 95% interval)", color=MUTED)
ax.grid(axis="x", color="#eeede9", lw=.8)
ax.set_axisbelow(True)
ax.tick_params(length=0, colors=MUTED)
ax.tick_params(axis="y", colors=INK)
for x in ax.spines.values():
    x.set_visible(False)
fig.suptitle("On unseen contracts, the best model ties the market on every coin", x=.02, ha="left",
             fontsize=14, color=INK, weight="bold")
fig.text(.02, .905, f"{int(al.contracts.iloc[0]):,} contracts, Nov 11 – Dec 1, 2026. Every interval includes zero.",
         color=MUTED, fontsize=10.5)
fig.tight_layout(rect=(0, 0, 1, .92))
Path(a.out).parent.mkdir(parents=True, exist_ok=True)
fig.savefig(a.out, dpi=150)
