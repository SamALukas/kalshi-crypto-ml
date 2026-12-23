"""Follow-up checks on the market benchmark. Exploratory: these ran after the main test result was known.

    python robustness.py refit | entries        (run market_benchmark.py first)
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import market_benchmark as mb

OUT = Path("model_results/market_benchmark")


def refit(d):
    """Refit before every test day on everything already settled, so newer coins get training data too."""
    allf = ["market_logit", "time_to_expiry"] + mb.SPOT + mb.QUOTE
    make = {"Market-anchored logistic": lambda: mb.AnchoredLogit(mb.SPOT + mb.QUOTE, 1e-2),
            "Boosted trees": lambda: mb.Sk(mb.HistGradientBoostingClassifier(
                learning_rate=.05, max_iter=150, max_leaf_nodes=4, min_samples_leaf=500, l2_regularization=10,
                random_state=mb.SEED), allf)}
    te, rows = d[d.split == "test"], []
    for name, f in make.items():
        p = pd.Series(np.nan, te.index)
        for _, g in te.groupby("day"):
            p[g.index] = f().fit(d[d.close < g.t.min()]).predict(g)
        rows.append({"model": name, "segment": "ALL", **mb.compare(te, p.to_numpy())})
        for a, g in te.groupby("asset"):
            rows.append({"model": name, "segment": a, **mb.compare(g, p[g.index].to_numpy())})
    return pd.DataFrame(rows)


def entries(d):
    """Buy the favourite (YES or NO) the first time its ask is 96-99 cents, and hold to settlement."""
    rows = []
    both = pd.concat([d.assign(ask=d.yes_ask, fill=d.fill_yes_ask, won=d.outcome_yes),
                      d.assign(ask=d.no_ask, fill=d.fill_no_ask, won=1 - d.outcome_yes)])
    for lv in (.96, .97, .98, .99):
        q = both[(both.ask - lv).abs() < .005].sort_values("t").drop_duplicates("ticker")
        q = q[q.fill.between(.001, .999)]
        for part, g in [*q.groupby("split"), ("all", q)]:
            net = g.won - g.fill - .07 * g.fill * (1 - g.fill)
            b = mb.cluster_boot(net, g.close)
            rows.append({"ask": lv, "split": part, "trades": len(g), "paid": g.fill.mean(), "won": g.won.mean(),
                         "net_cents": 100 * b["mean"], "ci_low": 100 * b["lo"], "ci_high": 100 * b["hi"], "p": b["p"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    which = sys.argv[1]
    r = {"refit": refit, "entries": entries}[which](pd.read_parquet(OUT / "panel.parquet"))
    r.to_csv(OUT / f"robustness_{which}.csv", index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    keep = [c for c in r if c not in ("contracts", "slots", "market_brier", "model_brier", "market_accuracy", "model_accuracy")]
    print(r[keep].round(5).to_string(index=False))
