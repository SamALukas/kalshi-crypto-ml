"""Does a model beat the Kalshi market price itself?

    python market_benchmark.py            # needs market_metadata.csv and model_results/bars

The earlier experiments compared models with a coin flip. Here the benchmark is the market: the mid price
(YES ask + YES bid) / 2, where YES bid = 1 - NO ask, read as a probability of YES. Models and market are
scored on the same moments against Kalshi's official results.

Design
  * One row per contract per minute, 14 to 1 minutes before close, using only quotes stamped at or before then.
  * Chronological: train Oct 18-27, validation Oct 28-31, test Nov 10 onward.
  * Every choice (penalty, model, trade threshold, which segments look good) is made on validation.
  * Confidence intervals resample whole 15-minute slots, because coins expiring together move together.
"""
import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from modeling import load_metadata

SEED = 42
GRID = np.arange(840, 0, -60)               # seconds before close
MAX_QUOTE_AGE = 10                          # seconds; older quotes are treated as a data gap
FILL_DELAY = 2                              # simulated orders fill at the quote 2 seconds after the signal
VALID_FROM = pd.Timestamp("2026-10-28", tz="UTC")
TEST_FROM = pd.Timestamp("2026-11-05", tz="UTC")
EPS = 1e-3

BASE4 = ["yes_volatility", "max_drawdown", "distance_from_strike", "time_to_expiry"]
SPOT = ["z", "fair_logit", "ret10_z", "ret30_z", "ret60_z", "ret300_z", "btc_ret10_z",
        "btc_ret30_z", "btc_ret60_z", "btc_z"]
QUOTE = ["overround", "dmid10", "dmid30", "dmid60", "yes_volatility", "max_drawdown", "log_vol"]


def logit(p):
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# ---------------------------------------------------------------- panel
def asof(ts, values, when):
    """Last value stamped at or before `when` (NaN if none). ts must be sorted. Also returns its age."""
    i = np.searchsorted(ts, when, side="right") - 1
    ok = i >= 0
    v = np.where(ok, values[np.maximum(i, 0)], np.nan)
    return v, np.where(ok, when - ts[np.maximum(i, 0)], np.inf)


def price_gap(cts, lp, opens, log_strike, half_life=3600, max_age=6 * 3600):
    """Log gap between our coin feed and the index behind Kalshi's strike, estimated for each contract.

    The strike is the index averaged over the minute before the open. Our feed over that same minute gives a
    precise reading of the gap; if that minute is missing, the first 30 seconds after the open give a rough one.
    Readings from this and earlier contracts are averaged with exponential decay. All of them are known by
    30 seconds after the open, and the first decision is 60 seconds after it.
    """
    def window(offsets, need):
        v = np.stack([np.where(a <= 5, x, np.nan) for x, a in (asof(cts, lp, opens + s) for s in offsets)], 1)
        n = np.isfinite(v).sum(1)
        return np.where(n >= need, np.nansum(v, 1) / np.maximum(n, 1), np.nan)
    before, after = window(range(-60, 1, 5), 8), window(range(5, 31, 5), 2)
    read = np.where(np.isfinite(before), before, after) - log_strike
    weight = np.where(np.isfinite(before), 1.0, 0.1) * np.isfinite(read)
    read = np.nan_to_num(read)
    out = np.full(len(opens), np.nan)
    for i, o in enumerate(opens):
        age = o - opens
        w = weight * np.where((age >= 0) & (age <= max_age), 0.5 ** (np.maximum(age, 0) / half_life), 0)
        if w.sum() > 0:
            out[i] = w @ read / w.sum()
    return out


def coin_features(bars, meta):
    """Panel rows for one coin. `bars` are per-second bars; all lookups are backward-looking."""
    bars = bars.sort_values("timestamp", kind="stable")
    secs = bars.timestamp.astype("int64").to_numpy() / {"ns": 1e9, "us": 1e6}[bars.timestamp.dt.unit]
    bars = bars.assign(sec=secs)
    c = bars.dropna(subset=["coin_price"])
    c = c[c.coin_price > 0]
    cts, lp = c.sec.to_numpy(), np.log(c.coin_price.to_numpy())

    meta = meta.sort_values("expiration_time")
    close = np.array([t.timestamp() for t in meta.expiration_time])
    T = (close[:, None] - GRID).ravel()
    rep = lambda a: np.repeat(np.asarray(a), len(GRID))
    f = pd.DataFrame({"ticker": rep(meta.ticker), "asset": rep(meta.asset), "close": rep(close),
                      "time_to_expiry": np.tile(GRID, len(meta)).astype(float), "t": T,
                      "strike": rep(meta.strike_price), "outcome_yes": rep(meta.outcome_yes).astype(int)})

    p0, age = asof(cts, lp, T)
    f["coin_age"] = age
    for s in (10, 30, 60, 300):
        p1, a1 = asof(cts, lp, T - s)
        f[f"ret{s}"] = np.where(a1 <= 15, p0 - p1, np.nan)
    # Volatility per sqrt(second) from 10-second returns over the previous 15 minutes.
    k = np.arange(0, 901, 10)
    m = np.stack([np.where(a <= 15, v, np.nan) for v, a in (asof(cts, lp, T - s) for s in k)], axis=1)
    r = np.diff(m, axis=1)
    n = np.isfinite(r).sum(axis=1)
    f["vol"] = np.sqrt(np.where(n >= 5, np.nansum(r ** 2, axis=1) / np.maximum(n, 1), np.nan) / 10)
    f["vol"] = f.vol.clip(lower=1e-6)
    f["distance_from_strike"] = np.exp(p0) / f.strike - 1
    f["price_gap"] = rep(price_gap(cts, lp, close - 900, np.log(meta.strike_price.to_numpy())))
    # Settlement averages the final 60 seconds, so remaining variance is slightly below the time left.
    sd = f.vol * np.sqrt(np.maximum(f.time_to_expiry - 40, 10))
    f["z_raw"] = (p0 - np.log(f.strike)) / sd
    f["z"] = (p0 - np.log(f.strike) - f.price_gap) / sd
    f["fair_logit"] = logit(norm.cdf(f.z))
    for s in (10, 30, 60, 300):
        f[f"ret{s}_z"] = f[f"ret{s}"] / (f.vol * np.sqrt(s))
    f["log_vol"] = np.log(f.vol)

    # Quotes are looked up inside their own contract only.
    groups = {k: g for k, g in bars.groupby("ticker", sort=False)}
    cols = {k: [] for k in ["yes_ask", "no_ask", "quote_age", "fill_yes_ask", "fill_no_ask", "dmid10", "dmid30",
                            "dmid60", "yes_volatility", "max_drawdown"]}
    for tk, cl in zip(meta.ticker, close):
        g, t = groups.get(tk), cl - GRID
        if g is None:
            for v in cols.values():
                v.append(np.full(len(GRID), np.nan))
            continue
        ts, ya, na = g.sec.to_numpy(), g.yes_ask.to_numpy(), g.no_ask.to_numpy()
        mid = (ya + 1 - na) / 2
        y, qa = asof(ts, ya, t)
        cols["yes_ask"].append(y); cols["quote_age"].append(qa)
        cols["no_ask"].append(asof(ts, na, t)[0])
        cols["fill_yes_ask"].append(asof(ts, ya, t + FILL_DELAY)[0])
        cols["fill_no_ask"].append(asof(ts, na, t + FILL_DELAY)[0])
        m0 = asof(ts, mid, t)[0]
        for s in (10, 30, 60):
            cols[f"dmid{s}"].append(m0 - asof(ts, mid, t - s)[0])
        w = np.stack([asof(ts, ya, t - s)[0] for s in range(60, -1, -5)], axis=1)
        cols["yes_volatility"].append(np.diff(w, axis=1).std(axis=1))
        cols["max_drawdown"].append((np.maximum.accumulate(w, axis=1) - w).max(axis=1))
    for k, v in cols.items():
        f[k] = np.concatenate(v)
    f["yes_bid"] = 1 - f.no_ask
    f["market"] = (f.yes_ask + f.yes_bid) / 2
    f["overround"] = f.yes_ask + f.no_ask - 1
    return f


def _load_coin(files, meta):
    return coin_features(pd.concat(map(pd.read_parquet, files), ignore_index=True), meta)


def build_panel(bars_dir, meta):
    jobs = [(sorted(Path(bars_dir).glob(f"{asset.lower()}_*.parquet")), m) for asset, m in meta.groupby("asset")]
    with ProcessPoolExecutor(3) as ex:
        frames = [f.result() for f in [ex.submit(_load_coin, *j) for j in jobs if j[0]]]
    d = pd.concat(frames, ignore_index=True)
    btc = d[d.asset == "BTC"][["t", "ret10_z", "ret30_z", "ret60_z", "z"]].rename(
        columns=lambda c: c if c == "t" else f"btc_{c}")
    d = d.merge(btc, on="t", how="left")
    raw = len(d)
    ok = ((d.quote_age <= MAX_QUOTE_AGE) & (d.coin_age <= MAX_QUOTE_AGE) & d.vol.notna() & d.z.notna()
          & d.yes_ask.between(0, 1) & d.no_ask.between(0, 1)
          # A negative overround means one side of the stored quote is stale; >10c is not a usable price.
          & d.overround.between(-1e-9, 0.10))
    d = d[ok].copy()
    feats = sorted(set(SPOT + QUOTE))
    d[feats] = d[feats].replace([np.inf, -np.inf], np.nan).clip(-15, 15)
    d["market_logit"] = logit(d.market)
    when = pd.to_datetime(d.close, unit="s", utc=True)
    d["day"] = when.dt.strftime("%Y-%m-%d")
    d["split"] = np.where(when < VALID_FROM, "train", np.where(when < TEST_FROM, "validation", "test"))
    d["phase"] = pd.cut(d.time_to_expiry, [0, 240, 540, 900], labels=["1-4 min", "5-9 min", "10-14 min"]).astype(str)
    print(f"Panel: {len(d):,} usable rows of {raw:,} (contract, minute) pairs, {d.ticker.nunique():,} contracts")
    return d.sort_values(["t", "asset"]).reset_index(drop=True)


# ---------------------------------------------------------------- models
class AnchoredLogit:
    """Logistic regression that starts from the market price; the L2 penalty pulls it back to the market."""
    def __init__(self, cols, lam):
        self.cols, self.lam = cols, lam

    def _x(self, d):
        x = d[self.cols].fillna(self.med).to_numpy(float)
        x = np.clip((x - self.mu) / self.sd, -5, 5)
        return np.column_stack([x, d.market_logit / 3, np.ones(len(d))])

    def fit(self, d):
        self.med = d[self.cols].median()
        x = d[self.cols].fillna(self.med).to_numpy(float)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-9
        X, off, y = self._x(d), d.market_logit.to_numpy(), d.outcome_yes.to_numpy()

        def loss(w):
            s = off + X @ w
            return np.mean(np.logaddexp(0, s) - y * s) + self.lam * w @ w, X.T @ (sigmoid(s) - y) / len(y) + 2 * self.lam * w
        self.w = minimize(loss, np.zeros(X.shape[1]), jac=True, method="L-BFGS-B").x
        return self

    def predict(self, d):
        return sigmoid(d.market_logit.to_numpy() + self._x(d) @ self.w)


class Sk:
    """Small adapter: fixed columns, training-median imputation, optional even subsample."""
    def __init__(self, model, cols, cap=None):
        self.model, self.cols, self.cap = model, cols, cap

    def fit(self, d):
        self.med = d[self.cols].median()
        if self.cap and len(d) > self.cap:
            d = d.sample(self.cap, random_state=SEED)
        self.model.fit(d[self.cols].fillna(self.med), d.outcome_yes)
        return self

    def predict(self, d):
        return self.model.predict_proba(d[self.cols].fillna(self.med))[:, 1]


def candidates():
    allf = ["market_logit", "time_to_expiry"] + SPOT + QUOTE
    hgb = lambda leaf, lr: HistGradientBoostingClassifier(
        learning_rate=lr, max_iter=150, max_leaf_nodes=leaf, min_samples_leaf=500, l2_regularization=10,
        random_state=SEED)
    return {
        "Original 4 features, RBF SVM": [Sk(make_pipeline(StandardScaler(), SVC(
            C=c, probability=True, random_state=SEED)), BASE4, 6000) for c in (1, 3)],
        "Coin price only, logistic": [Sk(make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=500)),
                                         SPOT + ["time_to_expiry"]) for c in (0.01, 1)],
        "Market + features, boosted trees": [Sk(hgb(l, r), allf) for l in (4, 8) for r in (0.02, 0.05)],
        "Market-anchored logistic": [AnchoredLogit(SPOT + QUOTE, lam) for lam in (1e-4, 1e-3, 1e-2, 1e-1)],
    }


# ---------------------------------------------------------------- scoring
def log_loss(y, p):
    p = np.clip(p, EPS, 1 - EPS)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def cluster_boot(value, cluster, n=2000):
    """Mean, 95% interval and two-sided p-value for `value`, resampling whole clusters."""
    g = pd.DataFrame({"v": np.asarray(value, float), "c": np.asarray(cluster)}).groupby("c").v.agg(["sum", "size"])
    s, k = g["sum"].to_numpy(), g["size"].to_numpy()
    mean = s.sum() / k.sum()
    if len(g) < 20:
        return {"mean": mean, "lo": np.nan, "hi": np.nan, "p": np.nan, "slots": len(g)}
    rng = np.random.default_rng(SEED)
    draws = np.empty(n)
    for i in range(0, n, 200):
        idx = rng.integers(0, len(g), (200, len(g)))
        draws[i:i + 200] = s[idx].sum(1) / k[idx].sum(1)
    lo, hi = np.quantile(draws, [.025, .975])
    p = 2 * norm.sf(abs(mean) / max(draws.std(), 1e-12))
    return {"mean": mean, "lo": lo, "hi": hi, "p": p, "slots": len(g)}


def compare(d, p):
    """Model against market on the same rows. Positive improvement = model better."""
    y, m = d.outcome_yes.to_numpy(), d.market.to_numpy()
    lm, lp = log_loss(y, m), log_loss(y, p)
    b = cluster_boot(lm - lp, d.close)
    daily = pd.Series(lm - lp).groupby(d.day.to_numpy()).mean()
    return {"rows": len(d), "contracts": d.ticker.nunique(), "slots": b["slots"],
            "market_log_loss": lm.mean(), "model_log_loss": lp.mean(), "improvement": b["mean"],
            "ci_low": b["lo"], "ci_high": b["hi"], "p_value": b["p"],
            "market_brier": np.mean((m - y) ** 2), "model_brier": np.mean((p - y) ** 2),
            "market_accuracy": np.mean((m >= .5) == y), "model_accuracy": np.mean((p >= .5) == y),
            "days_ahead": int((daily > 0).sum()), "days": len(daily)}


def holm(p):
    p = np.asarray(p, float)
    order, out, run = np.argsort(p), np.empty(len(p)), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1, (len(p) - i) * p[j]))
        out[j] = run
    return out


def trades(d, p, threshold):
    """First signal per contract, held to settlement. Buys at the ask and pays Kalshi's 7% x P x (1-P) fee."""
    fee = lambda a: 0.07 * a * (1 - a)
    q = d.assign(p=p)
    ey, en = q.p - q.yes_ask - fee(q.yes_ask), 1 - q.p - q.no_ask - fee(q.no_ask)
    q["side"], q["edge"] = np.where(ey >= en, "YES", "NO"), np.maximum(ey, en)
    q["price"] = np.where(q.side == "YES", q.fill_yes_ask, q.fill_no_ask)
    # Skip fills where the later quote is crossed or has no seller left.
    good = (q.fill_yes_ask + q.fill_no_ask >= 1 - 1e-9) & q.price.between(0.001, 0.999)
    q = q[(q.edge > threshold) & good].sort_values("t").drop_duplicates("ticker")
    won = np.where(q.side == "YES", q.outcome_yes, 1 - q.outcome_yes)
    q["gross"] = won - q.price
    q["net"] = q.gross - fee(q.price)
    return q


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--metadata", default="market_metadata.csv")
    ap.add_argument("--bars", default="model_results/bars")
    ap.add_argument("--out", default="model_results/market_benchmark")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = out / "panel.parquet"
    if cache.exists():
        d = pd.read_parquet(cache)
    else:
        d = build_panel(a.bars, load_metadata(a.metadata))
        d.to_parquet(cache, index=False)
    tr, va, te = (d[d.split == s] for s in ("train", "validation", "test"))
    for n, s in [("train", tr), ("validation", va), ("test", te)]:
        print(f"{n:<11}{len(s):>8,} rows {s.ticker.nunique():>6,} contracts  {s.day.min()} to {s.day.max()}")

    # 1. Tune on validation, refit on train + validation, score the test period once.
    rows, val_p, test_p = [], {}, {}
    fit_all = pd.concat([tr, va])
    for name, grid in candidates().items():
        fitted = [m.fit(tr) for m in grid]
        vl = [log_loss(va.outcome_yes, m.predict(va)).mean() for m in fitted]
        best = grid[int(np.argmin(vl))]
        val_p[name] = best.predict(va)
        test_p[name] = best.fit(fit_all).predict(te)
        for part, frame, p in [("validation", va, val_p[name]), ("test", te, test_p[name])]:
            rows.append({"model": name, "split": part, **compare(frame, p)})
        print("done:", name, flush=True)
    models = pd.DataFrame(rows)
    chosen = models[models.split == "validation"].sort_values("model_log_loss").iloc[0].model
    models["chosen_on_validation"] = models.model == chosen
    models.to_csv(out / "models_vs_market.csv", index=False)

    # 2. Where is the chosen model ahead? Segments are shortlisted on validation, then checked on test.
    vp, tp = pd.Series(val_p[chosen], va.index), pd.Series(test_p[chosen], te.index)
    seg = []
    for kind, keys in [("coin", ["asset"]), ("time left", ["phase"]), ("coin x time left", ["asset", "phase"])]:
        for k, g in te.groupby(keys):
            v = va[(va[keys] == list(k)).all(axis=1)]
            r = {"kind": kind, "segment": ", ".join(k), **compare(g, tp[g.index].to_numpy())}
            vv = compare(v, vp[v.index].to_numpy()) if len(v) else {}
            seg.append({**r, "val_improvement": vv.get("improvement", np.nan), "val_p": vv.get("p_value", np.nan)})
    seg = pd.DataFrame(seg)
    seg["shortlisted"] = (seg.val_improvement > 0) & (seg.val_p < 0.10)
    seg["p_holm_all"] = holm(seg.p_value.fillna(1))
    seg["p_holm_shortlist"] = np.nan
    if seg.shortlisted.any():
        seg.loc[seg.shortlisted, "p_holm_shortlist"] = holm(seg.loc[seg.shortlisted, "p_value"].fillna(1))
    seg.to_csv(out / "segments_vs_market.csv", index=False)

    # 3. Would it have paid? The threshold is picked on validation.
    tests = []
    for th in (0, .01, .02, .03, .05, .08):
        q = trades(va, val_p[chosen], th)
        if len(q) >= 100:
            tests.append((q.net.mean(), th))
    th = max(tests)[1] if tests else 0.02
    tr_rows = []
    for x in (0, .01, .02, .03, .05, .08):
        for part, frame, p in [("validation", va, val_p[chosen]), ("test", te, test_p[chosen])]:
            q = trades(frame, p, x)
            if len(q):
                b = cluster_boot(q.net, q.close)
                tr_rows.append({"split": part, "threshold": x, "chosen": x == th, "trades": len(q),
                                "avg_price": q.price.mean(), "win_rate": (q.gross > 0).mean(),
                                "gross_cents": 100 * q.gross.mean(), "net_cents": 100 * b["mean"],
                                "ci_low": 100 * b["lo"], "ci_high": 100 * b["hi"], "p_value": b["p"]})
    tr_rows = pd.DataFrame(tr_rows)
    tr_rows.to_csv(out / "trade_simulation.csv", index=False)
    te.assign(model=test_p[chosen])[["ticker", "asset", "day", "close", "time_to_expiry", "phase", "market", "model",
                                     "outcome_yes"]].to_parquet(out / "test_predictions.parquet", index=False)
    # Calibration of the market itself on the test period
    cal = te.assign(bin=pd.cut(te.market, [0, .05, .1, .2, .3, .4, .5, .6, .7, .8, .9, .95, 1], include_lowest=True)
                    .astype(str), model=test_p[chosen]).groupby("bin").agg(
        rows=("market", "size"), market=("market", "mean"), model=("model", "mean"), actual=("outcome_yes", "mean"))
    cal.to_csv(out / "calibration.csv")
    (out / "summary.json").write_text(json.dumps({"chosen_model": chosen, "trade_threshold": th}, indent=2))

    pd.set_option("display.width", 250, "display.max_columns", 40)
    print("\nCHOSEN ON VALIDATION:", chosen)
    show = ["split", "rows", "market_log_loss", "model_log_loss", "improvement", "ci_low", "ci_high", "p_value",
            "market_accuracy", "model_accuracy", "days_ahead", "days"]
    print(models[["model"] + show].round(5).to_string(index=False))
    print(seg[["segment", "rows", "improvement", "ci_low", "ci_high", "p_value", "p_holm_all", "days_ahead", "days",
               "val_improvement", "val_p", "shortlisted", "p_holm_shortlist"]].round(5).to_string(index=False))
    print(tr_rows.round(3).to_string(index=False))
    print(cal.round(3).to_string())


if __name__ == "__main__":
    main()
