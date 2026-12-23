import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "pipeline"))
import market_benchmark as mb  # noqa: E402
from fetch_outcomes import ticker_close  # noqa: E402

OPEN = pd.Timestamp("2026-10-20 12:00", tz="UTC")


def fake_coin(n=4, seed=0):
    rng = np.random.default_rng(seed)
    bars, meta = [], []
    price = 100 * np.exp(np.cumsum(rng.normal(0, 1e-4, n * 900)))
    for i in range(n):
        start = OPEN + pd.Timedelta(minutes=15 * i)
        ts = start + pd.to_timedelta(np.arange(900) + 0.5, unit="s")
        ya = np.clip(0.5 + np.cumsum(rng.normal(0, .005, 900)), .05, .95)
        bars.append(pd.DataFrame({"ticker": f"T{i}", "timestamp": ts, "yes_ask": ya, "no_ask": 1.01 - ya,
                                  "coin_price": price[i * 900:(i + 1) * 900]}))
        meta.append({"ticker": f"T{i}", "asset": "BTC", "strike_price": price[i * 900],
                     "expiration_time": start + pd.Timedelta(minutes=15), "outcome_yes": i % 2})
    return pd.concat(bars, ignore_index=True), pd.DataFrame(meta)


def test_features_ignore_the_future():
    bars, meta = fake_coin()
    cut = OPEN + pd.Timedelta(minutes=37)
    a = mb.coin_features(bars, meta)
    changed = bars.copy()
    late = changed.timestamp > cut
    changed.loc[late, ["yes_ask", "no_ask", "coin_price"]] = [0.9, 0.11, 500.0]
    b = mb.coin_features(changed, meta)
    known = (a.t <= cut.timestamp()).to_numpy()
    feats = [c for c in a if not c.startswith("fill_")]
    pd.testing.assert_frame_equal(a.loc[known, feats], b.loc[known, feats])
    assert not a.loc[~known, feats].equals(b.loc[~known, feats])      # the change is visible afterwards


def test_quote_lookup_matches_brute_force():
    bars, meta = fake_coin()
    f = mb.coin_features(bars, meta)
    for _, r in f.sample(20, random_state=1).iterrows():
        g = bars[(bars.ticker == r.ticker) & (bars.timestamp <= pd.Timestamp(r.t, unit="s", tz="UTC"))]
        assert r.yes_ask == g.yes_ask.iloc[-1]
        assert r.market == pytest.approx((g.yes_ask.iloc[-1] + 1 - g.no_ask.iloc[-1]) / 2)


def synthetic_panel(edge, n=6000, seed=3):
    """Market price is exactly right when edge=0; otherwise it misses information carried by z."""
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({c: rng.normal(size=n) for c in set(mb.SPOT + mb.QUOTE)})
    d["market_logit"] = rng.normal(0, 1.2, n)
    d["market"] = mb.sigmoid(d.market_logit)
    d["outcome_yes"] = (rng.random(n) < mb.sigmoid(d.market_logit + edge * d.z)).astype(int)
    d["close"], d["day"], d["ticker"] = np.arange(n) // 6, (np.arange(n) // 600).astype(str), np.arange(n).astype(str)
    d["time_to_expiry"], d["t"] = 300.0, np.arange(n)
    return d.iloc[:n // 2], d.iloc[n // 2:]


def test_no_edge_is_reported_when_market_is_right():
    wins = 0
    for seed in range(10):
        tr, te = synthetic_panel(0, seed=seed)
        r = mb.compare(te, mb.AnchoredLogit(mb.SPOT + mb.QUOTE, 1e-3).fit(tr).predict(te))
        wins += r["ci_low"] > 0
    assert wins <= 1


def test_planted_edge_is_found():
    tr, te = synthetic_panel(0.5)
    r = mb.compare(te, mb.AnchoredLogit(mb.SPOT + mb.QUOTE, 1e-3).fit(tr).predict(te))
    assert r["ci_low"] > 0


def test_market_scored_against_itself_is_zero():
    _, te = synthetic_panel(0)
    assert mb.compare(te, te.market.to_numpy())["improvement"] == 0


def test_trade_accounting():
    d = pd.DataFrame({"ticker": ["a", "a", "b"], "t": [1, 2, 1], "yes_ask": [.50, .50, .60], "no_ask": [.51, .51, .41],
                      "fill_yes_ask": [.52, .5, .6], "fill_no_ask": [.49, .51, .42], "outcome_yes": [1, 1, 0]})
    q = mb.trades(d, np.array([.7, .9, .3]), 0.02).set_index("ticker")
    assert len(q) == 2                                               # one trade per contract, the first signal
    assert q.loc["a", "net"] == pytest.approx(1 - .52 - .07 * .52 * .48)
    assert q.loc["b", "side"] == "NO" and q.loc["b", "net"] == pytest.approx(1 - .42 - .07 * .42 * .58)


def test_holm_and_ticker_close():
    assert mb.holm([.01, .04, .03]) == pytest.approx([.03, .06, .06])
    assert ticker_close("KXBTC15M-26DEC011245-45") == pd.Timestamp("2026-12-01 17:45", tz="UTC")   # EST
    assert ticker_close("KXBTC15M-26OCT311930-30") == pd.Timestamp("2026-10-31 23:30", tz="UTC")   # EDT


def test_mixed_timestamp_formats_survive_loading(tmp_path):
    import sqlite3
    from modeling import load_data
    db = tmp_path / "x.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE btc (ticker TEXT, timestamp TEXT, yes_ask REAL, no_ask REAL, coin_price REAL)")
        c.executemany("INSERT INTO btc VALUES ('A', ?, .5, .51, 100)",
                      [("2026-11-24 21:26:23.933714+00:00",), ("2026-10-31 23:15:00.494112",), ("2026-10-31 23:15:01",)])
    assert len(load_data(db)) == 3


def test_price_gap_is_recovered_without_lookahead():
    opens = np.arange(20) * 900.0 + 900
    cts = np.arange(0, 20 * 900 + 900, 1.0)
    rng = np.random.default_rng(0)
    index = np.cumsum(rng.normal(0, 5e-5, len(cts)))
    strike = np.array([index[int(o) - 59:int(o) + 1].mean() for o in opens])
    gap = mb.price_gap(cts, index + 0.0014, opens, strike)
    assert np.abs(gap - 0.0014).max() < 1e-4
    late = cts > opens[10] + 30
    assert np.array_equal(gap[:11], mb.price_gap(cts, index + 0.0014 + late, opens, strike)[:11])
