# Machine Learning for Cryptocurrency Prediction Markets

**Status: in progress.** This project tests whether machine learning can find patterns in Kalshi's short-term cryptocurrency markets. It works from a private dataset of 100M+ historical observations across nine coins: BTC, ETH, SOL, XRP, DOGE, ZEC, BNB, HYPE and NEAR.

## Does a model beat the market?

**Not so far.** The market price is already a probability forecast, so it is the benchmark to beat. `pipeline/market_benchmark.py` scores models and the Kalshi mid price on the same moments against official results. The models were built on October data and tested on 4,612 later contracts (Nov 11 – Dec 1, 2026).

| Forecast | Log loss (lower is better) | Gap to market, 95% interval |
|---|---|---|
| **Kalshi mid price** | **0.4737** | |
| Market-anchored logistic (chosen on validation) | 0.4737 | 0.0000 (−0.0005 to +0.0004) |
| Boosted trees: market price plus features | 0.4743 | −0.0006 (−0.0020 to +0.0008) |
| Logistic: coin price only | 0.4822 | −0.0085 (−0.0126 to −0.0046) |
| RBF SVM: original four features | 0.5374 | −0.0637 (−0.0728 to −0.0553) |

![Model against market by coin](results/market_benchmark/model_vs_market.png)

- **By segment:** none of the 39 segments tested (coin, time left, and both together) holds up after correcting for the number tested.
- **Simulated trades:** the chosen model lost 0.8¢ per contract after fees over 606 trades (95% interval −4.7¢ to +3.1¢).
- **Buying favourites at 96–99¢:** about break-even. The 98¢ level made +0.49¢ per contract over 3,226 trades (+0.02¢ to +0.91¢), but it is one of four levels tried and is a lead to retest, not a result.

The CNN and LSTM have not been run.

## Earlier results: direction over 60 seconds

These experiments use support vector machines (SVMs) with an RBF kernel. They predict whether a contract's YES ask price will be higher or lower 60 seconds later. **They do not predict the contract's final outcome.**

Results for six risk features on Bitcoin markets:

| Test | Test rows | Contracts | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| Contracts the model never saw | 2,858 | 343 | 53.1% | 53.1% |
| A later time period | 2,860 | 356 | 53.6% | 53.2% |

Random guessing scores 50% balanced accuracy, so the edge is small. These figures ignore fees, spreads and whether an order would fill, so they are not evidence of profit.

A separate experiment compared pairs of four features. The best pairs reached about 55% balanced accuracy on later data:

![SVM balanced accuracy for each feature pair](results/svm_risk4/01_model_performance.png)

## What's next

- Retest the 98¢ lead on contracts recorded after Dec 1, 2026.
- Train the CNN and LSTM in `pipeline/train_models.py` and score them against the market price. The script loads every raw quote into memory, so it should first be switched to the one-second bars from `extract_bars.py`.

## Repository layout

| Folder | Contents |
|---|---|
| `pipeline/` | Coinbase price collector, outcome-prediction models and Streamlit dashboard |
| `experiments/` | SVM, CNN and clustering experiments on short-term price moves |
| `results/` | Saved charts and scores |
| `tests/` | Checks for look-ahead, scoring and trade accounting |

## Methods

- **Features:** price volatility, maximum drawdown, distance from strike price, time to expiration, spread cost and underlying coin volatility, among others
- **Splits:** tests on later time periods and on contracts kept out of training
- **Leakage controls:** gaps between training and test periods, and model settings chosen using training data only
- **Metrics:** balanced accuracy for the experiments; precision, recall, F1, ROC-AUC and coverage for the outcome models

## Setup

```bash
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Copy `.env.example` to `.env` and set `DB_PATH` to your SQLite database.

## Data

The database is not included. The scripts expect one table per coin (`btc`, `eth` and so on) with these columns:

| Column | Meaning |
|---|---|
| `ticker` | Kalshi contract ticker |
| `timestamp` | Time of the observation (UTC) |
| `yes_ask`, `no_ask` | Ask prices from 0 to 1 |
| `coin_price` | Price of the underlying coin |

`pipeline/collector.py` records Coinbase prices only. It does not collect Kalshi quotes, and the database file must already exist.

## Usage

Run the SVM experiments:

```bash
cd experiments
python kalshi_svm_risk6_research_v3.py --db /path/to/kalshi_data.db --tables btc
python kalshi_svm_risk4_visual.py --db /path/to/kalshi_data.db --tables btc
```

Compare models with the market:

```bash
cd pipeline
python fetch_outcomes.py --db /path/to/kalshi_data.db   # official strikes and results, public API, no key
python extract_bars.py --db /path/to/kalshi_data.db     # one bar per second
python market_benchmark.py
python robustness.py entries
python robustness.py refit
python plot_benchmark.py
```

Train the outcome models, then open the dashboard:

```bash
cd pipeline
# fetch_outcomes.py (above) creates market_metadata.csv
python train_models.py --db /path/to/kalshi_data.db --metadata market_metadata.csv
streamlit run dashboard_ml.py
```

## Limitations

- In the four-feature experiment, the strike price is estimated from the first recorded coin price. By default, expiration is estimated from the last recorded observation.
- The recorded coin price is a stand-in for the index Kalshi settles on, and in October it ran about 13–14 basis points above it for BTC and ETH, close to a typical 15-minute move. `market_benchmark.py` corrects for this using past contracts. `modeling.py` does not, so its distance from strike is biased.
- Simulated trades assume a fill at the ask two seconds after the signal, with no size limit.
- Results come from historical data and may not hold in the future.

## Disclaimer

This is an educational project, not financial advice. It does not place trades and has not been used with real money.
