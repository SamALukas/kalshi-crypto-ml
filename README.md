# Machine Learning for Cryptocurrency Prediction Markets

**Status: in progress.** This project tests whether machine learning can find patterns in Kalshi's short-term cryptocurrency markets. It works from a private dataset of 100M+ historical observations across nine coins: BTC, ETH, SOL, XRP, DOGE, ZEC, BNB, HYPE and NEAR.

## Results so far

The first experiments use support vector machines (SVMs) with an RBF kernel. They predict whether a contract's YES ask price will be higher or lower 60 seconds later. **They do not predict the contract's final outcome.**

Results for six risk features on Bitcoin markets:

| Test | Test rows | Contracts | Accuracy | Balanced accuracy |
|---|---|---|---|---|
| Contracts the model never saw | 2,858 | 343 | 53.1% | 53.1% |
| A later time period | 2,860 | 356 | 53.6% | 53.2% |

Random guessing scores 50% balanced accuracy, so the edge is small. These figures ignore fees, spreads and whether an order would fill, so they are not evidence of profit.

A separate experiment compared pairs of four features. The best pairs reached about 55% balanced accuracy on later data:

![SVM balanced accuracy for each feature pair](results/svm_risk4/01_model_performance.png)

## What's next

`pipeline/train_models.py` trains a 1D CNN, a 2D CNN, an LSTM and SVMs to predict final contract outcomes. **It has no results yet**, because it needs official strike, expiration and settlement data for each contract.

## Repository layout

| Folder | Contents |
|---|---|
| `pipeline/` | Coinbase price collector, outcome-prediction models and Streamlit dashboard |
| `experiments/` | SVM, CNN and clustering experiments on short-term price moves |
| `results/` | Saved charts and scores from the SVM experiments |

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

Train the outcome models, then open the dashboard:

```bash
cd pipeline
# Copy market_metadata_template.csv to market_metadata.csv and add one row per contract
python train_models.py --db /path/to/kalshi_data.db --metadata market_metadata.csv
streamlit run dashboard_ml.py
```

## Limitations

- In the four-feature experiment, the strike price is estimated from the first recorded coin price. By default, expiration is estimated from the last recorded observation.
- The recorded coin price is a stand-in for the reference price Kalshi uses to settle contracts.
- Results come from historical data and may not hold in the future.

## Disclaimer

This is an educational project, not financial advice. It does not place trades and has not been used with real money.
