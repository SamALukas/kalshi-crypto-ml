import os, sqlite3
from pathlib import Path
import pandas as pd
import plotly.express as px
import streamlit as st
from dotenv import load_dotenv

load_dotenv()
DB=os.getenv("DB_PATH","").strip()
RESULTS=Path(os.getenv("MODEL_RESULTS_DIR","model_results"))
st.set_page_config(page_title="Kalshi ML Research",layout="wide")
st.title("Kalshi Cryptocurrency Market — ML Research")
st.caption("Historical research only. No live trading instructions or order execution.")
if not DB or not Path(DB).exists():
    st.error("Set DB_PATH in .env to your existing SQLite database."); st.stop()
def connect():
    return sqlite3.connect(Path(DB).resolve().as_uri()+"?mode=ro",uri=True,timeout=30)

t1,t2,t3=st.tabs(["Model evaluation","Historical quotes","Methodology"])
with t1:
    f=RESULTS/"all_model_results.csv"
    if not f.exists(): st.info("No results yet. Complete market_metadata.csv and run train_models.py.")
    else:
        d=pd.read_csv(f)
        if d.empty: st.warning("No eligible model results.")
        else:
            part=st.selectbox("Split",sorted(d.split.dropna().unique()))
            v=d[d.split.eq(part)]
            st.dataframe(v,use_container_width=True)
            if "precision" in v:
                st.plotly_chart(px.bar(v,x="entry_level",y="precision",color="model",barmode="group",
                                       title=f"Precision by entry group — {part}"),use_container_width=True)
            st.caption("Review precision with recall and coverage; precision alone can hide very low coverage.")
with t2:
    tables=["btc","eth","sol","xrp","doge","zec","bnb","hype","near"]
    table=st.selectbox("Asset table",tables)
    with connect() as c:
        tickers=[r[0] for r in c.execute(f'SELECT ticker FROM "{table}" GROUP BY ticker ORDER BY MAX(timestamp) DESC LIMIT 100')]
    if tickers:
        ticker=st.selectbox("Ticker",tickers); limit=st.select_slider("Rows",options=[5000,10000,25000,50000],value=10000)
        with connect() as c:
            d=pd.read_sql_query(f'SELECT timestamp,yes_ask,no_ask,coin_price FROM "{table}" WHERE ticker=? ORDER BY timestamp DESC LIMIT ?',
                                c,params=(ticker,limit))
        d["timestamp"]=pd.to_datetime(d.timestamp,utc=True,errors="coerce"); d=d.sort_values("timestamp")
        st.plotly_chart(px.line(d,x="timestamp",y=["yes_ask","no_ask"],title="YES/NO ask history"),use_container_width=True)
        st.plotly_chart(px.line(d,x="timestamp",y="coin_price",title="Stored underlying price"),use_container_width=True)
        st.dataframe(d.tail(300),use_container_width=True)
with t3:
    st.markdown("""
    - **1D CNN:** 300-second lookback.
    - **2D CNN:** 300-second time-by-feature matrix.
    - **LSTM:** 60-second lookback, hidden size 64, batch size 128.
    - **RBF SVM:** all six pairs among YES volatility, maximum drawdown, distance from strike, and time to expiration.
    - Entry groups: 0.96, 0.97, 0.98, 0.99.
    - Metrics: precision, recall, F1, ROC-AUC, coverage, accuracy, confusion matrix, and baseline YES rate.
    - Training uses official settlement outcomes and chronological ticker-group splits.
    - Underlying `coin_price` is only a proxy for distance-to-strike. The report notes Kalshi's CF Benchmarks reference and 60-second averaging; these sources are not assumed equivalent.
    - Historical classification performance does not establish profitability or guarantee future outcomes.
    """)
