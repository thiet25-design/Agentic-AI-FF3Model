# FF3 + XGBoost Stock Analysis Pipeline

## Overview
This project combines classical asset pricing and machine learning to analyze equity returns through two complementary workflows: a Fama-French 3-Factor regression pipeline and an XGBoost-based return prediction and signal generation pipeline. The goal is to turn raw market and macro data into interpretable factor exposures, predictive signals, and polished Excel outputs that are useful for research, screening, and decision support.

## How AI Was Leveraged
- Codex was used to design and implement the modular FF3 pipeline, including data ingestion, monthly resampling, factor alignment, regression reporting, and Excel export.
- Codex helped build the XGBoost forecasting workflow, including feature engineering for OHLCV, momentum, volatility, and macro inputs.
- Claude and Codex were used to reason through edge cases such as bad tickers, insufficient history, missing macro data, and month-end alignment errors.
- AI assisted with scraping-style parsing logic for irregular external data sources, especially extracting the monthly Fama-French table from the Ken French Data Library format.
- AI was used to generate sub-agent style audit logic for data validation, model specification checks, workbook verification, and output consistency testing.
- Codex helped shape the signal-generation framework, including Z-score thresholding, LONG/SHORT/NEUTRAL labeling, and ranking logic across tickers.
- AI also improved Excel presentation by generating formatting logic for dashboards, signal logs, detail sheets, number formatting, charts, and layout cleanup.

## Models
- Fama-French 3-Factor Regression (FF3)
- XGBoost Return Predictor with Z-Score Trading Signals

## Features
- Monthly OHLCV market data from Yahoo Finance
- Adjusted-close return construction for the FF3 workflow
- Fama-French market, SMB, and HML factor integration
- VIX macro feature integration for the XGBoost pipeline
- Technical indicators including RSI, MACD, ATR, and Bollinger features
- Momentum, volatility, skewness, kurtosis, and moving-average derived features
- Rolling Z-score signal generation on predicted returns
- Multi-ticker ranking by alpha and Sharpe ratio
- Excel dashboard output with summary sheets and per-ticker detail tabs

## Signal Logic
The XGBoost pipeline converts predicted next-month returns into trading signals using a rolling Z-score framework. A threshold of `1.5` is used as a conservative cutoff: predictions with Z-scores above `+1.5` are labeled `LONG`, predictions below `-1.5` are labeled `SHORT`, and values in between are labeled `NEUTRAL`. This approach is designed to trade only higher-conviction forecasts rather than every model output, and the resulting strategy quality is summarized with metrics such as directional hit rate and Signal Sharpe ratio.

## Setup & Usage
```bash
pip install -r requirements.txt

# Run the FF3 regression for one ticker
python ff3_model.py AAPL

# Run the FF3 regression for multiple tickers and rank them by alpha and Sharpe ratio
python ff3_model.py AAPL MSFT NVDA

# Optional: specify a custom Excel output file
python ff3_model.py AAPL MSFT --output ff3_rankings.xlsx

# Run the XGBoost pipeline
python xgboost_stock_pipeline.py

# To change XGBoost tickers, edit the TICKERS list at the bottom of xgboost_stock_pipeline.py
```

## Output
The XGBoost workflow exports a formatted Excel workbook with a high-level `Dashboard` sheet, a `Signal Log` sheet that consolidates model predictions and signal history across tickers, and per-ticker detail sheets containing model metrics, predictions, cumulative return comparisons, and charts. The FF3 workflow exports regression summary tables, aligned monthly factor/return data, and in multi-ticker mode produces ranking tables by alpha and Sharpe ratio.

## Tech Stack
Python, XGBoost, yfinance, pandas_datareader, scikit-learn, openpyxl, ta, scipy, optuna

## Results
Add your final results here once experiments are complete. Suggested items to report:

- Signal Sharpe ratio by ticker
- Average monthly alpha ranking across tickers
- Best and worst performing model configurations
- Hit rate or directional accuracy for LONG/SHORT signals
- Any out-of-sample performance notes or regime-specific observations
