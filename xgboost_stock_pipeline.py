#!/usr/bin/env python
"""
XGBoost monthly stock return prediction pipeline.
"""

from __future__ import annotations

import json
import math
import warnings
from datetime import datetime
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Tuple

import numpy as np
import pandas as pd
import yfinance as yf
from openpyxl import Workbook
from openpyxl.chart import BarChart, LineChart, Reference, ScatterChart, Series
from openpyxl.formatting.rule import CellIsRule
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows
from pandas_datareader import data as web
from scipy.stats import loguniform, randint, spearmanr, uniform
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from ta.momentum import RSIIndicator
from ta.trend import MACD
from ta.volatility import AverageTrueRange, BollingerBands
from xgboost import XGBRegressor

try:
    import optuna

    OPTUNA_AVAILABLE = True
except ImportError:  # pragma: no cover - only used when optuna is absent
    optuna = None
    OPTUNA_AVAILABLE = False


warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)
if OPTUNA_AVAILABLE:
    optuna.logging.set_verbosity(optuna.logging.WARNING)

START_DATE_DEFAULT = "1900-01-01"
OUTPUT_FILE = "XGBoost_Results.xlsx"
TARGET_COLUMN = "target_next_month_return"
PREDICTION_FILE = OUTPUT_FILE
MIN_MODELED_ROWS = 50
APPROX_MIN_RAW_HISTORY_MONTHS = 30
Z_SCORE_THRESHOLD = 1.5
Z_SCORE_MIN_OBSERVATIONS = 6

_FF3_CACHE: pd.DataFrame | None = None
_VIX_CACHE: pd.DataFrame | None = None


@dataclass
class CoverageReport:
    ticker: str
    start: pd.Timestamp
    end: pd.Timestamp
    rows: int
    feature_count: int


def _normalize_yfinance_columns(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flatten yfinance columns when they arrive as a MultiIndex."""
    if not isinstance(data.columns, pd.MultiIndex):
        data.columns.name = None
        return data

    if ticker in data.columns.get_level_values(-1):
        normalized = data.xs(ticker, axis=1, level=-1)
    elif ticker in data.columns.get_level_values(0):
        normalized = data.xs(ticker, axis=1, level=0)
    else:
        normalized = data.copy()
        normalized.columns = [
            "_".join(str(part) for part in col if str(part))
            for col in normalized.columns.to_flat_index()
        ]

    if isinstance(normalized, pd.Series):
        normalized = normalized.to_frame()

    normalized.columns.name = None
    return normalized


def _month_end_index(index: pd.Index) -> pd.DatetimeIndex:
    idx = pd.to_datetime(index)
    if getattr(idx, "tz", None) is not None:
        idx = idx.tz_localize(None)
    return idx.to_period("M").to_timestamp("M")


def _download_monthly_ohlcv(ticker: str, start_date: str | None = None) -> pd.DataFrame:
    history = yf.download(
        ticker,
        start=start_date,
        period=None if start_date else "max",
        interval="1mo",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if history.empty:
        raise ValueError(
            f"Yahoo Finance returned no monthly history for '{ticker}'. "
            "The ticker may be invalid, delisted, or blocked by network settings."
        )

    history = _normalize_yfinance_columns(history, ticker)
    history.index = _month_end_index(history.index)
    history = history.sort_index()
    history = history[~history.index.duplicated(keep="last")]

    required_cols = ["Open", "High", "Low", "Close", "Volume"]
    for column in required_cols:
        if column not in history.columns:
            raise ValueError(f"Monthly history for '{ticker}' is missing '{column}'.")

    if "Adj Close" not in history.columns:
        history["Adj Close"] = history["Close"]

    keep_cols = ["Open", "High", "Low", "Close", "Adj Close", "Volume"]
    return history[keep_cols].apply(pd.to_numeric, errors="coerce")


def _download_ff3_factors(start_date: str | None = None) -> pd.DataFrame:
    global _FF3_CACHE
    if _FF3_CACHE is None:
        ff3 = web.DataReader(
            "F-F_Research_Data_Factors",
            "famafrench",
            start=pd.Timestamp(START_DATE_DEFAULT),
        )[0].copy()
        ff3.index = ff3.index.to_timestamp("M")
        ff3.index.name = "Date"
        ff3 = ff3.rename(columns={"Mkt-RF": "ff_mkt_rf", "SMB": "ff_smb", "HML": "ff_hml"})
        ff3 = ff3[["ff_mkt_rf", "ff_smb", "ff_hml"]].apply(pd.to_numeric, errors="coerce") / 100.0
        _FF3_CACHE = ff3.sort_index()

    if start_date:
        return _FF3_CACHE.loc[pd.Timestamp(start_date) :]
    return _FF3_CACHE.copy()


def _download_vix(start_date: str | None = None) -> pd.DataFrame:
    global _VIX_CACHE
    if _VIX_CACHE is None:
        vix = _download_monthly_ohlcv("^VIX", start_date=START_DATE_DEFAULT)
        _VIX_CACHE = vix.rename(columns={"Close": "vix_close"})[["vix_close"]]

    if start_date:
        return _VIX_CACHE.loc[pd.Timestamp(start_date) :]
    return _VIX_CACHE.copy()


def _merge_macro_data(stock: pd.DataFrame, vix: pd.DataFrame, ff3: pd.DataFrame) -> pd.DataFrame:
    merged = stock.join(vix, how="left")
    merged = merged.join(ff3, how="left")

    original_vix_missing = merged["vix_close"].isna()
    merged["vix_close"] = merged["vix_close"].ffill(limit=3)
    merged["vix_imputed"] = (original_vix_missing & merged["vix_close"].notna()).astype(int)

    ff3_cols = ["ff_mkt_rf", "ff_smb", "ff_hml"]
    original_ff3_missing = merged[ff3_cols].isna().any(axis=1)
    merged[ff3_cols] = merged[ff3_cols].ffill(limit=2)
    merged["ff3_imputed"] = (original_ff3_missing & merged[ff3_cols].notna().all(axis=1)).astype(int)

    macro_complete_mask = merged[["vix_close"] + ff3_cols].notna().all(axis=1)
    merged = merged.loc[macro_complete_mask].copy()
    merged.index.name = "Date"
    return merged.sort_index()


def download_data(ticker: str, start_date: str = START_DATE_DEFAULT) -> pd.DataFrame:
    """Download monthly stock OHLCV, VIX, and FF3 factors and merge them by month."""
    stock = _download_monthly_ohlcv(ticker, start_date=start_date)
    ff3 = _download_ff3_factors(start_date=start_date)
    vix = _download_vix(start_date=start_date)
    return _merge_macro_data(stock, vix, ff3)


def _build_feature_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Create the full feature frame before the final NaN drop."""
    data = df.copy().sort_index()

    price = data["Adj Close"].fillna(data["Close"])
    data["monthly_return"] = price.pct_change(fill_method=None)
    data["log_return"] = np.log1p(data["monthly_return"])
    data[TARGET_COLUMN] = data["monthly_return"].shift(-1)

    data["volume_raw"] = data["Volume"]
    data["log_volume"] = np.log1p(data["Volume"])

    for period in (1, 3, 6, 12):
        data[f"momentum_{period}m"] = price.pct_change(periods=period, fill_method=None)

    for window in (3, 6, 12):
        data[f"sma_{window}m"] = price.rolling(window=window).mean()
        data[f"price_to_sma_{window}m"] = price / data[f"sma_{window}m"]

    data["golden_cross_3_12"] = (data["sma_3m"] > data["sma_12m"]).astype(int)

    data["rsi_14"] = RSIIndicator(close=price, window=14).rsi()
    macd = MACD(close=price, window_slow=26, window_fast=12, window_sign=9)
    data["macd"] = macd.macd()
    data["macd_signal"] = macd.macd_signal()

    atr = AverageTrueRange(
        high=data["High"],
        low=data["Low"],
        close=data["Close"],
        window=14,
    )
    data["atr_14"] = atr.average_true_range()

    bollinger = BollingerBands(close=price, window=20, window_dev=2)
    data["bollinger_width"] = bollinger.bollinger_wband() / 100.0
    data["bollinger_pct_b"] = bollinger.bollinger_pband()

    data["realized_vol_3m"] = data["log_return"].rolling(window=3).std(ddof=0)
    data["realized_vol_6m"] = data["log_return"].rolling(window=6).std(ddof=0)
    data["return_skew_12m"] = data["monthly_return"].rolling(window=12).skew()
    data["return_kurtosis_12m"] = data["monthly_return"].rolling(window=12).kurt()

    feature_cols = [
        "monthly_return",
        "log_return",
        "volume_raw",
        "log_volume",
        "momentum_1m",
        "momentum_3m",
        "momentum_6m",
        "momentum_12m",
        "sma_3m",
        "sma_6m",
        "sma_12m",
        "price_to_sma_3m",
        "price_to_sma_6m",
        "price_to_sma_12m",
        "golden_cross_3_12",
        "rsi_14",
        "macd",
        "macd_signal",
        "atr_14",
        "bollinger_width",
        "bollinger_pct_b",
        "realized_vol_3m",
        "realized_vol_6m",
        "return_skew_12m",
        "return_kurtosis_12m",
        "vix_close",
        "ff_mkt_rf",
        "ff_smb",
        "ff_hml",
    ]

    lagged_features = {
        f"{column}_lag{lag}": data[column].shift(lag)
        for column in feature_cols
        for lag in (1, 2, 3)
    }
    data = pd.concat([data, pd.DataFrame(lagged_features, index=data.index)], axis=1)

    lagged_feature_cols = list(lagged_features.keys())
    return data[[TARGET_COLUMN] + feature_cols + lagged_feature_cols].sort_index()


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create strictly non-forward-looking monthly features and the next-month target."""
    modeled = _build_feature_frame(df)
    modeled = modeled.dropna().sort_index()
    return modeled


def _split_training_eval(
    X_train: pd.DataFrame, y_train: pd.Series
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    eval_size = max(1, int(math.ceil(len(X_train) * 0.10)))
    if len(X_train) <= eval_size:
        raise ValueError("Training set is too small to create an evaluation window.")

    split_at = len(X_train) - eval_size
    return (
        X_train.iloc[:split_at],
        X_train.iloc[split_at:],
        y_train.iloc[:split_at],
        y_train.iloc[split_at:],
    )


def _optuna_objective(
    trial: "optuna.Trial", X_train: pd.DataFrame, y_train: pd.Series, n_splits: int
) -> float:
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 200, 900),
        "max_depth": trial.suggest_int("max_depth", 2, 8),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.20, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 1,
        "objective": "reg:squarederror",
        "early_stopping_rounds": 50,
    }

    splitter = TimeSeriesSplit(n_splits=n_splits)
    fold_scores: List[float] = []

    for train_idx, valid_idx in splitter.split(X_train):
        X_fold_train = X_train.iloc[train_idx]
        y_fold_train = y_train.iloc[train_idx]
        X_fold_valid = X_train.iloc[valid_idx]
        y_fold_valid = y_train.iloc[valid_idx]

        if len(X_fold_train) < 15:
            continue

        X_inner_train, X_inner_eval, y_inner_train, y_inner_eval = _split_training_eval(
            X_fold_train, y_fold_train
        )

        model = XGBRegressor(**params)
        model.fit(
            X_inner_train,
            y_inner_train,
            eval_set=[(X_inner_eval, y_inner_eval)],
            verbose=False,
        )
        predictions = model.predict(X_fold_valid)
        rmse = float(np.sqrt(mean_squared_error(y_fold_valid, predictions)))
        fold_scores.append(rmse)

    if not fold_scores:
        return float("inf")

    return float(np.mean(fold_scores))


def _randomized_search_params(X_train: pd.DataFrame, y_train: pd.Series, n_splits: int) -> Dict[str, Any]:
    base_estimator = XGBRegressor(
        objective="reg:squarederror",
        reg_alpha=0.1,
        reg_lambda=1.0,
        random_state=42,
        n_jobs=1,
    )
    param_distributions = {
        "n_estimators": randint(200, 901),
        "max_depth": randint(2, 9),
        "learning_rate": loguniform(0.01, 0.20),
        "subsample": uniform(0.6, 0.4),
        "colsample_bytree": uniform(0.6, 0.4),
    }

    search = RandomizedSearchCV(
        estimator=base_estimator,
        param_distributions=param_distributions,
        n_iter=20,
        scoring="neg_root_mean_squared_error",
        cv=TimeSeriesSplit(n_splits=n_splits),
        random_state=42,
        n_jobs=1,
        refit=False,
    )
    search.fit(X_train, y_train)
    return dict(search.best_params_)


def train_xgboost(X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[XGBRegressor, Dict[str, Any]]:
    """Tune and fit an XGBoost regressor on chronologically ordered data."""
    if len(X_train) < 40:
        raise ValueError(
            "Training sample is too small for robust XGBoost tuning. "
            "Need at least 40 monthly observations after feature engineering."
        )

    n_splits = min(5, len(X_train) - 1)
    if n_splits < 2:
        raise ValueError("Not enough training rows for time-series cross-validation.")

    if OPTUNA_AVAILABLE:
        study = optuna.create_study(
            direction="minimize",
            sampler=optuna.samplers.TPESampler(seed=42),
        )
        study.optimize(
            lambda trial: _optuna_objective(trial, X_train, y_train, n_splits=n_splits),
            n_trials=20,
            show_progress_bar=False,
        )
        tuned_params = study.best_params
    else:  # pragma: no cover - fallback when optuna is unavailable
        tuned_params = _randomized_search_params(X_train, y_train, n_splits=n_splits)

    best_params = {
        "n_estimators": tuned_params.get("n_estimators", 500),
        "max_depth": tuned_params.get("max_depth", 4),
        "learning_rate": tuned_params.get("learning_rate", 0.05),
        "subsample": tuned_params.get("subsample", 0.8),
        "colsample_bytree": tuned_params.get("colsample_bytree", 0.8),
        "reg_alpha": 0.1,
        "reg_lambda": 1.0,
        "random_state": 42,
        "n_jobs": 1,
        "objective": "reg:squarederror",
        "early_stopping_rounds": 50,
    }

    X_fit, X_eval, y_fit, y_eval = _split_training_eval(X_train, y_train)
    model = XGBRegressor(**best_params)
    model.fit(X_fit, y_fit, eval_set=[(X_eval, y_eval)], verbose=False)
    return model, best_params


def evaluate_model(model: XGBRegressor, X_test: pd.DataFrame, y_test: pd.Series) -> Dict[str, float]:
    """Evaluate a fitted model on a held-out chronological test set."""
    predictions = model.predict(X_test).astype(np.float64)
    residuals = y_test.to_numpy() - predictions

    if pd.Series(predictions).nunique(dropna=True) <= 1 or y_test.nunique(dropna=True) <= 1:
        metric_ic = np.nan
    else:
        metric_ic = spearmanr(predictions, y_test.to_numpy(), nan_policy="omit").correlation
    if pd.isna(metric_ic):
        metric_ic = np.nan

    metrics = {
        "r2": float(r2_score(y_test, predictions)),
        "rmse": float(np.sqrt(mean_squared_error(y_test, predictions))),
        "mae": float(mean_absolute_error(y_test, predictions)),
        "directional_accuracy": float((np.sign(predictions) == np.sign(y_test.to_numpy())).mean()),
        "ic": float(metric_ic) if not pd.isna(metric_ic) else np.nan,
        "predictions": predictions,
        "residuals": residuals,
    }
    return metrics


def _add_signal_layer(predictions: pd.DataFrame, threshold: float = Z_SCORE_THRESHOLD) -> pd.DataFrame:
    """Create expanding-window z-score trading signals using only prior predictions."""
    signal_frame = predictions.copy().sort_index()
    prior_predictions = signal_frame["Predicted Return"].shift(1)
    expanding_mean = prior_predictions.expanding(min_periods=Z_SCORE_MIN_OBSERVATIONS).mean()
    expanding_std = prior_predictions.expanding(min_periods=Z_SCORE_MIN_OBSERVATIONS).std(ddof=0)

    z_score = (signal_frame["Predicted Return"] - expanding_mean) / expanding_std.replace(0.0, np.nan)
    signal_frame["z_score"] = z_score
    signal_numeric = pd.Series(np.nan, index=signal_frame.index, dtype="float64")
    valid_mask = signal_frame["z_score"].notna()
    signal_numeric.loc[valid_mask] = np.select(
        [
            signal_frame.loc[valid_mask, "z_score"] > threshold,
            signal_frame.loc[valid_mask, "z_score"] < -threshold,
        ],
        [1, -1],
        default=0,
    )
    signal_frame["signal_numeric"] = pd.array(signal_numeric, dtype="Int64")
    signal_frame["signal"] = signal_frame["signal_numeric"].map({1: "LONG", -1: "SHORT", 0: "NEUTRAL"})
    return signal_frame


def _safe_mean(series: pd.Series) -> float:
    cleaned = series.dropna()
    return float(cleaned.mean()) if not cleaned.empty else np.nan


def _safe_hit_rate(mask: pd.Series, success_mask: pd.Series) -> float:
    total = int(mask.sum())
    if total == 0:
        return np.nan
    return float(success_mask[mask].mean())


def _annualized_signal_sharpe(strategy_returns: pd.Series) -> float:
    cleaned = strategy_returns.dropna()
    if cleaned.empty or cleaned.std(ddof=0) == 0:
        return np.nan
    return float((cleaned.mean() / cleaned.std(ddof=0)) * np.sqrt(12.0))


def _best_worst_signal_months(predictions: pd.DataFrame) -> Tuple[str, str]:
    active = predictions[predictions["signal_numeric"] != 0].copy()
    if active.empty:
        return "N/A", "N/A"

    active["strategy_return"] = active["signal_numeric"] * active["Actual Return"]
    best_row = active.loc[active["strategy_return"].idxmax()]
    worst_row = active.loc[active["strategy_return"].idxmin()]
    best_text = f"{best_row.name.date()} | {best_row['Actual Return']:.2%}"
    worst_text = f"{worst_row.name.date()} | {worst_row['Actual Return']:.2%}"
    return best_text, worst_text


def _signal_metrics(predictions: pd.DataFrame) -> Dict[str, Any]:
    long_mask = predictions["signal_numeric"] == 1
    short_mask = predictions["signal_numeric"] == -1
    neutral_mask = predictions["signal_numeric"] == 0
    active_mask = predictions["signal_numeric"] != 0

    strategy_returns = predictions["signal_numeric"].astype("float64").fillna(0.0) * predictions["Actual Return"]
    active_direction_correct = (
        ((predictions["signal_numeric"] == 1) & (predictions["Actual Return"] > 0))
        | ((predictions["signal_numeric"] == -1) & (predictions["Actual Return"] < 0))
    )

    best_month, worst_month = _best_worst_signal_months(predictions)
    metrics = {
        "long_signals": int(long_mask.sum()),
        "short_signals": int(short_mask.sum()),
        "neutral_months": int(neutral_mask.sum()),
        "long_hit_rate": _safe_hit_rate(long_mask, predictions["Actual Return"] > 0),
        "short_hit_rate": _safe_hit_rate(short_mask, predictions["Actual Return"] < 0),
        "active_directional_accuracy": _safe_hit_rate(active_mask, active_direction_correct),
        "avg_return_long": _safe_mean(predictions.loc[long_mask, "Actual Return"]),
        "avg_return_short": _safe_mean(predictions.loc[short_mask, "Actual Return"]),
        "avg_return_neutral": _safe_mean(predictions.loc[neutral_mask, "Actual Return"]),
        "signal_sharpe": _annualized_signal_sharpe(strategy_returns),
        "best_signal_month": best_month,
        "worst_signal_month": worst_month,
    }
    return metrics


def _feature_importance(model: XGBRegressor, feature_names: Iterable[str]) -> pd.DataFrame:
    booster = model.get_booster()
    gain_scores = booster.get_score(importance_type="gain")
    importance = pd.DataFrame(
        {
            "Feature": list(feature_names),
            "Gain": [float(gain_scores.get(name, 0.0)) for name in feature_names],
        }
    )
    importance = importance.sort_values("Gain", ascending=False).reset_index(drop=True)
    return importance


def _rolling_spearman_series(actual: pd.Series, predicted: pd.Series, window: int = 12) -> pd.Series:
    paired = pd.DataFrame({"actual": actual, "predicted": predicted}).dropna()
    values: List[float] = []
    idx: List[pd.Timestamp] = []

    for end in range(len(paired)):
        if end + 1 < window:
            values.append(np.nan)
            idx.append(paired.index[end])
            continue

        subset = paired.iloc[end - window + 1 : end + 1]
        if subset["actual"].nunique(dropna=True) <= 1 or subset["predicted"].nunique(dropna=True) <= 1:
            corr = np.nan
        else:
            corr = spearmanr(subset["actual"], subset["predicted"], nan_policy="omit").correlation
        values.append(float(corr) if not pd.isna(corr) else np.nan)
        idx.append(paired.index[end])

    return pd.Series(values, index=idx, name="Rolling IC")


def _coverage_line(report: CoverageReport) -> str:
    return (
        f"{report.ticker}: {report.start.date()} to {report.end.date()} | "
        f"rows={report.rows} | features={report.feature_count}"
    )


def _macro_coverage_stats(raw: pd.DataFrame) -> Dict[str, int]:
    macro_cols = ["vix_close", "ff_mkt_rf", "ff_smb", "ff_hml"]
    macro_frame = raw[macro_cols]
    return {
        "total_months": int(len(raw)),
        "vix_imputed_months": int(raw["vix_imputed"].sum()) if "vix_imputed" in raw.columns else 0,
        "ff3_imputed_months": int(raw["ff3_imputed"].sum()) if "ff3_imputed" in raw.columns else 0,
        "remaining_macro_gap_months": int(macro_frame.isna().any(axis=1).sum()),
        "complete_macro_months": int(macro_frame.notna().all(axis=1).sum()),
    }


def _macro_gap_drop_count(feature_frame: pd.DataFrame) -> int:
    macro_base_cols = ["vix_close", "ff_mkt_rf", "ff_smb", "ff_hml"]
    macro_related_cols = macro_base_cols + [f"{column}_lag{lag}" for column in macro_base_cols for lag in (1, 2, 3)]
    non_macro_cols = [column for column in feature_frame.columns if column not in macro_related_cols]
    return int(
        (
            feature_frame[non_macro_cols].notna().all(axis=1)
            & feature_frame[macro_related_cols].isna().any(axis=1)
        ).sum()
    )


def _insufficient_history_message(ticker: str, raw_rows: int, modeled_rows: int, complete_macro_months: int) -> str:
    return (
        f"{ticker} has insufficient usable history for this feature set. "
        f"Raw monthly rows={raw_rows}, modeled rows={modeled_rows}, "
        f"complete VIX/FF3 months={complete_macro_months}. "
        "This pipeline uses indicators up to 26 months, a 3-month lag stack, "
        f"and a next-month target, so recent IPOs usually need roughly {APPROX_MIN_RAW_HISTORY_MONTHS}+ "
        f"raw months before any modeled row exists and at least {MIN_MODELED_ROWS} modeled rows to train."
    )


def run_pipeline(tickers: List[str]) -> Dict[str, Any]:
    """Run the full download, feature engineering, training, evaluation, and comparison pipeline."""
    summary_rows: List[Dict[str, Any]] = []
    ticker_results: Dict[str, Any] = {}
    coverage_reports: List[CoverageReport] = []
    errors: List[Dict[str, str]] = []
    processed_tickers: List[str] = []

    for ticker in tickers:
        ticker = ticker.strip().upper()
        if not ticker:
            continue

        print(f"\nProcessing {ticker}...")
        try:
            raw = download_data(ticker, START_DATE_DEFAULT)
            macro_stats = _macro_coverage_stats(raw)

            if macro_stats["total_months"] == 0 or macro_stats["complete_macro_months"] == 0:
                raise ValueError(
                    f"{ticker} has no months with complete VIX and FF3 coverage after bounded backward-looking imputation. "
                    "The pipeline never uses future macro values."
                )

            feature_frame = _build_feature_frame(raw)
            macro_gap_only_drop_rows = _macro_gap_drop_count(feature_frame)
            modeled = feature_frame.dropna().sort_index()

            if modeled.empty:
                raise ValueError(
                    _insufficient_history_message(
                        ticker=ticker,
                        raw_rows=len(raw),
                        modeled_rows=0,
                        complete_macro_months=macro_stats["complete_macro_months"],
                    )
                )

            X = modeled.drop(columns=[TARGET_COLUMN])
            y = modeled[TARGET_COLUMN]

            if len(modeled) < MIN_MODELED_ROWS:
                raise ValueError(
                    _insufficient_history_message(
                        ticker=ticker,
                        raw_rows=len(raw),
                        modeled_rows=len(modeled),
                        complete_macro_months=macro_stats["complete_macro_months"],
                    )
                )

            split_idx = max(1, int(len(modeled) * 0.80))
            if split_idx >= len(modeled):
                raise ValueError("Chronological split failed because the test window is empty.")

            X_train = X.iloc[:split_idx]
            X_test = X.iloc[split_idx:]
            y_train = y.iloc[:split_idx]
            y_test = y.iloc[split_idx:]
            split_date = X_test.index.min()

            if X_test.empty:
                raise ValueError("Test set is empty after chronological split.")

            model, best_params = train_xgboost(X_train, y_train)
            metrics = evaluate_model(model, X_test, y_test)
            importance = _feature_importance(model, X.columns)

            predictions = pd.DataFrame(
                {
                    "Date": y_test.index,
                    "Actual Return": y_test.to_numpy(),
                    "Predicted Return": metrics["predictions"],
                }
            ).set_index("Date")
            predictions["Residual"] = predictions["Actual Return"] - predictions["Predicted Return"]
            predictions["Cumulative Actual"] = (1.0 + predictions["Actual Return"]).cumprod() - 1.0
            predictions["Cumulative Predicted"] = (1.0 + predictions["Predicted Return"]).cumprod() - 1.0
            predictions = _add_signal_layer(predictions, threshold=Z_SCORE_THRESHOLD)
            signal_metrics = _signal_metrics(predictions)
            rolling_ic = _rolling_spearman_series(
                predictions["Actual Return"],
                predictions["Predicted Return"],
                window=12,
            )

            top_features = importance.head(3)["Feature"].tolist()
            top_feature = top_features[0] if top_features else "N/A"
            coverage = CoverageReport(
                ticker=ticker,
                start=modeled.index.min(),
                end=modeled.index.max(),
                rows=len(modeled),
                feature_count=X.shape[1],
            )
            coverage_reports.append(coverage)
            print(f"Coverage report | {_coverage_line(coverage)}")
            print(
                "Macro coverage report | "
                f"{ticker}: total_months_in_sample={macro_stats['total_months']} | "
                f"vix_imputed_months={macro_stats['vix_imputed_months']} | "
                f"ff3_imputed_months={macro_stats['ff3_imputed_months']} | "
                f"final_modeled_rows={len(modeled)} | "
                f"rows_dropped_solely_due_to_macro_gaps={macro_gap_only_drop_rows} | "
                f"zero_macro_gap_drops_confirmed={'YES' if macro_gap_only_drop_rows == 0 else 'NO'}"
            )
            signal_sharpe_text = (
                f"{signal_metrics['signal_sharpe']:.4f}" if not pd.isna(signal_metrics["signal_sharpe"]) else "nan"
            )
            print(
                f"Signal summary | {ticker}: LONG={signal_metrics['long_signals']} | "
                f"SHORT={signal_metrics['short_signals']} | Signal Sharpe={signal_sharpe_text}"
            )

            ticker_results[ticker] = {
                "raw": raw,
                "modeled": modeled,
                "X_train": X_train,
                "X_test": X_test,
                "y_train": y_train,
                "y_test": y_test,
                "model": model,
                "best_params": best_params,
                "metrics": metrics,
                "signal_metrics": signal_metrics,
                "feature_importance": importance,
                "predictions": predictions,
                "rolling_ic": rolling_ic,
                "sample_period": f"{modeled.index.min().date()} - {modeled.index.max().date()}",
                "split_date": split_date,
                "macro_stats": macro_stats,
                "macro_gap_only_drop_rows": macro_gap_only_drop_rows,
                "top_feature": top_feature,
            }
            processed_tickers.append(ticker)

            summary_rows.append(
                {
                    "Ticker": ticker,
                    "Sample Period": f"{modeled.index.min().date()} - {modeled.index.max().date()}",
                    "# Obs (Train)": len(X_train),
                    "# Obs (Test)": len(X_test),
                    "Out-of-sample R2": metrics["r2"],
                    "RMSE": metrics["rmse"],
                    "Directional Accuracy": metrics["directional_accuracy"],
                    "Information Coefficient (IC)": metrics["ic"],
                    "LONG Signals": signal_metrics["long_signals"],
                    "SHORT Signals": signal_metrics["short_signals"],
                    "LONG Hit Rate": signal_metrics["long_hit_rate"],
                    "SHORT Hit Rate": signal_metrics["short_hit_rate"],
                    "Signal Sharpe": signal_metrics["signal_sharpe"],
                    "Top Feature": top_feature,
                }
            )

        except Exception as exc:
            error_message = str(exc)
            print(f"Failed for {ticker}: {error_message}")
            errors.append({"Ticker": ticker, "Error": error_message})

    summary = pd.DataFrame(summary_rows)
    if not summary.empty:
        summary = summary.sort_values("Signal Sharpe", ascending=False, na_position="last").reset_index(drop=True)

    signal_log = pd.DataFrame()
    if ticker_results:
        combined_rows = []
        for ticker in processed_tickers:
            ticker_predictions = ticker_results[ticker]["predictions"].copy()
            ticker_predictions.insert(0, "Ticker", ticker)
            combined_rows.append(ticker_predictions.reset_index(names="Date"))
        signal_log = pd.concat(combined_rows, ignore_index=True).sort_values(["Ticker", "Date"]).reset_index(drop=True)

    return {
        "summary": summary,
        "tickers": ticker_results,
        "order": processed_tickers,
        "signal_log": signal_log,
        "coverage_reports": coverage_reports,
        "errors": errors,
    }


def _autofit_columns(ws: Any) -> None:
    for column_idx, column_cells in enumerate(ws.iter_cols(1, ws.max_column), start=1):
        values = [str(cell.value) if cell.value is not None else "" for cell in column_cells]
        max_length = max(len(value) for value in values) if values else 0
        ws.column_dimensions[get_column_letter(column_idx)].width = min(max_length + 2, 42)


def _header_fill() -> PatternFill:
    return PatternFill("solid", fgColor="D9EAF7")


def _alt_row_fill() -> PatternFill:
    return PatternFill("solid", fgColor="F3F3F3")


def _green_fill() -> PatternFill:
    return PatternFill("solid", fgColor="C6EFCE")


def _yellow_fill() -> PatternFill:
    return PatternFill("solid", fgColor="FFEB9C")


def _red_fill() -> PatternFill:
    return PatternFill("solid", fgColor="F4CCCC")


def _signal_fill(signal: str) -> PatternFill | None:
    if signal == "LONG":
        return PatternFill("solid", fgColor="C6EFCE")
    if signal == "SHORT":
        return PatternFill("solid", fgColor="C00000")
    return None


def _style_table_header(ws: Any, row: int, start_col: int, end_col: int, thick_bottom: bool = False) -> None:
    border = Border(bottom=Side(style="thick")) if thick_bottom else Border()
    for col in range(start_col, end_col + 1):
        cell = ws.cell(row=row, column=col)
        cell.font = Font(bold=True)
        cell.fill = _header_fill()
        cell.border = border
        cell.alignment = Alignment(horizontal="center")


def _apply_signal_styles(ws: Any, signal_col: int, start_row: int, end_row: int) -> None:
    for row in range(start_row, end_row + 1):
        cell = ws.cell(row=row, column=signal_col)
        signal_value = cell.value
        fill = _signal_fill(signal_value)
        if fill is not None:
            cell.fill = fill
            cell.font = Font(color="000000" if signal_value == "LONG" else "FFFFFF", bold=True)
        else:
            cell.font = Font(color="808080")


def _format_percent_columns(ws: Any, header_row: int, start_row: int, end_row: int, header_names: Iterable[str]) -> None:
    header_map = {ws.cell(row=header_row, column=col).value: col for col in range(1, ws.max_column + 1)}
    for header_name in header_names:
        col = header_map.get(header_name)
        if col is None:
            continue
        for row in range(start_row, end_row + 1):
            ws.cell(row=row, column=col).number_format = "0.00%"


def _format_decimal_columns(ws: Any, header_row: int, start_row: int, end_row: int, formats: Dict[str, str]) -> None:
    header_map = {ws.cell(row=header_row, column=col).value: col for col in range(1, ws.max_column + 1)}
    for header_name, fmt in formats.items():
        col = header_map.get(header_name)
        if col is None:
            continue
        for row in range(start_row, end_row + 1):
            ws.cell(row=row, column=col).number_format = fmt


def _format_date_column(ws: Any, header_row: int, start_row: int, end_row: int, header_name: str) -> None:
    header_map = {ws.cell(row=header_row, column=col).value: col for col in range(1, ws.max_column + 1)}
    col = header_map.get(header_name)
    if col is None:
        return
    for row in range(start_row, end_row + 1):
        ws.cell(row=row, column=col).number_format = "yyyy-mm-dd"


def _prepare_signal_log_frame(results_dict: Dict[str, Any]) -> pd.DataFrame:
    signal_log = results_dict["signal_log"].copy()
    if signal_log.empty:
        return signal_log

    columns = [
        "Ticker",
        "Date",
        "Actual Return",
        "Predicted Return",
        "z_score",
        "signal",
        "signal_numeric",
        "Cumulative Actual",
        "Cumulative Predicted",
    ]
    signal_log = signal_log[columns].rename(
        columns={
            "z_score": "Z-Score",
            "signal": "Signal",
            "signal_numeric": "Signal Numeric",
        }
    )
    return signal_log.astype(object).where(pd.notna(signal_log), None)


def _add_dashboard_sheet(workbook: Workbook, results_dict: Dict[str, Any]) -> None:
    ws = workbook.create_sheet(title="📊 Dashboard")
    dashboard = results_dict["summary"].copy()
    dashboard = dashboard.rename(
        columns={
            "Out-of-sample R2": "OOS R²",
            "Directional Accuracy": "Directional Acc.",
            "Information Coefficient (IC)": "IC (Spearman)",
        }
    )
    headers = [
        "Ticker",
        "Sample Period",
        "# Obs (Train)",
        "# Obs (Test)",
        "OOS R²",
        "RMSE",
        "Directional Acc.",
        "IC (Spearman)",
        "LONG Signals",
        "SHORT Signals",
        "LONG Hit Rate",
        "SHORT Hit Rate",
        "Signal Sharpe",
        "Top Feature",
    ]
    if dashboard.empty:
        dashboard = pd.DataFrame(columns=headers)

    title = f"XGBoost Signal Dashboard — Generated {datetime.now().date().isoformat()}"
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=len(headers))
    ws["A1"] = title
    ws["A1"].font = Font(size=16, bold=True)
    ws["A1"].alignment = Alignment(horizontal="center")

    for col, header in enumerate(headers, start=1):
        ws.cell(row=3, column=col, value=header)
    _style_table_header(ws, row=3, start_col=1, end_col=len(headers), thick_bottom=True)

    for row_num, row in enumerate(dashboard[headers].itertuples(index=False, name=None), start=4):
        for col_num, value in enumerate(row, start=1):
            ws.cell(row=row_num, column=col_num, value=value)

        if row_num % 2 == 0:
            for col_num in range(1, len(headers) + 1):
                ws.cell(row=row_num, column=col_num).fill = _alt_row_fill()
        ws.cell(row=row_num, column=1).font = Font(bold=True)

    data_start = 4
    data_end = max(data_start, ws.max_row)
    ws.freeze_panes = "A4"

    ws.conditional_formatting.add(
        f"E{data_start}:E{data_end}",
        CellIsRule(operator="greaterThan", formula=["0.05"], fill=_green_fill()),
    )
    ws.conditional_formatting.add(
        f"E{data_start}:E{data_end}",
        CellIsRule(operator="between", formula=["0", "0.05"], fill=_yellow_fill()),
    )
    ws.conditional_formatting.add(
        f"E{data_start}:E{data_end}",
        CellIsRule(operator="lessThanOrEqual", formula=["0"], fill=_red_fill()),
    )

    ws.conditional_formatting.add(
        f"K{data_start}:K{data_end}",
        CellIsRule(operator="greaterThan", formula=["0.55"], fill=_green_fill()),
    )
    ws.conditional_formatting.add(
        f"K{data_start}:K{data_end}",
        CellIsRule(operator="between", formula=["0.45", "0.55"], fill=_yellow_fill()),
    )
    ws.conditional_formatting.add(
        f"K{data_start}:K{data_end}",
        CellIsRule(operator="lessThan", formula=["0.45"], fill=_red_fill()),
    )

    ws.conditional_formatting.add(
        f"M{data_start}:M{data_end}",
        CellIsRule(operator="greaterThan", formula=["0.5"], fill=_green_fill()),
    )
    ws.conditional_formatting.add(
        f"M{data_start}:M{data_end}",
        CellIsRule(operator="between", formula=["0", "0.5"], fill=_yellow_fill()),
    )
    ws.conditional_formatting.add(
        f"M{data_start}:M{data_end}",
        CellIsRule(operator="lessThan", formula=["0"], fill=_red_fill()),
    )

    _format_percent_columns(ws, 3, data_start, data_end, ["Directional Acc.", "LONG Hit Rate", "SHORT Hit Rate"])
    _format_decimal_columns(
        ws,
        3,
        data_start,
        data_end,
        {
            "OOS R²": "0.0000",
            "RMSE": "0.0000",
            "IC (Spearman)": "0.0000",
            "Signal Sharpe": "0.00",
        },
    )
    _autofit_columns(ws)


def _add_signal_log_sheet(workbook: Workbook, signal_log: pd.DataFrame) -> None:
    ws = workbook.create_sheet(title="📋 Signal Log")
    if signal_log.empty:
        ws["A1"] = "No successful ticker runs."
        return

    for row in dataframe_to_rows(signal_log, index=False, header=True):
        ws.append(row)
    _style_table_header(ws, row=1, start_col=1, end_col=signal_log.shape[1])
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = f"A1:I{ws.max_row}"
    _format_percent_columns(
        ws,
        1,
        2,
        ws.max_row,
        ["Actual Return", "Predicted Return", "Cumulative Actual", "Cumulative Predicted"],
    )
    _format_decimal_columns(ws, 1, 2, ws.max_row, {"Z-Score": "0.00"})
    _format_date_column(ws, 1, 2, ws.max_row, "Date")
    _apply_signal_styles(ws, signal_col=6, start_row=2, end_row=ws.max_row)
    _autofit_columns(ws)


def _write_detail_section(ws: Any, start_row: int, title: str) -> None:
    ws.cell(row=start_row, column=1, value=title)
    ws.cell(row=start_row, column=1).font = Font(bold=True, size=12)


def _add_cumulative_chart(ws: Any, ticker: str, table_header_row: int, data_start_row: int, data_end_row: int) -> None:
    if data_end_row < data_start_row:
        return

    chart = LineChart()
    chart.title = f"{ticker} — Cumulative Returns: Actual vs Predicted (Test Set)"
    chart.y_axis.title = "Cumulative Return"
    chart.x_axis.title = "Date"
    chart.height = 7
    chart.width = 14

    data = Reference(ws, min_col=8, min_row=table_header_row, max_col=9, max_row=data_end_row)
    dates = Reference(ws, min_col=2, min_row=data_start_row, max_row=data_end_row)
    chart.add_data(data, titles_from_data=True)
    chart.set_categories(dates)

    if len(chart.series) >= 1:
        chart.series[0].graphicalProperties.line.solidFill = "4F81BD"
        chart.series[0].graphicalProperties.line.width = 20000
    if len(chart.series) >= 2:
        chart.series[1].graphicalProperties.line.solidFill = "F79646"
        chart.series[1].graphicalProperties.line.dashStyle = "sysDot"
        chart.series[1].graphicalProperties.line.width = 20000

    ws.add_chart(chart, "H2")


def _add_detail_sheet(workbook: Workbook, ticker: str, payload: Dict[str, Any]) -> None:
    ws = workbook.create_sheet(title=ticker[:31])
    metrics = payload["metrics"]
    signal_metrics = payload["signal_metrics"]
    macro_stats = payload["macro_stats"]
    predictions = payload["predictions"].copy().reset_index(names="Date")
    predictions.insert(0, "Ticker", ticker)

    _write_detail_section(ws, 1, "Section A — Model Performance")

    core_metrics = [
        ("Ticker", ticker),
        ("Sample Start", payload["modeled"].index.min().date().isoformat()),
        ("Sample End", payload["modeled"].index.max().date().isoformat()),
        ("Train Obs", len(payload["X_train"])),
        ("Test Obs", len(payload["X_test"])),
        ("OOS R²", metrics["r2"]),
        ("RMSE", metrics["rmse"]),
        ("MAE", metrics["mae"]),
        ("Directional Accuracy", metrics["directional_accuracy"]),
        ("IC (Spearman)", metrics["ic"]),
        ("VIX imputed months", macro_stats["vix_imputed_months"]),
        ("FF3 imputed months", macro_stats["ff3_imputed_months"]),
    ]
    for row_offset, (label, value) in enumerate(core_metrics, start=2):
        ws.cell(row=row_offset, column=1, value=label).font = Font(bold=True)
        ws.cell(row=row_offset, column=2, value=value)

    ws["D2"] = "Hyperparameter"
    ws["E2"] = "Value"
    ws["D2"].font = Font(bold=True)
    ws["E2"].font = Font(bold=True)
    for row_offset, (param, value) in enumerate(payload["best_params"].items(), start=3):
        ws.cell(row=row_offset, column=4, value=param)
        ws.cell(row=row_offset, column=5, value=value)

    _write_detail_section(ws, 14, "Section B — Signal Summary")
    signal_summary = [
        ("Total LONG signals", signal_metrics["long_signals"]),
        ("Total SHORT signals", signal_metrics["short_signals"]),
        ("Total NEUTRAL months", signal_metrics["neutral_months"]),
        ("LONG hit rate", signal_metrics["long_hit_rate"]),
        ("SHORT hit rate", signal_metrics["short_hit_rate"]),
        ("Avg return: LONG months", signal_metrics["avg_return_long"]),
        ("Avg return: SHORT months", signal_metrics["avg_return_short"]),
        ("Avg return: NEUTRAL months", signal_metrics["avg_return_neutral"]),
        ("Signal Sharpe ratio", signal_metrics["signal_sharpe"]),
        ("Best signal month", signal_metrics["best_signal_month"]),
        ("Worst signal month", signal_metrics["worst_signal_month"]),
    ]
    for row_offset, (label, value) in enumerate(signal_summary, start=15):
        ws.cell(row=row_offset, column=1, value=label).font = Font(bold=True)
        ws.cell(row=row_offset, column=2, value=value)

    _write_detail_section(ws, 26, "Section C — Predictions Table")
    detail_table = predictions[
        [
            "Ticker",
            "Date",
            "Actual Return",
            "Predicted Return",
            "z_score",
            "signal",
            "signal_numeric",
            "Cumulative Actual",
            "Cumulative Predicted",
        ]
    ].rename(
        columns={
            "z_score": "Z-Score",
            "signal": "Signal",
            "signal_numeric": "Signal Numeric",
        }
    )
    detail_table = detail_table.astype(object).where(pd.notna(detail_table), None)

    table_header_row = 27
    for col_num, header in enumerate(detail_table.columns, start=1):
        ws.cell(row=table_header_row, column=col_num, value=header)
    _style_table_header(ws, row=table_header_row, start_col=1, end_col=detail_table.shape[1])

    for row_num, row in enumerate(detail_table.itertuples(index=False, name=None), start=28):
        for col_num, value in enumerate(row, start=1):
            ws.cell(row=row_num, column=col_num, value=value)

    data_end_row = ws.max_row
    _format_percent_columns(
        ws,
        table_header_row,
        28,
        data_end_row,
        ["Actual Return", "Predicted Return", "Cumulative Actual", "Cumulative Predicted"],
    )
    _format_decimal_columns(ws, table_header_row, 28, data_end_row, {"Z-Score": "0.00"})
    _format_date_column(ws, table_header_row, 28, data_end_row, "Date")
    _apply_signal_styles(ws, signal_col=6, start_row=28, end_row=data_end_row)
    ws.freeze_panes = "A28"
    _add_cumulative_chart(ws, ticker, table_header_row, 28, data_end_row)

    for percent_cell in ["B8", "B9", "B10", "B18", "B19", "B20", "B21", "B22"]:
        ws[percent_cell].number_format = "0.00%"
    for decimal_cell in ["B7", "B11"]:
        ws[decimal_cell].number_format = "0.0000"
    ws["B23"].number_format = "0.00"
    _autofit_columns(ws)


def export_to_excel(results_dict: Dict[str, Any]) -> str:
    """Export the signal-oriented dashboard, signal log, and per-ticker detail sheets."""
    workbook = Workbook()
    workbook.remove(workbook.active)

    _add_dashboard_sheet(workbook, results_dict)
    _add_signal_log_sheet(workbook, _prepare_signal_log_frame(results_dict))

    for ticker in results_dict["order"]:
        _add_detail_sheet(workbook, ticker, results_dict["tickers"][ticker])

    workbook.save(PREDICTION_FILE)
    print(f"\nExcel workbook saved to: {PREDICTION_FILE}")
    return PREDICTION_FILE


if __name__ == "__main__":
    # Z-score threshold = 1.5 (conservative: only trade top/bottom ~7% of signals)
    # Increase to 2.0 for even fewer, higher-conviction trades
    # Decrease to 1.0 for more frequent but noisier signals
    TICKERS = [
        "NVDA",   # AI infrastructure dominance
        "MSFT",   # Azure + Copilot AI monetization
        "META",   # Ad recovery + Llama AI buildout
        "PLTR",   # Government + enterprise AI expansion
        "TSLA",   # High volatility = rich signal environment
        "AMZN",   # AWS + logistics margin expansion
        "AAPL",   # Services revenue scaling
    ]
    results = run_pipeline(TICKERS)
    export_to_excel(results)
