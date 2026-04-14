#!/usr/bin/env python
"""
Fama-French 3-factor regression pipeline.

Usage:
    python ff3_model.py AAPL
    python ff3_model.py AAPL output.xlsx
"""

from __future__ import annotations

import argparse

import sys
from dataclasses import dataclass, field
from io import BytesIO, StringIO
from pathlib import Path
from typing import Dict, List
from zipfile import ZipFile

import pandas as pd
import requests
import statsmodels.api as sm
import yfinance as yf
from openpyxl import load_workbook
from openpyxl.styles import Font, PatternFill
from openpyxl.utils import get_column_letter
from pandas.tseries.offsets import MonthEnd
from statsmodels.stats.outliers_influence import variance_inflation_factor


FF3_URL = (
    "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/"
    "F-F_Research_Data_Factors_CSV.zip"
)
FF3_COLUMNS = ["Mkt-RF", "SMB", "HML", "RF"]
MIN_OBSERVATIONS = 24
DEBUG_MODE = False
MAX_EXCEL_SHEET_NAME = 31
REQUEST_HEADERS = {
    "User-Agent": "Mozilla/5.0 (compatible; FF3Model/1.0; +https://pandas.pydata.org/)"
}


@dataclass
class AuditReport:
    """Simple container for audit findings."""

    agent_name: str
    issues: List[str] = field(default_factory=list)
    warnings: List[str] = field(default_factory=list)
    fixes_applied: List[str] = field(default_factory=list)

    @property
    def passed(self) -> bool:
        return not self.issues


def debug_print_df(name: str, df: pd.DataFrame, rows: int = 5) -> None:
    """Print consistent debug information for a DataFrame."""
    if not DEBUG_MODE:
        return
    print(f"\n[DEBUG] {name}")
    print(f"[DEBUG] Shape: {df.shape}")
    print(f"[DEBUG] Columns: {list(df.columns)}")
    if df.empty:
        print("[DEBUG] DataFrame is empty.")
    else:
        print(df.head(rows))


def print_section(title: str) -> None:
    """Print a clean console section header."""
    rule = "=" * 54
    print(f"\n{rule}\n{title}\n{rule}")


def _safe_sheet_name(name: str) -> str:
    """Return an Excel-safe sheet name."""
    invalid = '[]:*?/\\'
    cleaned = "".join("_" if ch in invalid else ch for ch in name)
    return cleaned[:MAX_EXCEL_SHEET_NAME]


def validate_ticker(raw_ticker: str) -> str:
    """Normalize and validate a ticker symbol."""
    ticker = raw_ticker.strip().upper()
    if not ticker:
        raise ValueError("Ticker cannot be empty.")
    if any(char.isspace() for char in ticker):
        raise ValueError("Ticker must not contain spaces.")
    return ticker


def _normalize_yfinance_columns(data: pd.DataFrame, ticker: str) -> pd.DataFrame:
    """Flatten yfinance columns when they arrive as a MultiIndex."""
    if not isinstance(data.columns, pd.MultiIndex):
        data.columns.name = None
        return data

    if ticker in data.columns.get_level_values(-1):
        normalized = data.xs(ticker, axis=1, level=-1)
        if isinstance(normalized, pd.Series):
            normalized = normalized.to_frame()
        normalized.columns.name = None
        return normalized

    if ticker in data.columns.get_level_values(0):
        normalized = data.xs(ticker, axis=1, level=0)
        if isinstance(normalized, pd.Series):
            normalized = normalized.to_frame()
        normalized.columns.name = None
        return normalized

    flattened = data.copy()
    flattened.columns = [
        "_".join(str(part) for part in col if str(part) != "")
        for col in flattened.columns.to_flat_index()
    ]
    flattened.columns.name = None
    return flattened


def _find_price_column(columns: pd.Index) -> str:
    """Find the best available price column, preferring adjusted close."""
    normalized_map = {str(col).strip().lower(): col for col in columns}

    exact_preferences = ["adj close", "adj_close", "close"]
    for candidate in exact_preferences:
        if candidate in normalized_map:
            return normalized_map[candidate]

    partial_preferences = ["adj close", "adj_close", "close"]
    for candidate in partial_preferences:
        for col in columns:
            if candidate in str(col).strip().lower():
                return col

    raise ValueError("Neither 'Adj Close' nor 'Close' is available in stock data.")


def fetch_stock_data(ticker: str) -> pd.DataFrame:
    """Download daily stock data from yfinance."""
    print(f"[INFO] Downloading daily price data for {ticker}...")
    data = yf.download(
        ticker,
        period="max",
        interval="1d",
        auto_adjust=False,
        progress=False,
        threads=False,
    )

    if data.empty:
        raise ValueError(
            f"No price data returned for ticker '{ticker}'. "
            "Please check that the ticker is valid and has trading history."
        )

    data = _normalize_yfinance_columns(data, ticker)
    data = data.sort_index()
    data.index = pd.to_datetime(data.index).tz_localize(None)
    data = data[~data.index.duplicated(keep="last")]
    debug_print_df("Raw Daily Stock Data", data)
    return data


def prepare_stock_monthly_returns(stock_df: pd.DataFrame) -> pd.DataFrame:
    """Resample daily prices to month-end and compute monthly returns."""
    print("[INFO] Converting daily prices to month-end returns...")

    price_column = _find_price_column(stock_df.columns)
    if not stock_df[price_column].notna().any():
        raise ValueError(f"Selected price column '{price_column}' contains no usable data.")

    monthly_prices = stock_df[[price_column]].copy()
    monthly_prices = monthly_prices.rename(columns={price_column: "Price"})
    monthly_prices = monthly_prices.resample("ME").last()
    monthly_prices.index = monthly_prices.index.to_period("M").to_timestamp("M")

    # Keep missing months until after pct_change so we do not accidentally
    # compute a multi-month return across a data gap.
    monthly_prices["stock_return"] = monthly_prices["Price"].pct_change(fill_method=None)
    monthly_prices = monthly_prices.dropna(subset=["Price", "stock_return"])

    if monthly_prices.empty:
        raise ValueError("Monthly stock return series is empty after resampling.")

    debug_print_df("Monthly Stock Returns", monthly_prices)
    return monthly_prices


def _extract_monthly_ff3_table(raw_text: str) -> pd.DataFrame:
    """Extract only the monthly factor table from the Ken French data file."""
    lines = raw_text.splitlines()

    header_idx = None
    for idx, line in enumerate(lines):
        if all(col in line for col in FF3_COLUMNS):
            header_idx = idx
            break

    if header_idx is None:
        raise ValueError("Could not locate the Fama-French monthly table header.")

    table_lines = [lines[header_idx].strip()]
    for line in lines[header_idx + 1 :]:
        stripped = line.strip()
        if not stripped:
            break

        first_value = stripped.split(",")[0].strip()
        if len(first_value) != 6 or not first_value.isdigit():
            break

        table_lines.append(stripped)

    if len(table_lines) <= 1:
        raise ValueError("Monthly Fama-French table was found, but it contains no rows.")

    csv_buffer = StringIO("\n".join(table_lines))
    ff_df = pd.read_csv(csv_buffer)

    date_column = ff_df.columns[0]
    ff_df = ff_df.rename(columns={date_column: "Date"})
    return ff_df


def fetch_fama_french_factors() -> pd.DataFrame:
    """Download and parse the Ken French monthly 3-factor dataset."""
    print("[INFO] Downloading Fama-French monthly factors...")
    try:
        response = requests.get(FF3_URL, headers=REQUEST_HEADERS, timeout=60)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise ValueError(f"Unable to download Fama-French factor data: {exc}") from exc

    with ZipFile(BytesIO(response.content)) as zf:
        members = zf.namelist()
        if not members:
            raise ValueError("Ken French ZIP file is empty.")

        target_name = members[0]
        raw_bytes = zf.read(target_name)

    try:
        raw_text = raw_bytes.decode("utf-8")
    except UnicodeDecodeError:
        raw_text = raw_bytes.decode("latin-1")

    ff_df = _extract_monthly_ff3_table(raw_text)
    debug_print_df("Raw Fama-French Monthly Table", ff_df)
    return ff_df


def prepare_fama_french_data(ff_df: pd.DataFrame) -> pd.DataFrame:
    """Clean Fama-French data and convert factors to decimal monthly returns."""
    print("[INFO] Cleaning Fama-French monthly factor data...")

    missing_columns = [col for col in FF3_COLUMNS if col not in ff_df.columns]
    if missing_columns:
        raise ValueError(f"Fama-French data is missing required columns: {missing_columns}")

    cleaned = ff_df[["Date"] + FF3_COLUMNS].copy()
    cleaned["Date"] = pd.to_datetime(cleaned["Date"].astype(str), format="%Y%m") + MonthEnd(0)

    for col in FF3_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cleaned = cleaned.dropna()
    cleaned = cleaned.drop_duplicates(subset=["Date"], keep="last")
    cleaned[FF3_COLUMNS] = cleaned[FF3_COLUMNS] / 100.0
    cleaned = cleaned.set_index("Date").sort_index()
    cleaned.index = cleaned.index.to_period("M").to_timestamp("M")

    if cleaned.empty:
        raise ValueError("Fama-French factor data is empty after cleaning.")

    debug_print_df("Cleaned Fama-French Factors", cleaned)
    return cleaned


def align_monthly_data(stock_returns: pd.DataFrame, ff_factors: pd.DataFrame) -> pd.DataFrame:
    """Align stock returns with factor data using an inner join on month-end dates."""
    print("[INFO] Aligning stock and factor data...")
    stock_clean = stock_returns.copy()
    factor_clean = ff_factors.copy()
    stock_clean.index = pd.to_datetime(stock_clean.index).to_period("M").to_timestamp("M")
    factor_clean.index = pd.to_datetime(factor_clean.index).to_period("M").to_timestamp("M")
    stock_clean = stock_clean[~stock_clean.index.duplicated(keep="last")]
    factor_clean = factor_clean[~factor_clean.index.duplicated(keep="last")]

    merged = stock_clean.join(factor_clean, how="inner")
    merged = merged.dropna()

    if merged.empty:
        raise ValueError("Merged dataset is empty after inner join and dropping missing values.")

    if len(merged) < MIN_OBSERVATIONS:
        raise ValueError(
            f"Only {len(merged)} monthly observations available after merging. "
            f"At least {MIN_OBSERVATIONS} are required for regression."
        )

    debug_print_df("Merged Monthly Data", merged)
    return merged


def compute_excess_returns(merged_df: pd.DataFrame) -> pd.DataFrame:
    """Compute stock excess returns over the monthly risk-free rate."""
    print("[INFO] Computing excess returns...")
    result = merged_df.copy()
    result["excess_return"] = result["stock_return"] - result["RF"]
    result = result.dropna()

    if result.empty:
        raise ValueError("Dataset is empty after computing excess returns.")

    debug_print_df("Regression Dataset", result)
    return result


def fit_ff3_regression(regression_df: pd.DataFrame):
    """Fit the OLS regression of excess returns on the Fama-French 3 factors."""
    print("[INFO] Fitting Fama-French 3-factor regression...")
    y = regression_df["excess_return"]
    x = regression_df[["Mkt-RF", "SMB", "HML"]]
    x = sm.add_constant(x)

    model = sm.OLS(y, x, missing="drop").fit()
    print("[INFO] Regression model fitted.")
    return model


def _classify_market_beta(beta: float) -> str:
    """Classify the market beta profile."""
    if beta > 1:
        return "high beta"
    if beta < 1:
        return "low beta"
    return "market-like beta"


def _classify_smb(beta: float) -> str:
    """Classify the size tilt from the SMB loading."""
    if beta > 0:
        return "small-cap tilt"
    if beta < 0:
        return "large-cap tilt"
    return "neutral size tilt"


def _classify_hml(beta: float) -> str:
    """Classify the value-growth tilt from the HML loading."""
    if beta > 0:
        return "value tilt"
    if beta < 0:
        return "growth tilt"
    return "neutral value-growth tilt"


def compute_performance_metrics(regression_df: pd.DataFrame) -> Dict[str, float]:
    """Compute summary return and risk metrics."""
    average_monthly_return = regression_df["stock_return"].mean()
    monthly_volatility = regression_df["stock_return"].std()
    average_rf = regression_df["RF"].mean()
    average_excess_return = regression_df["excess_return"].mean()
    sharpe_ratio = (
        average_excess_return / monthly_volatility if monthly_volatility and pd.notna(monthly_volatility) else float("nan")
    )
    return {
        "Average Monthly Return": average_monthly_return,
        "Monthly Volatility": monthly_volatility,
        "Average Risk-Free Rate": average_rf,
        "Sharpe Ratio": sharpe_ratio,
    }


def print_pre_regression_summary(regression_df: pd.DataFrame, model) -> None:
    """Print performance and factor-tilt summary before the full regression output."""
    print_section("Return And Factor Summary")
    metrics = compute_performance_metrics(regression_df)

    market_beta = model.params.get("Mkt-RF", float("nan"))
    smb_beta = model.params.get("SMB", float("nan"))
    hml_beta = model.params.get("HML", float("nan"))

    print(f"{'Average Monthly Return':<24}: {metrics['Average Monthly Return']:.6f}")
    print(f"{'Monthly Volatility':<24}: {metrics['Monthly Volatility']:.6f}")
    print(f"{'Average Risk-Free Rate':<24}: {metrics['Average Risk-Free Rate']:.6f}")
    print(f"{'Sharpe Ratio':<24}: {metrics['Sharpe Ratio']:.6f}")
    print("")
    print(f"{'Market Beta':<24}: {market_beta:.6f} ({_classify_market_beta(market_beta)})")
    print(f"{'SMB Loading':<24}: {smb_beta:.6f} ({_classify_smb(smb_beta)})")
    print(f"{'HML Loading':<24}: {hml_beta:.6f} ({_classify_hml(hml_beta)})")


def print_full_regression_output(model) -> None:
    """Print the full statsmodels regression summary."""
    print_section("Regression Output")
    print(model.summary())


def extract_regression_results(model) -> pd.DataFrame:
    """Extract key metrics from the fitted regression model."""
    print("[INFO] Extracting regression statistics...")
    summary_df = pd.DataFrame(
        {
            "Metric": [
                "Alpha",
                "Beta (Market)",
                "Beta (SMB)",
                "Beta (HML)",
                "p-value (Alpha)",
                "p-value (Market)",
                "p-value (SMB)",
                "p-value (HML)",
                "R-squared",
                "Adjusted R-squared",
                "Observations",
            ],
            "Value": [
                model.params.get("const"),
                model.params.get("Mkt-RF"),
                model.params.get("SMB"),
                model.params.get("HML"),
                model.pvalues.get("const"),
                model.pvalues.get("Mkt-RF"),
                model.pvalues.get("SMB"),
                model.pvalues.get("HML"),
                model.rsquared,
                model.rsquared_adj,
                int(model.nobs),
            ],
        }
    )
    debug_print_df("Regression Summary Table", summary_df)
    return summary_df


def print_key_results(summary_df: pd.DataFrame) -> None:
    """Print a clean summary of the extracted regression results."""
    print_section("Key Regression Results")
    for _, row in summary_df.iterrows():
        metric = row["Metric"]
        value = row["Value"]
        if metric == "Observations":
            print(f"{metric:<22}: {int(value)}")
        else:
            print(f"{metric:<22}: {value:.6f}")


def _format_excel_sheet(worksheet) -> None:
    """Apply simple professional formatting to an Excel worksheet."""
    header_fill = PatternFill(fill_type="solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)

    for cell in worksheet[1]:
        cell.fill = header_fill
        cell.font = header_font

    worksheet.freeze_panes = "A2"

    for column_cells in worksheet.columns:
        max_length = 0
        column_letter = get_column_letter(column_cells[0].column)
        for cell in column_cells:
            value = "" if cell.value is None else str(cell.value)
            max_length = max(max_length, len(value))
        worksheet.column_dimensions[column_letter].width = min(max_length + 2, 26)


def export_results_to_excel(
    summary_df: pd.DataFrame,
    monthly_data_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Export regression summary and monthly data to a formatted Excel file."""
    print(f"[INFO] Exporting results to Excel: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    monthly_export = monthly_data_df.reset_index().rename(columns={"index": "Date"})

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Regression Summary", index=False)
        monthly_export.to_excel(writer, sheet_name="Monthly Data", index=False)

        workbook = writer.book
        summary_sheet = workbook["Regression Summary"]
        monthly_sheet = workbook["Monthly Data"]

        _format_excel_sheet(summary_sheet)
        _format_excel_sheet(monthly_sheet)

        for row in range(2, summary_sheet.max_row + 1):
            metric_name = summary_sheet[f"A{row}"].value
            value_cell = summary_sheet[f"B{row}"]
            if metric_name == "Observations":
                value_cell.number_format = "0"
            elif isinstance(value_cell.value, (int, float)):
                value_cell.number_format = "0.0000"

        for row in monthly_sheet.iter_rows(min_row=2):
            row[0].number_format = "yyyy-mm-dd"
            for cell in row[1:]:
                if isinstance(cell.value, (int, float)):
                    cell.number_format = "0.0000"

    print("[INFO] Excel export complete.")


def export_batch_results_to_excel(
    results_by_ticker: Dict[str, Dict[str, object]],
    scorecard_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Export combined multi-ticker results to Excel."""
    print(f"[INFO] Exporting ranked results to Excel: {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    summary_export = scorecard_df.copy()
    monthly_export_frames = []
    detail_export_frames = []

    for ticker, result in results_by_ticker.items():
        monthly_df = result["monthly_data"].reset_index().rename(columns={"index": "Date"})
        monthly_df.insert(0, "Ticker", ticker)
        monthly_export_frames.append(monthly_df)

        detail_df = result["summary"].copy()
        detail_df.insert(0, "Ticker", ticker)
        detail_export_frames.append(detail_df)

    monthly_export = pd.concat(monthly_export_frames, ignore_index=True)
    detail_export = pd.concat(detail_export_frames, ignore_index=True)

    with pd.ExcelWriter(output_path, engine="openpyxl") as writer:
        rankings_df.to_excel(writer, sheet_name="Rankings", index=False)
        summary_export.to_excel(writer, sheet_name="Ticker Summary", index=False)
        detail_export.to_excel(writer, sheet_name="Regression Summary", index=False)
        monthly_export.to_excel(writer, sheet_name="Monthly Data", index=False)

        workbook = writer.book
        for sheet_name in ["Rankings", "Ticker Summary", "Regression Summary", "Monthly Data"]:
            _format_excel_sheet(workbook[sheet_name])

        for sheet_name in ["Rankings", "Ticker Summary", "Regression Summary"]:
            sheet = workbook[sheet_name]
            for row in sheet.iter_rows(min_row=2):
                for cell in row:
                    if isinstance(cell.value, (int, float)):
                        cell.number_format = "0.0000"

        ticker_summary_sheet = workbook["Ticker Summary"]
        for row in range(2, ticker_summary_sheet.max_row + 1):
            observations_col = None
            for cell in ticker_summary_sheet[1]:
                if cell.value == "Observations":
                    observations_col = get_column_letter(cell.column)
                    break
            observations_cell = ticker_summary_sheet[f"{observations_col}{row}"] if observations_col else None
            if observations_cell is None:
                continue
            if isinstance(observations_cell.value, (int, float)):
                observations_cell.number_format = "0"

        monthly_sheet = workbook["Monthly Data"]
        for row in monthly_sheet.iter_rows(min_row=2):
            row[1].number_format = "yyyy-mm-dd"
            for cell in row[2:]:
                if isinstance(cell.value, (int, float)):
                    cell.number_format = "0.0000"

    print("[INFO] Ranked Excel export complete.")


def DataAgent(ticker: str, ff_clean: pd.DataFrame | None = None) -> Dict[str, pd.DataFrame]:
    """Fetch and prepare the full monthly regression dataset."""
    print_section("Data Agent")
    print("[DataAgent] Fetching stock data...")
    stock_daily = fetch_stock_data(ticker)

    print("[DataAgent] Preparing monthly stock returns...")
    stock_monthly = prepare_stock_monthly_returns(stock_daily)

    if ff_clean is None:
        print("[DataAgent] Fetching Fama-French factor data...")
        ff_raw = fetch_fama_french_factors()

        print("[DataAgent] Cleaning factor data...")
        ff_clean = prepare_fama_french_data(ff_raw)
    else:
        print("[DataAgent] Using cached Fama-French factor data...")

    print("[DataAgent] Aligning monthly datasets...")
    merged = align_monthly_data(stock_monthly, ff_clean)

    print("[DataAgent] Computing excess returns...")
    regression_df = compute_excess_returns(merged)

    print(f"[DataAgent] Data pipeline complete. Final dataset shape: {regression_df.shape}")
    return {
        "stock_daily": stock_daily,
        "stock_monthly": stock_monthly,
        "ff_clean": ff_clean,
        "regression_df": regression_df,
    }


def ModelingAgent(regression_df: pd.DataFrame) -> Dict[str, object]:
    """Run the Fama-French model and extract summary results."""
    print_section("Modeling Agent")
    print("[ModelingAgent] Running regression...")
    model = fit_ff3_regression(regression_df)

    print("[ModelingAgent] Extracting summary statistics...")
    summary_df = extract_regression_results(model)

    print("[ModelingAgent] Modeling complete.")
    return {
        "model": model,
        "summary_df": summary_df,
    }


def ReportingAgent(
    regression_df: pd.DataFrame,
    modeling_bundle: Dict[str, object],
    summary_df: pd.DataFrame,
    output_path: Path,
) -> None:
    """Generate console output and Excel output for the FF3 analysis."""
    print_section("Reporting Agent")
    print("[ReportingAgent] Printing return and factor summary...")
    print_pre_regression_summary(regression_df, modeling_bundle["model"])

    print("[ReportingAgent] Printing full regression output...")
    print_full_regression_output(modeling_bundle["model"])

    print("[ReportingAgent] Printing extracted key results...")
    print_key_results(summary_df)

    print("[ReportingAgent] Exporting Excel report...")
    export_results_to_excel(summary_df, regression_df, output_path)

    print("[ReportingAgent] Reporting complete.")


def _is_month_end_index(index: pd.Index) -> bool:
    """Check whether every timestamp in the index is a month-end date."""
    dt_index = pd.to_datetime(index)
    return bool(len(dt_index)) and bool((dt_index == dt_index.to_period("M").to_timestamp("M")).all())


def _print_audit_report(report: AuditReport) -> None:
    """Print an audit report in a readable format."""
    print(f"\n[{report.agent_name}] Audit report")
    if report.issues:
        print(f"[{report.agent_name}] Issues:")
        for issue in report.issues:
            print(f"  - {issue}")
    else:
        print(f"[{report.agent_name}] Issues: none")

    if report.warnings:
        print(f"[{report.agent_name}] Warnings:")
        for warning in report.warnings:
            print(f"  - {warning}")

    if report.fixes_applied:
        print(f"[{report.agent_name}] Fixes applied:")
        for fix in report.fixes_applied:
            print(f"  - {fix}")


def DataAuditAgent(data_bundle: Dict[str, pd.DataFrame]) -> AuditReport:
    """Check missing values, date alignment, and monthly frequency."""
    print("[Data Audit Agent] Auditing prepared datasets...")
    report = AuditReport(agent_name="Data Audit Agent")

    stock_monthly = data_bundle["stock_monthly"]
    ff_clean = data_bundle["ff_clean"]
    regression_df = data_bundle["regression_df"]

    for name, df in {
        "stock_monthly": stock_monthly,
        "ff_clean": ff_clean,
        "regression_df": regression_df,
    }.items():
        if df.isna().any().any():
            report.issues.append(f"{name} contains missing values.")
        if df.index.has_duplicates:
            report.issues.append(f"{name} contains duplicate dates.")
        if not _is_month_end_index(df.index):
            report.issues.append(f"{name} index is not consistently month-end.")

    expected_index = stock_monthly.index.intersection(ff_clean.index)
    if not regression_df.index.equals(expected_index):
        report.issues.append("Regression dataset dates do not match the inner join of stock and factor data.")

    month_diffs = regression_df.index.to_period("M").astype(int).to_series().diff().dropna()
    if not month_diffs.empty and (month_diffs < 1).any():
        report.issues.append("Regression dataset contains out-of-order or duplicate monthly periods.")

    _print_audit_report(report)
    return report


def _compute_vif_table(regression_df: pd.DataFrame) -> pd.DataFrame:
    """Compute VIFs for the three FF factors."""
    x = regression_df[["Mkt-RF", "SMB", "HML"]].copy()
    vif_df = pd.DataFrame(
        {
            "Variable": x.columns,
            "VIF": [variance_inflation_factor(x.values, idx) for idx in range(x.shape[1])],
        }
    )
    return vif_df


def ModelingAuditAgent(regression_df: pd.DataFrame, modeling_bundle: Dict[str, object]) -> AuditReport:
    """Check model specification and basic multicollinearity diagnostics."""
    print("[Modeling Audit Agent] Auditing regression model...")
    report = AuditReport(agent_name="Modeling Audit Agent")

    model = modeling_bundle["model"]
    exog_names = list(model.model.exog_names)
    expected_exog = ["const", "Mkt-RF", "SMB", "HML"]

    if exog_names != expected_exog:
        report.issues.append(
            f"Regression specification is incorrect. Expected {expected_exog}, found {exog_names}."
        )

    if model.model.endog_names != "excess_return":
        report.issues.append(
            f"Dependent variable is incorrect. Expected 'excess_return', found '{model.model.endog_names}'."
        )

    if int(model.nobs) != len(regression_df):
        report.issues.append("Regression observation count does not match the prepared dataset.")

    vif_df = _compute_vif_table(regression_df)
    print("\n[Modeling Audit Agent] VIF diagnostics")
    print(vif_df)

    high_vif = vif_df[vif_df["VIF"] > 10]
    if not high_vif.empty:
        variables = ", ".join(high_vif["Variable"].tolist())
        report.warnings.append(f"High multicollinearity risk detected for: {variables}.")

    condition_number = getattr(model, "condition_number", None)
    if condition_number is not None and condition_number > 30:
        report.warnings.append(
            f"Condition number is {condition_number:.2f}, which may indicate scaling or collinearity concerns."
        )

    _print_audit_report(report)
    return report


def OutputAuditAgent(
    output_path: Path,
    summary_df: pd.DataFrame,
    regression_df: pd.DataFrame,
) -> AuditReport:
    """Check Excel structure and validate exported values."""
    print("[Output Audit Agent] Auditing Excel output...")
    report = AuditReport(agent_name="Output Audit Agent")

    if not output_path.exists():
        report.issues.append(f"Expected Excel output was not created: {output_path}")
        _print_audit_report(report)
        return report

    workbook = load_workbook(output_path, data_only=True)
    expected_sheets = ["Regression Summary", "Monthly Data"]
    actual_sheets = workbook.sheetnames

    if actual_sheets != expected_sheets:
        report.issues.append(f"Excel sheets mismatch. Expected {expected_sheets}, found {actual_sheets}.")

    summary_sheet = workbook["Regression Summary"] if "Regression Summary" in actual_sheets else None
    monthly_sheet = workbook["Monthly Data"] if "Monthly Data" in actual_sheets else None

    if summary_sheet is not None:
        excel_summary = {}
        for row in summary_sheet.iter_rows(min_row=2, values_only=True):
            metric, value = row
            excel_summary[metric] = value

        for _, row in summary_df.iterrows():
            metric = row["Metric"]
            expected_value = row["Value"]
            actual_value = excel_summary.get(metric)
            if metric == "Observations":
                if int(actual_value) != int(expected_value):
                    report.issues.append(f"Excel value mismatch for '{metric}'.")
            else:
                if actual_value is None or abs(float(actual_value) - float(expected_value)) > 1e-9:
                    report.issues.append(f"Excel value mismatch for '{metric}'.")

    if monthly_sheet is not None:
        excel_headers = [cell.value for cell in monthly_sheet[1]]
        expected_headers = ["Date"] + regression_df.columns.tolist()
        if excel_headers != expected_headers:
            report.issues.append(
                f"Monthly Data headers mismatch. Expected {expected_headers}, found {excel_headers}."
            )

        excel_rows = monthly_sheet.max_row - 1
        if excel_rows != len(regression_df):
            report.issues.append(
                f"Monthly Data row count mismatch. Expected {len(regression_df)}, found {excel_rows}."
            )

    _print_audit_report(report)
    return report


def BatchOutputAuditAgent(
    output_path: Path,
    scorecard_df: pd.DataFrame,
    rankings_df: pd.DataFrame,
    combined_monthly_df: pd.DataFrame,
) -> AuditReport:
    """Check the multi-ticker Excel workbook structure."""
    print("[Batch Output Audit Agent] Auditing ranked Excel output...")
    report = AuditReport(agent_name="Batch Output Audit Agent")

    if not output_path.exists():
        report.issues.append(f"Expected ranked Excel output was not created: {output_path}")
        _print_audit_report(report)
        return report

    workbook = load_workbook(output_path, data_only=True)
    expected_sheets = ["Rankings", "Ticker Summary", "Regression Summary", "Monthly Data"]
    if workbook.sheetnames != expected_sheets:
        report.issues.append(f"Excel sheets mismatch. Expected {expected_sheets}, found {workbook.sheetnames}.")

    rankings_sheet = workbook["Rankings"] if "Rankings" in workbook.sheetnames else None
    summary_sheet = workbook["Ticker Summary"] if "Ticker Summary" in workbook.sheetnames else None
    monthly_sheet = workbook["Monthly Data"] if "Monthly Data" in workbook.sheetnames else None

    if rankings_sheet is not None and rankings_sheet.max_row - 1 != len(rankings_df):
        report.issues.append("Rankings sheet row count does not match the rankings table.")

    if summary_sheet is not None and summary_sheet.max_row - 1 != len(scorecard_df):
        report.issues.append("Ticker Summary sheet row count does not match the scorecard table.")

    if monthly_sheet is not None and monthly_sheet.max_row - 1 != len(combined_monthly_df):
        report.issues.append("Monthly Data sheet row count does not match the combined monthly dataset.")

    _print_audit_report(report)
    return report


def _remediate_data_bundle(data_bundle: Dict[str, pd.DataFrame]) -> List[str]:
    """Apply deterministic cleanup fixes to the data bundle."""
    fixes = []
    for key in ["stock_monthly", "ff_clean", "regression_df"]:
        df = data_bundle[key].copy()
        original_shape = df.shape
        df.index = pd.to_datetime(df.index).to_period("M").to_timestamp("M")
        df = df[~df.index.duplicated(keep="last")].sort_index()
        df = df.dropna()
        data_bundle[key] = df
        if df.shape != original_shape:
            fixes.append(f"Normalized month-end index and dropped duplicate/missing rows in {key}.")

    rebuilt_merged = align_monthly_data(data_bundle["stock_monthly"], data_bundle["ff_clean"])
    rebuilt_regression = compute_excess_returns(rebuilt_merged)
    if not rebuilt_regression.equals(data_bundle["regression_df"]):
        data_bundle["regression_df"] = rebuilt_regression
        fixes.append("Rebuilt regression dataset from cleaned monthly inputs.")

    return fixes


def MainAuditAgent(
    data_bundle: Dict[str, pd.DataFrame],
    modeling_bundle: Dict[str, object],
    output_path: Path,
    max_cycles: int = 3,
) -> List[AuditReport]:
    """Aggregate audit feedback and rerun fixes until no issues remain."""
    for cycle in range(1, max_cycles + 1):
        print_section(f"Main Audit Agent: Cycle {cycle}")

        reports = [
            DataAuditAgent(data_bundle),
            ModelingAuditAgent(data_bundle["regression_df"], modeling_bundle),
            OutputAuditAgent(output_path, modeling_bundle["summary_df"], data_bundle["regression_df"]),
        ]

        total_issues = sum(len(report.issues) for report in reports)
        total_warnings = sum(len(report.warnings) for report in reports)

        print(
            f"\n[Main Audit Agent] Cycle {cycle} summary: "
            f"{total_issues} issues, {total_warnings} warnings."
        )

        if total_issues == 0:
            print("[Main Audit Agent] No blocking issues remain. Audit cycle complete.")
            return reports

        if cycle == max_cycles:
            raise ValueError("Audit cycle ended with unresolved issues after maximum retries.")

        fixes_applied: List[str] = []
        fixes_applied.extend(_remediate_data_bundle(data_bundle))
        modeling_bundle.clear()
        modeling_bundle.update(ModelingAgent(data_bundle["regression_df"]))
        ReportingAgent(
            data_bundle["regression_df"],
            modeling_bundle,
            modeling_bundle["summary_df"],
            output_path,
        )
        fixes_applied.append("Re-ran modeling and reporting agents after remediation.")

        if fixes_applied:
            print("\n[Main Audit Agent] Applied fixes before next cycle:")
            for fix in fixes_applied:
                print(f"  - {fix}")

    return reports


def build_scorecard_row(
    ticker: str,
    regression_df: pd.DataFrame,
    model,
    summary_df: pd.DataFrame,
) -> Dict[str, float | str]:
    """Build a one-row scorecard for ranking multiple tickers."""
    summary_lookup = dict(zip(summary_df["Metric"], summary_df["Value"]))
    metrics = compute_performance_metrics(regression_df)
    return {
        "Ticker": ticker,
        "Alpha": float(summary_lookup["Alpha"]),
        "Sharpe Ratio": float(metrics["Sharpe Ratio"]),
        "Average Monthly Return": float(metrics["Average Monthly Return"]),
        "Monthly Volatility": float(metrics["Monthly Volatility"]),
        "Beta (Market)": float(summary_lookup["Beta (Market)"]),
        "Beta (SMB)": float(summary_lookup["Beta (SMB)"]),
        "Beta (HML)": float(summary_lookup["Beta (HML)"]),
        "R-squared": float(summary_lookup["R-squared"]),
        "Observations": int(summary_lookup["Observations"]),
    }


def build_rankings(scorecard_df: pd.DataFrame) -> pd.DataFrame:
    """Create a ranking table by alpha and Sharpe ratio."""
    rankings_df = scorecard_df[["Ticker", "Alpha", "Sharpe Ratio"]].copy()
    rankings_df["Alpha Rank"] = rankings_df["Alpha"].rank(method="dense", ascending=False).astype(int)
    rankings_df["Sharpe Rank"] = rankings_df["Sharpe Ratio"].rank(method="dense", ascending=False).astype(int)
    rankings_df["Composite Rank"] = rankings_df["Alpha Rank"] + rankings_df["Sharpe Rank"]
    rankings_df = rankings_df.sort_values(
        by=["Composite Rank", "Alpha Rank", "Sharpe Rank", "Ticker"]
    ).reset_index(drop=True)
    return rankings_df


def print_rankings(rankings_df: pd.DataFrame) -> None:
    """Print ranked ticker results."""
    print_section("Ticker Rankings")
    print(rankings_df.to_string(index=False, float_format=lambda value: f"{value:.4f}"))


def run_single_pipeline(ticker: str, output_path: Path) -> Dict[str, object]:
    """Run the complete FF3 analysis pipeline for one ticker."""
    data_bundle = DataAgent(ticker)
    modeling_bundle = ModelingAgent(data_bundle["regression_df"])
    ReportingAgent(
        data_bundle["regression_df"],
        modeling_bundle,
        modeling_bundle["summary_df"],
        output_path,
    )
    audit_reports = MainAuditAgent(data_bundle, modeling_bundle, output_path)

    return {
        "ticker": ticker,
        "summary": modeling_bundle["summary_df"],
        "monthly_data": data_bundle["regression_df"],
        "model": modeling_bundle["model"],
        "audit_reports": audit_reports,
    }


def run_multi_pipeline(tickers: List[str], output_path: Path) -> Dict[str, object]:
    """Run the FF3 analysis for multiple tickers and rank them."""
    print_section("Batch Setup")
    print("[INFO] Downloading shared Fama-French factor data once for all tickers...")
    ff_raw = fetch_fama_french_factors()
    ff_clean = prepare_fama_french_data(ff_raw)

    results_by_ticker: Dict[str, Dict[str, object]] = {}
    scorecard_rows = []
    audit_reports: Dict[str, List[AuditReport]] = {}

    for ticker in tickers:
        data_bundle = DataAgent(ticker, ff_clean=ff_clean)
        modeling_bundle = ModelingAgent(data_bundle["regression_df"])
        print_section(f"Reporting Agent: {ticker}")
        print("[ReportingAgent] Printing return and factor summary...")
        print_pre_regression_summary(data_bundle["regression_df"], modeling_bundle["model"])
        print("[ReportingAgent] Printing extracted key results...")
        print_key_results(modeling_bundle["summary_df"])

        data_report = DataAuditAgent(data_bundle)
        model_report = ModelingAuditAgent(data_bundle["regression_df"], modeling_bundle)

        result = {
            "ticker": ticker,
            "summary": modeling_bundle["summary_df"],
            "monthly_data": data_bundle["regression_df"],
            "model": modeling_bundle["model"],
        }
        results_by_ticker[ticker] = result
        scorecard_rows.append(
            build_scorecard_row(ticker, data_bundle["regression_df"], modeling_bundle["model"], modeling_bundle["summary_df"])
        )
        audit_reports[ticker] = [data_report, model_report]

    scorecard_df = pd.DataFrame(scorecard_rows).sort_values(by="Ticker").reset_index(drop=True)
    rankings_df = build_rankings(scorecard_df)
    print_rankings(rankings_df)
    export_batch_results_to_excel(results_by_ticker, scorecard_df, rankings_df, output_path)

    combined_monthly_df = pd.concat(
        [
            result["monthly_data"].assign(Ticker=ticker).reset_index()
            for ticker, result in results_by_ticker.items()
        ],
        ignore_index=True,
    )
    batch_output_report = BatchOutputAuditAgent(output_path, scorecard_df, rankings_df, combined_monthly_df)

    return {
        "results_by_ticker": results_by_ticker,
        "scorecard": scorecard_df,
        "rankings": rankings_df,
        "audit_reports": audit_reports,
        "batch_output_audit": batch_output_report,
    }


def run_pipeline(tickers: List[str], output_path: Path) -> Dict[str, object]:
    """Run the FF3 analysis for one or more tickers."""
    if len(tickers) == 1:
        return run_single_pipeline(tickers[0], output_path)
    return run_multi_pipeline(tickers, output_path)


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments."""
    parser = argparse.ArgumentParser(description="Run a Fama-French 3-factor model for a ticker.")
    parser.add_argument("inputs", nargs="+", help="Ticker symbols, optionally followed by an .xlsx output path")
    parser.add_argument(
        "--output",
        help="Optional Excel output path. Defaults to <TICKER>_ff3_analysis.xlsx or ff3_multi_analysis.xlsx",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Print intermediate dataframe shapes and heads.",
    )
    return parser.parse_args()


def resolve_cli_inputs(args: argparse.Namespace) -> tuple[List[str], Path]:
    """Resolve tickers and output path from CLI arguments."""
    raw_inputs = args.inputs[:]
    output_name = args.output

    if output_name is None and len(raw_inputs) >= 2 and raw_inputs[-1].lower().endswith(".xlsx"):
        output_name = raw_inputs.pop()

    tickers = [validate_ticker(value) for value in raw_inputs]
    if not tickers:
        raise ValueError("At least one ticker is required.")

    if output_name is None:
        output_name = f"{tickers[0]}_ff3_analysis.xlsx" if len(tickers) == 1 else "ff3_multi_analysis.xlsx"

    output_path = Path(output_name)
    if output_path.suffix.lower() != ".xlsx":
        output_path = output_path.with_suffix(".xlsx")

    return tickers, output_path


def main() -> None:
    """Command-line entry point."""
    global DEBUG_MODE
    args = parse_args()
    DEBUG_MODE = args.debug

    try:
        tickers, output_path = resolve_cli_inputs(args)

        run_pipeline(tickers, output_path)

        print_section("Completed")
        print(f"[INFO] Analysis complete for: {', '.join(tickers)}")
        print(f"[INFO] Output file saved to: {output_path.resolve()}")
    except KeyboardInterrupt:
        print("\n[ERROR] Execution interrupted by user.")
        sys.exit(1)
    except Exception as exc:
        print(f"\n[ERROR] {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
    
