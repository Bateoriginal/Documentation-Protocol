"""Macroeconomic indicator loader (CSV cache with optional FRED refresh hook)."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from documentation_protocol.schemas import MacroSourceConfig


def resolve_path(path_str: str, base_dir: str | Path | None = None) -> Path:
    p = Path(path_str)
    if p.is_absolute() or p.exists():
        return p
    if base_dir is not None:
        candidate = Path(base_dir) / p
        if candidate.exists():
            return candidate
    return p


def load_macro_table(
    config: MacroSourceConfig,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load macro indicators into a numeric DataFrame indexed by month-end/exact DatetimeIndex."""
    csv_path = resolve_path(config.path, base_dir=base_dir)
    if not csv_path.exists():
        raise FileNotFoundError(f"Macro CSV not found: {csv_path}")

    df = pd.read_csv(csv_path)
    if config.date_col not in df.columns:
        raise ValueError(f"Date column '{config.date_col}' not found in {csv_path}")

    raw_dates = df[config.date_col].astype(str).str.strip()
    # If dates look like YYYY-MM, map them to month-end so backward alignment has no look-ahead
    is_year_month = raw_dates.str.match(r"^\d{4}-\d{2}$").all()
    if is_year_month:
        parsed_dates = pd.to_datetime(raw_dates, format="%Y-%m") + pd.offsets.MonthEnd(0)
    else:
        parsed_dates = pd.to_datetime(raw_dates, errors="coerce")

    df = df.drop(columns=[config.date_col])
    df.index = pd.DatetimeIndex(parsed_dates, name="date")
    df = df[~df.index.isna()].sort_index()
    df = df[~df.index.duplicated(keep="last")]

    # Ensure all macro columns are numeric
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    return df
