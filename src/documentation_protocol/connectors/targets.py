"""Pluggable customer target revenue connectors -> canonical [date, revenue, yoy_growth] schema."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from documentation_protocol.connectors.macro import resolve_path
from documentation_protocol.schemas import CustomerProfile
from documentation_protocol.time_utils import compute_yoy_growth


def _parse_cal_quarter_end(val: object) -> pd.Timestamp:
    """Parse strings like 'Q1 2007' into quarter-end Timestamp."""
    try:
        q, yr = str(val).strip().split()
        qnum = int(q.upper().replace("Q", ""))
        return pd.Period(f"{yr}Q{qnum}", freq="Q").end_time.normalize()
    except Exception:
        return pd.NaT


def load_target_series(
    profile: CustomerProfile,
    base_dir: str | Path | None = None,
) -> pd.DataFrame:
    """Load any customer/product target series into a canonical DataFrame:

    Index: DatetimeIndex (name='date', sorted, unique)
    Columns: ['revenue', 'yoy_growth']
    """
    src = profile.data_source
    file_path = resolve_path(src.path, base_dir=base_dir)
    if not file_path.exists():
        raise FileNotFoundError(f"Target data file not found for {profile.profile_key}: {file_path}")

    if src.adapter == "wolfram_csv":
        df = pd.read_csv(file_path)
        date_col = src.date_col or df.columns[0]
        value_col = src.value_col or df.columns[1]
        dates = pd.to_datetime(df[date_col], errors="coerce")
        values = pd.to_numeric(df[value_col], errors="coerce")

    elif src.adapter == "sec_csv":
        df = pd.read_csv(file_path)
        date_col = src.date_col or "period_end"
        value_col = src.value_col or "revenue_usd"
        dates = pd.to_datetime(df[date_col], errors="coerce")
        values = pd.to_numeric(df[value_col], errors="coerce")

    elif src.adapter == "excel_sheet":
        df = pd.read_excel(file_path, sheet_name=src.sheet_name or 0, header=src.header_row)
        date_col = src.date_col or "Cal. period"
        if not src.value_col:
            raise ValueError(f"excel_sheet adapter requires value_col for {profile.profile_key}")
        if src.value_col not in df.columns:
            raise ValueError(f"Column '{src.value_col}' not found in {file_path}. Available: {df.columns.tolist()}")
        raw_dates = df[date_col]
        # Support either 'Q1 2007' format or standard dates
        if raw_dates.astype(str).str.strip().str.match(r"^Q[1-4]\s+\d{4}$").any():
            dates = raw_dates.apply(_parse_cal_quarter_end)
        else:
            dates = pd.to_datetime(raw_dates, errors="coerce")
        values = pd.to_numeric(df[src.value_col], errors="coerce")

    elif src.adapter == "generic_csv":
        df = pd.read_csv(file_path)
        date_col = src.date_col or df.columns[0]
        value_col = src.value_col or df.columns[1]
        dates = pd.to_datetime(df[date_col], errors="coerce")
        values = pd.to_numeric(df[value_col], errors="coerce")

    else:
        raise ValueError(f"Unknown adapter: {src.adapter}")

    out = pd.DataFrame({"revenue": values.values}, index=pd.DatetimeIndex(dates, name="date"))
    out = out[~out.index.isna()].dropna(subset=["revenue"]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out["yoy_growth"] = compute_yoy_growth(out["revenue"], profile.frequency)
    return out
