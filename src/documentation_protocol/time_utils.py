"""Frequency-agnostic time utilities supporting Daily, Weekly, Monthly, and Quarterly data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

FrequencyCode = Literal["D", "W", "M", "Q"]


@dataclass(frozen=True)
class FrequencySpec:
    code: FrequencyCode
    periods_per_year: int
    approx_days: int
    pandas_resample: str
    label: str


FREQUENCY_SPECS: dict[FrequencyCode, FrequencySpec] = {
    "D": FrequencySpec(code="D", periods_per_year=252, approx_days=1, pandas_resample="D", label="daily"),
    "W": FrequencySpec(code="W", periods_per_year=52, approx_days=7, pandas_resample="W", label="weekly"),
    "M": FrequencySpec(code="M", periods_per_year=12, approx_days=30, pandas_resample="ME", label="monthly"),
    "Q": FrequencySpec(code="Q", periods_per_year=4, approx_days=91, pandas_resample="QE", label="quarterly"),
}


def get_frequency_spec(freq: FrequencyCode) -> FrequencySpec:
    if freq not in FREQUENCY_SPECS:
        raise ValueError(f"Unsupported frequency '{freq}'. Choose from {list(FREQUENCY_SPECS)}.")
    return FREQUENCY_SPECS[freq]


def compute_yoy_growth(series: pd.Series, freq: FrequencyCode) -> pd.Series:
    """Compute year-over-year percentage growth using the frequency's periods_per_year."""
    spec = get_frequency_spec(freq)
    yoy = series.pct_change(periods=spec.periods_per_year) * 100.0
    return yoy.replace([np.inf, -np.inf], np.nan)


def align_macro_to_target_dates(
    macro_df: pd.DataFrame,
    target_dates: pd.DatetimeIndex,
    freq: FrequencyCode,
    aggregation: Literal["mean", "last"] = "mean",
) -> pd.DataFrame:
    """Align a macro DataFrame (DatetimeIndex) to arbitrary target period-end dates.

    Handles both:
    - Coarser target than macro (e.g., monthly macro -> fiscal quarterly target whose
      period ends on Jan 31 / Apr 30 / Jul 31 / Oct 31): aggregates all macro rows
      falling in the trailing period window (prev_target_date, target_date].
    - Finer or equal target than macro (e.g., monthly macro -> weekly/monthly target):
      takes the latest macro observation available on or before each target date (no look-ahead).
    """
    if macro_df.empty or len(target_dates) == 0:
        return pd.DataFrame(index=target_dates, columns=macro_df.columns, dtype=float)

    macro_sorted = macro_df.sort_index()
    target_sorted = pd.DatetimeIndex(sorted(pd.to_datetime(target_dates)))
    spec = get_frequency_spec(freq)

    # Estimate macro cadence in median days
    if len(macro_sorted.index) >= 2:
        macro_step_days = float(np.median(np.diff(macro_sorted.index.values).astype("timedelta64[D]").astype(float)))
    else:
        macro_step_days = 30.0

    rows: list[pd.Series] = []
    default_window = pd.Timedelta(days=spec.approx_days)

    for i, t_end in enumerate(target_sorted):
        if spec.approx_days > macro_step_days * 1.25:
            # Target is coarser than macro (e.g., Q target with M macro):
            # aggregate strictly inside (prev_date, t_end]
            t_start = target_sorted[i - 1] if i > 0 else (t_end - default_window)
            # Guard against huge gaps in target dates
            if (t_end - t_start) > default_window * 1.75:
                t_start = t_end - default_window
            window = macro_sorted.loc[(macro_sorted.index > t_start) & (macro_sorted.index <= t_end)]
            if window.empty:
                # Fallback to most recent observation <= t_end (no look-ahead)
                prior = macro_sorted.loc[macro_sorted.index <= t_end]
                row = prior.iloc[-1] if not prior.empty else pd.Series(np.nan, index=macro_sorted.columns)
            elif aggregation == "last":
                row = window.iloc[-1]
            else:
                row = window.mean(axis=0)
        else:
            # Target is same or finer than macro (e.g., M or W target with M macro):
            # point-in-time backward lookup (strictly <= t_end)
            prior = macro_sorted.loc[macro_sorted.index <= t_end]
            row = prior.iloc[-1] if not prior.empty else pd.Series(np.nan, index=macro_sorted.columns)

        rows.append(row)

    aligned = pd.DataFrame(rows, index=target_sorted)
    aligned.index.name = "date"
    return aligned
