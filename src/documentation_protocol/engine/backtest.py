"""Expanding-window, leak-free walk-forward backtester."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from documentation_protocol.connectors import load_macro_table, load_target_series
from documentation_protocol.engine.evaluation import compute_backtest_reward
from documentation_protocol.engine.pipeline import RegimeForecastPipeline
from documentation_protocol.schemas import BacktestReport, BacktestStep, CustomerProfile, ModelConfig
from documentation_protocol.time_utils import align_macro_to_target_dates


def run_walk_forward_backtest(
    profile: CustomerProfile,
    config: ModelConfig | None = None,
    test_start: str | None = None,
    test_periods: int = 12,
    min_train_obs: int = 16,
    base_dir: str | Path | None = None,
) -> BacktestReport:
    """Run expanding-window walk-forward validation on a CustomerProfile.

    At each test period t, the entire pipeline (imputation, RFE, scaler, PCA, HMM,
    classifier) is fit strictly on observations <= t - horizon, then predicts t.
    """
    cfg = config or profile.default_config
    h = cfg.forecast_horizon

    target_df = load_target_series(profile, base_dir=base_dir)
    macro_raw = load_macro_table(profile.macro_source, base_dir=base_dir)

    # Keep only rows with valid YoY growth
    target_valid = target_df.dropna(subset=["yoy_growth"]).copy()
    macro_aligned = align_macro_to_target_dates(
        macro_raw,
        target_valid.index,
        freq=profile.frequency,
        aggregation=profile.macro_source.aggregation,
    )

    n_total = len(target_valid)
    if n_total < min_train_obs + h + 1:
        raise ValueError(
            f"Not enough YoY observations for {profile.profile_key}: "
            f"{n_total} available, need at least {min_train_obs + h + 1}."
        )

    dates = target_valid.index
    if test_start is not None:
        cutoff = pd.Timestamp(test_start)
        test_indices = [i for i, d in enumerate(dates) if d >= cutoff and i - h >= min_train_obs - 1]
    else:
        start_idx = max(min_train_obs + h - 1, n_total - test_periods)
        test_indices = list(range(start_idx, n_total))

    if not test_indices:
        raise ValueError(
            f"No valid test periods for {profile.profile_key} "
            f"(date range {dates[0].date()}..{dates[-1].date()}, test_start={test_start})."
        )

    steps: list[BacktestStep] = []
    fstats: list[float] = []
    durations: list[float] = []
    ll_per_obs: list[float] = []
    feature_counter: Counter[str] = Counter()

    for idx in test_indices:
        train_end_idx = idx - h
        X_train = macro_aligned.iloc[: train_end_idx + 1]
        y_train = target_valid["yoy_growth"].iloc[: train_end_idx + 1]

        pipe = RegimeForecastPipeline(cfg)
        fit_res = pipe.fit(X_train, y_train)
        if not fit_res.succeeded:
            continue

        pred = pipe.predict_next(
            X_history_up_to_t=X_train,
            last_yoy=float(y_train.iloc[-1]),
            horizon=h,
        )

        actual_yoy = float(target_valid["yoy_growth"].iloc[idx])
        actual_dir = 1 if actual_yoy > 0.0 else 0
        pred_dir = int(pred["predicted_direction"])

        steps.append(
            BacktestStep(
                train_end=str(dates[train_end_idx].date()),
                target_date=str(dates[idx].date()),
                predicted_regime=int(pred["predicted_regime"]),
                regime_confidence=round(float(pred["regime_confidence"]), 4),
                predicted_direction=pred_dir,
                predicted_prob_positive=round(float(pred["predicted_prob_positive"]), 4),
                actual_yoy=round(actual_yoy, 3),
                actual_direction=actual_dir,
                correct=(pred_dir == actual_dir),
            )
        )
        fstats.append(fit_res.regime_revenue_fstat)
        durations.append(fit_res.avg_regime_duration)
        ll_per_obs.append(fit_res.log_likelihood / max(fit_res.n_observations, 1))
        for feat in fit_res.selected_features[:10]:
            feature_counter[feat] += 1

    if not steps:
        raise RuntimeError(f"All walk-forward steps failed for {profile.profile_key}.")

    y_true = np.array([s.actual_direction for s in steps], dtype=int)
    y_pred = np.array([s.predicted_direction for s in steps], dtype=int)
    y_prob = np.array([s.predicted_prob_positive for s in steps], dtype=float)

    acc = float(np.mean(y_true == y_pred))
    majority_class = int(np.mean(y_true) >= 0.5)
    baseline_acc = float(np.mean(y_true == majority_class))
    f1 = float(f1_score(y_true, y_pred, zero_division=0))
    brier = float(np.mean((y_prob - y_true) ** 2))

    mean_fstat = float(np.mean(fstats))
    mean_dur = float(np.mean(durations))
    mean_ll = float(np.mean(ll_per_obs))

    reward = compute_backtest_reward(
        directional_accuracy=acc,
        f1_score=f1,
        mean_regime_fstat=mean_fstat,
        mean_regime_duration=mean_dur,
        mean_ll_per_obs=mean_ll,
    )

    top_feats = [f for f, _ in feature_counter.most_common(10)]

    return BacktestReport(
        profile_key=profile.profile_key,
        display_name=profile.display_name,
        frequency=profile.frequency,
        config=cfg,
        n_steps=len(steps),
        directional_accuracy=round(acc, 4),
        baseline_majority_accuracy=round(baseline_acc, 4),
        f1_score=round(f1, 4),
        brier_score=round(brier, 4),
        mean_regime_fstat=round(mean_fstat, 3),
        mean_regime_duration=round(mean_dur, 3),
        mean_log_likelihood_per_obs=round(mean_ll, 3),
        composite_reward=reward,
        top_features=top_feats,
        steps=steps,
        metadata={
            "date_range": f"{dates[0].date()} -> {dates[-1].date()}",
            "test_range": f"{steps[0].target_date} -> {steps[-1].target_date}",
            "total_yoy_observations": n_total,
        },
    )
