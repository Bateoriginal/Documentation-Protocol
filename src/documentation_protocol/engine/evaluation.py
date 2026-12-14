"""Hard constraints and composite reward scoring for Documentation Protocol."""

from __future__ import annotations

from documentation_protocol.schemas import FitResult


def _normalize(value: float, min_val: float, max_val: float) -> float:
    if max_val <= min_val:
        return 0.0
    return float(max(0.0, min(1.0, (value - min_val) / (max_val - min_val))))


def passes_hard_constraints(
    fit_result: FitResult,
    min_regimes_used: int = 2,
    min_obs_per_regime: int = 3,
) -> bool:
    if not fit_result.succeeded:
        return False
    if fit_result.n_regimes_used < min_regimes_used:
        return False
    if not fit_result.regime_counts or min(fit_result.regime_counts) < min_obs_per_regime:
        return False
    return True


def compute_backtest_reward(
    directional_accuracy: float,
    f1_score: float,
    mean_regime_fstat: float,
    mean_regime_duration: float,
    mean_ll_per_obs: float,
) -> float:
    """Compute a [0, 1] composite score prioritizing out-of-sample forecast quality
    while rewarding economically distinct, temporally stable regimes.
    """
    fstat_score = _normalize(mean_regime_fstat, min_val=0.5, max_val=25.0)
    stability_score = _normalize(mean_regime_duration, min_val=1.5, max_val=16.0)
    ll_score = _normalize(mean_ll_per_obs, min_val=-10.0, max_val=-0.5)

    reward = (
        0.40 * float(directional_accuracy)
        + 0.20 * float(f1_score)
        + 0.20 * fstat_score
        + 0.10 * stability_score
        + 0.10 * ll_score
    )
    return round(float(max(0.0, min(1.0, reward))), 4)
