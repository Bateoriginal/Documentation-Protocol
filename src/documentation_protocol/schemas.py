"""Pydantic schemas for Documentation Protocol profiles, configs, and results."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal, Optional

import yaml
from pydantic import BaseModel, Field

from documentation_protocol.time_utils import FrequencyCode


class DataSourceConfig(BaseModel):
    adapter: Literal["wolfram_csv", "sec_csv", "excel_sheet", "generic_csv"]
    path: str
    date_col: Optional[str] = None
    value_col: Optional[str] = None
    sheet_name: Optional[str] = None
    header_row: int = 0


class MacroSourceConfig(BaseModel):
    path: str = "data/macro/all_macro_indicators.csv"
    date_col: str = "date"
    aggregation: Literal["mean", "last"] = "mean"


class ModelConfig(BaseModel):
    feature_selection: Literal["rfe", "explicit", "all"] = "rfe"
    explicit_features: list[str] = Field(default_factory=list)
    target_features: int = Field(default=15, ge=2, le=100)
    rfe_step: int = Field(default=5, ge=1)
    max_missing_pct: float = Field(default=0.35, ge=0.0, le=0.95)
    pca_strategy: Literal["none", "static", "r2"] = "static"
    n_pca_components: int = Field(default=3, ge=1, le=20)
    n_states: int = Field(default=2, ge=2, le=6)
    covariance_type: Literal["full", "diag", "tied", "spherical"] = "diag"
    n_iter: int = Field(default=200, ge=20, le=1000)
    forecast_horizon: int = Field(default=1, ge=1, le=12)
    forecaster_type: Literal["logistic", "random_forest", "regime_mean"] = "logistic"
    random_state: int = 42


class CustomerProfile(BaseModel):
    customer_id: str
    product_id: str = "total"
    display_name: str
    sector_tags: list[str] = Field(default_factory=list)
    frequency: FrequencyCode = "Q"
    structural_breaks: list[str] = Field(default_factory=list)
    notes: str = ""
    data_source: DataSourceConfig
    macro_source: MacroSourceConfig = Field(default_factory=MacroSourceConfig)
    default_config: ModelConfig = Field(default_factory=ModelConfig)

    @property
    def profile_key(self) -> str:
        return f"{self.customer_id}/{self.product_id}"

    @classmethod
    def from_yaml(cls, path: str | Path) -> "CustomerProfile":
        raw = yaml.safe_load(Path(path).read_text())
        return cls.model_validate(raw)


class FitResult(BaseModel):
    succeeded: bool
    error: Optional[str] = None
    n_observations: int = 0
    selected_features: list[str] = Field(default_factory=list)
    feature_importances: dict[str, float] = Field(default_factory=dict)
    n_states: int = 0
    n_regimes_used: int = 0
    regime_counts: list[int] = Field(default_factory=list)
    log_likelihood: float = 0.0
    bic: float = 0.0
    avg_regime_duration: float = 0.0
    regime_revenue_fstat: float = 0.0
    regime_revenue_pvalue: float = 1.0
    transition_matrix: list[list[float]] = Field(default_factory=list)
    regime_mean_yoy: dict[int, float] = Field(default_factory=dict)


class BacktestStep(BaseModel):
    train_end: str
    target_date: str
    predicted_regime: int
    regime_confidence: float
    predicted_direction: int  # 1 = positive YoY, 0 = non-positive YoY
    predicted_prob_positive: float
    actual_yoy: float
    actual_direction: int
    correct: bool


class BacktestReport(BaseModel):
    profile_key: str
    display_name: str
    frequency: FrequencyCode
    config: ModelConfig
    n_steps: int
    directional_accuracy: float
    baseline_majority_accuracy: float
    f1_score: float
    brier_score: float
    mean_regime_fstat: float
    mean_regime_duration: float
    mean_log_likelihood_per_obs: float
    composite_reward: float
    top_features: list[str] = Field(default_factory=list)
    steps: list[BacktestStep] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
