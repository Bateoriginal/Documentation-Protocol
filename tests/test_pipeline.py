"""Synthetic end-to-end tests for Documentation Protocol (no external data required)."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from documentation_protocol.engine import RegimeForecastPipeline, run_walk_forward_backtest
from documentation_protocol.schemas import CustomerProfile, DataSourceConfig, MacroSourceConfig, ModelConfig
from documentation_protocol.time_utils import align_macro_to_target_dates, compute_yoy_growth


class TestDocumentationProtocol(unittest.TestCase):
    def test_frequency_agnostic_alignment_no_lookahead(self) -> None:
        # Monthly macro series with monotonically increasing values
        macro_dates = pd.date_range("2020-01-31", periods=24, freq="ME")
        macro_df = pd.DataFrame({"m1": np.arange(1.0, 25.0)}, index=macro_dates)

        # Fiscal quarterly dates ending Jan/Apr/Jul/Oct
        q_dates = pd.DatetimeIndex(["2020-04-30", "2020-07-31", "2020-10-31", "2021-01-31"])
        aligned_q = align_macro_to_target_dates(macro_df, q_dates, freq="Q", aggregation="mean")
        # For 2020-07-31, trailing quarter is May(5), Jun(6), Jul(7) -> mean = 6.0
        self.assertAlmostEqual(float(aligned_q.loc["2020-07-31", "m1"]), 6.0, places=5)

        # Weekly target dates against monthly macro -> backward point-in-time lookup
        w_dates = pd.DatetimeIndex(["2020-02-14", "2020-03-01", "2020-04-05"])
        aligned_w = align_macro_to_target_dates(macro_df, w_dates, freq="W")
        # On 2020-02-14, latest available month-end is 2020-01-31 (value 1.0), NOT Feb (2.0)
        self.assertAlmostEqual(float(aligned_w.loc["2020-02-14", "m1"]), 1.0, places=5)
        self.assertAlmostEqual(float(aligned_w.loc["2020-03-01", "m1"]), 2.0, places=5)

    def test_yoy_growth_frequencies(self) -> None:
        s = pd.Series([100.0] * 12 + [110.0] * 12)
        yoy_m = compute_yoy_growth(s, "M")
        self.assertTrue(pd.isna(yoy_m.iloc[11]))
        self.assertAlmostEqual(float(yoy_m.iloc[12]), 10.0, places=5)

    def test_walk_forward_backtest_synthetic(self) -> None:
        rng = np.random.default_rng(42)
        n_months = 180
        m_dates = pd.date_range("2010-01-31", periods=n_months, freq="ME")

        # Create a 2-regime latent process (expansion vs slowdown)
        regime = np.array([1 if (i // 24) % 2 == 0 else 0 for i in range(n_months)])
        macro_data = {"date": [d.strftime("%Y-%m") for d in m_dates]}
        for j in range(12):
            signal = 2.0 * regime if j < 4 else 0.0
            macro_data[f"ind_{j}"] = signal + rng.normal(0.0, 0.5, size=n_months)
        macro_df = pd.DataFrame(macro_data)

        # Quarterly revenue driven by the latent regime
        q_dates = pd.date_range("2010-03-31", periods=60, freq="QE")
        q_regime = regime[2::3][: len(q_dates)]
        rev = [100.0]
        for i in range(1, len(q_dates)):
            growth = 0.03 if q_regime[i] == 1 else -0.02
            rev.append(rev[-1] * (1.0 + growth + rng.normal(0.0, 0.005)))
        target_df = pd.DataFrame({"date": q_dates, "revenue": rev})

        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            macro_path = tmp / "macro.csv"
            target_path = tmp / "target.csv"
            macro_df.to_csv(macro_path, index=False)
            target_df.to_csv(target_path, index=False)

            profile = CustomerProfile(
                customer_id="synth",
                product_id="quarterly",
                display_name="Synthetic Retailer",
                sector_tags=["synthetic"],
                frequency="Q",
                data_source=DataSourceConfig(adapter="generic_csv", path=str(target_path)),
                macro_source=MacroSourceConfig(path=str(macro_path)),
                default_config=ModelConfig(
                    feature_selection="rfe",
                    target_features=6,
                    pca_strategy="static",
                    n_pca_components=2,
                    n_states=2,
                    forecast_horizon=1,
                    forecaster_type="logistic",
                ),
            )

            report = run_walk_forward_backtest(profile, test_periods=8, min_train_obs=20)
            self.assertEqual(report.n_steps, 8)
            self.assertGreaterEqual(report.directional_accuracy, 0.5)
            self.assertGreaterEqual(report.composite_reward, 0.0)
            self.assertLessEqual(report.composite_reward, 1.0)


if __name__ == "__main__":
    unittest.main()
