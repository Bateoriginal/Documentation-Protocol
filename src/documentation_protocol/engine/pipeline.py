"""Stateless, leak-free Regime Detection + YoY Direction Forecasting Pipeline."""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM
from scipy import stats
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler

from documentation_protocol.schemas import FitResult, ModelConfig


def _average_regime_duration(states: np.ndarray) -> float:
    if len(states) == 0:
        return 0.0
    runs: list[int] = []
    current = states[0]
    length = 1
    for s in states[1:]:
        if s == current:
            length += 1
        else:
            runs.append(length)
            current = s
            length = 1
    runs.append(length)
    return float(np.mean(runs))


def _hmm_num_params(n_states: int, n_features: int, covariance_type: str) -> int:
    trans_and_init = n_states * (n_states - 1) + (n_states - 1)
    means = n_states * n_features
    if covariance_type == "diag":
        cov = n_states * n_features
    elif covariance_type == "spherical":
        cov = n_states
    elif covariance_type == "tied":
        cov = n_features * (n_features + 1) // 2
    else:  # full
        cov = n_states * n_features * (n_features + 1) // 2
    return trans_and_init + means + cov


class RegimeForecastPipeline:
    """Fits feature selection, PCA, Gaussian HMM, and a horizon-h direction forecaster
    strictly on training data so walk-forward evaluation has zero look-ahead bias.
    """

    def __init__(self, config: ModelConfig) -> None:
        self.config = config
        self.selected_features_: list[str] = []
        self.feature_importances_: dict[str, float] = {}
        self.imputer_: SimpleImputer | None = None
        self.scaler_: StandardScaler | None = None
        self.pca_: PCA | None = None
        self.hmm_: GaussianHMM | None = None
        self.state_order_: np.ndarray | None = None
        self.state_pos_rate_: dict[int, float] = {}
        self.classifier_: Any = None
        self.fallback_pos_rate_: float = 0.5
        self.fit_result_: FitResult | None = None

    def _select_features(self, X_imp: pd.DataFrame, y: np.ndarray) -> tuple[list[str], dict[str, float]]:
        cfg = self.config
        cols = X_imp.columns.tolist()

        if cfg.feature_selection == "explicit" and cfg.explicit_features:
            chosen = [c for c in cfg.explicit_features if c in cols]
            if chosen:
                return chosen, {c: 1.0 / len(chosen) for c in chosen}

        if cfg.feature_selection == "all" or len(cols) <= cfg.target_features:
            return cols, {c: 1.0 / max(len(cols), 1) for c in cols}

        # Random Forest Recursive Feature Elimination
        X_curr = X_imp.copy()
        feature_names = cols[:]
        while len(feature_names) > cfg.target_features:
            rf = RandomForestRegressor(
                n_estimators=40,
                max_features="sqrt",
                random_state=cfg.random_state,
                n_jobs=1,
            )
            rf.fit(X_curr.values, y)
            n_drop = min(cfg.rfe_step, len(feature_names) - cfg.target_features)
            drop_idx = np.argsort(rf.feature_importances_)[:n_drop]
            drop_cols = [feature_names[i] for i in drop_idx]
            X_curr = X_curr.drop(columns=drop_cols)
            feature_names = X_curr.columns.tolist()

        final_rf = RandomForestRegressor(
            n_estimators=100,
            max_features="sqrt",
            random_state=cfg.random_state,
            n_jobs=1,
        )
        final_rf.fit(X_curr.values, y)
        imp = dict(
            sorted(
                zip(feature_names, [float(v) for v in final_rf.feature_importances_]),
                key=lambda kv: kv[1],
                reverse=True,
            )
        )
        return list(imp.keys()), imp

    def _fit_pca(self, X_scaled: np.ndarray, y: np.ndarray) -> np.ndarray:
        cfg = self.config
        if cfg.pca_strategy == "none":
            self.pca_ = None
            return X_scaled

        max_k = min(cfg.n_pca_components, X_scaled.shape[1], max(1, X_scaled.shape[0] - 2))
        if cfg.pca_strategy == "static":
            self.pca_ = PCA(n_components=max_k, random_state=cfg.random_state)
            return self.pca_.fit_transform(X_scaled)

        # r2-supervised PCA: pick k in [1..max_k] maximizing adjusted R^2 against y
        full_pca = PCA(n_components=max_k, random_state=cfg.random_state)
        Z_full = full_pca.fit_transform(X_scaled)
        n = len(y)
        best_k = max_k
        best_adj_r2 = -np.inf
        for k in range(1, max_k + 1):
            if n - k - 1 <= 0:
                break
            reg = LinearRegression().fit(Z_full[:, :k], y)
            r2 = reg.score(Z_full[:, :k], y)
            adj_r2 = 1.0 - (1.0 - r2) * (n - 1) / (n - k - 1)
            if adj_r2 > best_adj_r2:
                best_adj_r2 = adj_r2
                best_k = k

        self.pca_ = PCA(n_components=best_k, random_state=cfg.random_state)
        return self.pca_.fit_transform(X_scaled)

    def _transform_macro(self, X_df: pd.DataFrame) -> np.ndarray:
        assert self.imputer_ is not None and self.scaler_ is not None
        X_sub = X_df.reindex(columns=self.selected_features_)
        X_imp = self.imputer_.transform(X_sub.values)
        X_scaled = self.scaler_.transform(X_imp)
        if self.pca_ is not None:
            return self.pca_.transform(X_scaled)
        return X_scaled

    def _reorder_probs(self, probs: np.ndarray) -> np.ndarray:
        assert self.state_order_ is not None
        return probs[:, self.state_order_]

    def _ordered_transition_matrix(self) -> np.ndarray:
        assert self.hmm_ is not None and self.state_order_ is not None
        T = self.hmm_.transmat_
        idx = self.state_order_
        return T[np.ix_(idx, idx)]

    def fit(self, X_macro: pd.DataFrame, y_yoy: pd.Series) -> FitResult:
        cfg = self.config
        n_obs = len(X_macro)
        if n_obs < 12:
            self.fit_result_ = FitResult(succeeded=False, error=f"Too few observations: {n_obs}")
            return self.fit_result_

        # 1. Drop sparse or constant columns strictly on training window
        missing_frac = X_macro.isna().mean()
        valid_cols = [c for c in X_macro.columns if missing_frac[c] <= cfg.max_missing_pct]
        X_clean = X_macro[valid_cols].copy()
        non_const = [c for c in X_clean.columns if X_clean[c].nunique(dropna=True) > 1]
        X_clean = X_clean[non_const]

        if X_clean.shape[1] < 2:
            self.fit_result_ = FitResult(succeeded=False, error="Fewer than 2 valid macro features.")
            return self.fit_result_

        # 2. Median imputation (fit on all surviving cols for RFE, then refit on selected cols)
        pre_imputer = SimpleImputer(strategy="median")
        X_pre_imp = pd.DataFrame(
            pre_imputer.fit_transform(X_clean.values),
            index=X_clean.index,
            columns=X_clean.columns,
        )

        # 3. Feature selection
        y_vals = y_yoy.values.astype(float)
        selected, importances = self._select_features(X_pre_imp, y_vals)
        self.selected_features_ = selected
        self.feature_importances_ = importances

        # 4. Fit imputer + scaler + PCA on selected features
        self.imputer_ = SimpleImputer(strategy="median")
        self.scaler_ = StandardScaler()
        X_sel_imp = self.imputer_.fit_transform(X_clean[selected].values)
        X_scaled = self.scaler_.fit_transform(X_sel_imp)
        Z = self._fit_pca(X_scaled, y_vals)

        # 5. Fit Gaussian HMM across restarts
        best_hmm: GaussianHMM | None = None
        best_ll = -np.inf
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for restart in range(3):
                try:
                    hmm = GaussianHMM(
                        n_components=cfg.n_states,
                        covariance_type=cfg.covariance_type,
                        n_iter=cfg.n_iter,
                        random_state=cfg.random_state + restart,
                    )
                    hmm.fit(Z)
                    ll = float(hmm.score(Z))
                    if np.isfinite(ll) and ll > best_ll:
                        best_ll = ll
                        best_hmm = hmm
                except Exception:
                    continue

        if best_hmm is None:
            self.fit_result_ = FitResult(succeeded=False, error="HMM failed to converge.")
            return self.fit_result_

        self.hmm_ = best_hmm
        raw_states = best_hmm.predict(Z)
        raw_probs = best_hmm.predict_proba(Z)

        # Canonical state ordering by ascending mean YoY revenue growth
        state_means = []
        for s in range(cfg.n_states):
            mask = raw_states == s
            state_means.append(float(np.mean(y_vals[mask])) if mask.any() else float(np.mean(y_vals)))
        self.state_order_ = np.argsort(state_means)
        inv_map = {int(old): int(new) for new, old in enumerate(self.state_order_)}

        states = np.array([inv_map[int(s)] for s in raw_states], dtype=int)
        probs = self._reorder_probs(raw_probs)
        T_ordered = self._ordered_transition_matrix()

        # Regime diagnostics
        counts = [int(np.sum(states == s)) for s in range(cfg.n_states)]
        n_used = sum(1 for c in counts if c > 0)
        avg_dur = _average_regime_duration(states)

        groups = [y_vals[states == s] for s in range(cfg.n_states) if np.sum(states == s) >= 2]
        if len(groups) >= 2:
            f_stat, p_val = stats.f_oneway(*groups)
            f_stat = float(f_stat) if np.isfinite(f_stat) else 0.0
            p_val = float(p_val) if np.isfinite(p_val) else 1.0
        else:
            f_stat, p_val = 0.0, 1.0

        regime_mean_yoy: dict[int, float] = {}
        self.state_pos_rate_ = {}
        overall_pos = float(np.mean(y_vals > 0.0))
        self.fallback_pos_rate_ = overall_pos
        for s in range(cfg.n_states):
            mask = states == s
            if mask.any():
                regime_mean_yoy[s] = float(np.mean(y_vals[mask]))
                self.state_pos_rate_[s] = float(np.mean(y_vals[mask] > 0.0))
            else:
                regime_mean_yoy[s] = float(np.mean(y_vals))
                self.state_pos_rate_[s] = overall_pos

        # 6. Fit horizon-h binary direction forecaster: features(t) -> I(y_{t+h} > 0)
        h = cfg.forecast_horizon
        self.classifier_ = None
        if cfg.forecaster_type != "regime_mean" and n_obs > h + 4:
            T_h = np.linalg.matrix_power(T_ordered, h)
            proj_probs = probs[:-h] @ T_h
            X_clf = np.column_stack([proj_probs, Z[:-h], y_vals[:-h]])
            y_dir = (y_vals[h:] > 0.0).astype(int)

            if len(np.unique(y_dir)) >= 2:
                if cfg.forecaster_type == "logistic":
                    clf = LogisticRegression(C=0.5, max_iter=500, random_state=cfg.random_state)
                else:
                    clf = RandomForestClassifier(
                        n_estimators=100,
                        max_depth=4,
                        random_state=cfg.random_state,
                        n_jobs=1,
                    )
                clf.fit(X_clf, y_dir)
                self.classifier_ = clf

        n_params = _hmm_num_params(cfg.n_states, Z.shape[1], cfg.covariance_type)
        bic = float(-2.0 * best_ll + n_params * np.log(n_obs))

        self.fit_result_ = FitResult(
            succeeded=True,
            n_observations=n_obs,
            selected_features=selected,
            feature_importances=importances,
            n_states=cfg.n_states,
            n_regimes_used=n_used,
            regime_counts=counts,
            log_likelihood=best_ll,
            bic=bic,
            avg_regime_duration=avg_dur,
            regime_revenue_fstat=f_stat,
            regime_revenue_pvalue=p_val,
            transition_matrix=[[float(v) for v in row] for row in T_ordered],
            regime_mean_yoy=regime_mean_yoy,
        )
        return self.fit_result_

    def predict_next(
        self,
        X_history_up_to_t: pd.DataFrame,
        last_yoy: float,
        horizon: int | None = None,
    ) -> dict[str, float | int]:
        """Predict regime and YoY direction at t + horizon using observations up to t."""
        if self.hmm_ is None or self.state_order_ is None:
            raise RuntimeError("Pipeline must be fitted before calling predict_next().")

        h = horizon if horizon is not None else self.config.forecast_horizon
        Z_hist = self._transform_macro(X_history_up_to_t)
        raw_probs = self.hmm_.predict_proba(Z_hist)
        p_t = self._reorder_probs(raw_probs)[-1]  # posterior at time t

        T_ordered = self._ordered_transition_matrix()
        T_h = np.linalg.matrix_power(T_ordered, h)
        p_future = p_t @ T_h
        p_future = p_future / np.sum(p_future)

        pred_regime = int(np.argmax(p_future))
        regime_conf = float(np.max(p_future))

        if self.classifier_ is not None:
            x_feat = np.concatenate([p_future, Z_hist[-1], [float(last_yoy)]]).reshape(1, -1)
            prob_pos = float(self.classifier_.predict_proba(x_feat)[0, 1])
        else:
            # Regime-weighted expected probability of positive YoY growth
            prob_pos = float(
                sum(p_future[s] * self.state_pos_rate_.get(s, self.fallback_pos_rate_) for s in range(len(p_future)))
            )

        pred_dir = 1 if prob_pos >= 0.5 else 0
        return {
            "predicted_regime": pred_regime,
            "regime_confidence": regime_conf,
            "predicted_direction": pred_dir,
            "predicted_prob_positive": prob_pos,
        }
