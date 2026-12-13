"""
Automated Champion/Challenger Continuous Training (CT) Promotion Gate.

Evaluates newly trained volatility forecasters on a strictly chronological,
purged validation split (21-day purge gap) before allowing promotion.
Automatically rejects degraded retrains and falls back to the 3-feature
econometric Log-HAR baseline if model performance degrades by more than 5%.
"""

from __future__ import annotations

import json
import os
import subprocess
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from src.forecasting.volatility_model import (
    ALL_FEATURES,
    VolatilityRiskModel,
    diebold_mariano_test,
    qlike_loss,
    qlike_pointwise,
    r2_log_vol,
)


def _get_git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        return out or "unknown"
    except Exception:
        return "unknown"


def _daily_mean_loss(dates: pd.Series, pointwise_loss: np.ndarray) -> pd.Series:
    """Aggregate pointwise loss to one scalar per date so DM tests do not inflate N."""
    tmp = pd.DataFrame({"date": pd.to_datetime(dates), "loss": pointwise_loss})
    return tmp.groupby("date", sort=True)["loss"].mean()


class ModelPromotionGate:
    """
    Champion/Challenger CT gate with purged validation and JSON model registry.
    """

    def __init__(
        self,
        champion_path: str = "models/vol_risk_model.joblib",
        registry_path: str = "models/model_registry.json",
        horizon: int = 21,
        purge_days: int = 21,
        val_days: int = 126,
        fallback_degradation_pct: float = 0.05,
        ridge_alpha: float = 25.0,
    ) -> None:
        self.champion_path = champion_path
        self.registry_path = registry_path
        self.horizon = int(horizon)
        self.purge_days = int(purge_days)
        self.val_days = int(val_days)
        self.fallback_degradation_pct = float(fallback_degradation_pct)
        self.ridge_alpha = float(ridge_alpha)

    def load_registry(self) -> Dict[str, Any]:
        if os.path.exists(self.registry_path):
            with open(self.registry_path, "r") as f:
                return json.load(f)
        return {"active_champion": None, "history": []}

    def _save_registry(self, registry: Dict[str, Any]) -> None:
        os.makedirs(os.path.dirname(os.path.abspath(self.registry_path)), exist_ok=True)
        with open(self.registry_path, "w") as f:
            json.dump(registry, f, indent=2)

    def evaluate_and_promote(
        self,
        panel_df: pd.DataFrame,
        target_col: str = "fwd_vol_21d",
        date_col: str = "date",
        challenger_model: Optional[VolatilityRiskModel] = None,
        dry_run: bool = False,
    ) -> Dict[str, Any]:
        """
        Run the purged Champion/Challenger gate on a multi-asset or single-asset panel.

        Args:
            panel_df: DataFrame containing `date_col`, ALL_FEATURES, and `target_col`.
            target_col: Forward realized annualized volatility column name.
            date_col: Date column name.
            challenger_model: Optional pre-configured/pre-fitted challenger (used in tests
                to verify rejection/fallback behavior). If None, trains fresh Ridge_HAR_X.
            dry_run: If True, evaluates and returns the decision record without writing files.

        Returns:
            Model card / promotion decision dictionary.
        """
        df = panel_df.copy()
        df[date_col] = pd.to_datetime(df[date_col])
        req_cols = list(ALL_FEATURES) + [target_col]
        valid_mask = np.isfinite(df[target_col].to_numpy(dtype=float)) & (df[target_col].to_numpy(dtype=float) > 0)
        for col in ALL_FEATURES:
            valid_mask &= np.isfinite(df[col].to_numpy(dtype=float))
        df = df.loc[valid_mask].sort_values(date_col).reset_index(drop=True)

        unique_dates = np.sort(df[date_col].unique())
        min_required_dates = self.val_days + self.purge_days + 40
        if len(unique_dates) < min_required_dates:
            raise ValueError(
                f"Insufficient chronological history: need at least {min_required_dates} unique dates, "
                f"got {len(unique_dates)}"
            )

        val_start_date = unique_dates[-self.val_days]
        train_end_idx = len(unique_dates) - self.val_days - self.purge_days - 1
        train_end_date = unique_dates[train_end_idx]

        train_df = df[df[date_col] <= train_end_date]
        val_df = df[df[date_col] >= val_start_date]

        if len(train_df) < 50 or len(val_df) < 20:
            raise ValueError(f"Insufficient split sizes: train={len(train_df)}, val={len(val_df)}")

        # 1. Fit econometric Log-HAR safety baseline on train_df
        baseline_har = VolatilityRiskModel(model_type="log_har", alpha=1.0, horizon=self.horizon)
        baseline_har.fit(train_df[ALL_FEATURES], train_df[target_col].to_numpy(dtype=float))
        pred_har = baseline_har.predict_volatility(val_df[ALL_FEATURES])
        y_val = val_df[target_col].to_numpy(dtype=float)
        baseline_qlike = qlike_loss(y_val, pred_har)
        baseline_r2 = r2_log_vol(y_val, pred_har)

        # 2. Fit (or use provided) Challenger on train_df
        if challenger_model is None:
            challenger = VolatilityRiskModel(
                model_type="ridge_har_x",
                alpha=self.ridge_alpha,
                horizon=self.horizon,
            )
            challenger.fit(train_df[ALL_FEATURES], train_df[target_col].to_numpy(dtype=float))
        else:
            challenger = challenger_model
            if not challenger.is_fitted:
                challenger.fit(train_df[ALL_FEATURES], train_df[target_col].to_numpy(dtype=float))

        pred_chall = challenger.predict_volatility(val_df[ALL_FEATURES])
        chall_qlike = qlike_loss(y_val, pred_chall)
        chall_r2 = r2_log_vol(y_val, pred_chall)

        # Date-aggregated Newey-West HAC Diebold-Mariano test vs Log-HAR
        loss_har_daily = _daily_mean_loss(val_df[date_col], qlike_pointwise(y_val, pred_har))
        loss_chall_daily = _daily_mean_loss(val_df[date_col], qlike_pointwise(y_val, pred_chall))
        dm_vs_har = diebold_mariano_test(
            loss_har_daily.to_numpy(dtype=float),
            loss_chall_daily.to_numpy(dtype=float),
            h=self.horizon,
        )

        # 3. Evaluate existing Champion on the exact same purged validation slice
        existing_champion: Optional[VolatilityRiskModel] = None
        champ_qlike: Optional[float] = None
        champ_r2: Optional[float] = None
        champ_type: Optional[str] = None
        if os.path.exists(self.champion_path):
            try:
                existing_champion = VolatilityRiskModel.load(self.champion_path)
                pred_champ = existing_champion.predict_volatility(val_df[ALL_FEATURES])
                champ_qlike = qlike_loss(y_val, pred_champ)
                champ_r2 = r2_log_vol(y_val, pred_champ)
                champ_type = existing_champion.model_type
            except Exception:
                existing_champion = None

        # 4. Champion/Challenger + Fallback decision rule
        fallback_ceiling = baseline_qlike * (1.0 + self.fallback_degradation_pct)
        deploy_model: Optional[VolatilityRiskModel] = None

        if existing_champion is None:
            if chall_qlike <= fallback_ceiling:
                decision = "INITIAL_PROMOTE"
                active_type = challenger.model_type
                reason = (
                    f"Initial seed promoted {active_type} "
                    f"(val QLIKE={chall_qlike:.5f} vs Log-HAR={baseline_qlike:.5f})."
                )
                deploy_model = self._refit_full(df, target_col, model_type=active_type)
            else:
                decision = "FALLBACK_LOG_HAR"
                active_type = "log_har"
                reason = (
                    f"Initial challenger degraded >{self.fallback_degradation_pct:.0%} vs Log-HAR "
                    f"({chall_qlike:.5f} > {fallback_ceiling:.5f}); deployed Log-HAR fallback."
                )
                deploy_model = self._refit_full(df, target_col, model_type="log_har")
        else:
            assert champ_qlike is not None
            best_non_fallback = min(chall_qlike, champ_qlike)
            if best_non_fallback > fallback_ceiling:
                decision = "FALLBACK_LOG_HAR"
                active_type = "log_har"
                reason = (
                    f"Both challenger ({chall_qlike:.5f}) and champion ({champ_qlike:.5f}) "
                    f"exceeded Log-HAR safety ceiling ({fallback_ceiling:.5f}); triggered Log-HAR fallback."
                )
                deploy_model = self._refit_full(df, target_col, model_type="log_har")
            elif chall_qlike < champ_qlike:
                decision = "PROMOTED"
                active_type = challenger.model_type
                reason = (
                    f"Challenger beat champion on purged validation "
                    f"(QLIKE {chall_qlike:.5f} < {champ_qlike:.5f}, R2={chall_r2:.4f})."
                )
                # If caller injected a custom fitted challenger (e.g. in tests), deploy it directly
                # unless it was trained internally by the gate, in which case refit on full history
                if challenger_model is None:
                    deploy_model = self._refit_full(df, target_col, model_type=active_type)
                else:
                    deploy_model = challenger
            else:
                decision = "REJECTED"
                active_type = champ_type or "ridge_har_x"
                reason = (
                    f"Retained existing champion: challenger did not beat champion "
                    f"(challenger QLIKE={chall_qlike:.5f} >= champion QLIKE={champ_qlike:.5f})."
                )
                deploy_model = None

        record: Dict[str, Any] = {
            "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "git_sha": _get_git_sha(),
            "decision": decision,
            "active_model_type": active_type,
            "train_start": str(pd.Timestamp(train_df[date_col].min()).date()),
            "train_end": str(pd.Timestamp(train_end_date).date()),
            "val_start": str(pd.Timestamp(val_start_date).date()),
            "val_end": str(pd.Timestamp(val_df[date_col].max()).date()),
            "purge_days": self.purge_days,
            "n_train_rows": int(len(train_df)),
            "n_val_rows": int(len(val_df)),
            "challenger_qlike": round(float(chall_qlike), 6),
            "champion_qlike": round(float(champ_qlike), 6) if champ_qlike is not None else None,
            "baseline_log_har_qlike": round(float(baseline_qlike), 6),
            "challenger_r2_log_vol": round(float(chall_r2), 4),
            "champion_r2_log_vol": round(float(champ_r2), 4) if champ_r2 is not None else None,
            "baseline_r2_log_vol": round(float(baseline_r2), 4),
            "dm_vs_log_har_stat": round(float(dm_vs_har["dm_stat"]), 3),
            "dm_vs_log_har_p_value": round(float(dm_vs_har["p_value"]), 6),
            "reason": reason,
        }

        if not dry_run:
            if deploy_model is not None:
                deploy_model.metadata["gate_record"] = record
                deploy_model.save(self.champion_path)
            registry = self.load_registry()
            try:
                rel_artifact = os.path.relpath(self.champion_path, os.getcwd())
                if rel_artifact.startswith(".."):
                    rel_artifact = os.path.basename(self.champion_path)
            except Exception:
                rel_artifact = self.champion_path

            registry["active_champion"] = {
                "artifact_path": rel_artifact,
                "model_type": active_type,
                "updated_at_utc": record["timestamp_utc"],
                "last_decision": decision,
                "val_qlike": record["challenger_qlike"]
                if decision in ("INITIAL_PROMOTE", "PROMOTED")
                else (
                    record["baseline_log_har_qlike"]
                    if decision == "FALLBACK_LOG_HAR"
                    else record["champion_qlike"]
                ),
                "val_r2_log_vol": record["challenger_r2_log_vol"]
                if decision in ("INITIAL_PROMOTE", "PROMOTED")
                else (
                    record["baseline_r2_log_vol"]
                    if decision == "FALLBACK_LOG_HAR"
                    else record["champion_r2_log_vol"]
                ),
                "git_sha": record["git_sha"],
            }
            history: List[Dict[str, Any]] = list(registry.get("history", []))
            history.append(record)
            registry["history"] = history[-50:]
            self._save_registry(registry)

        return record

    def _refit_full(
        self,
        df: pd.DataFrame,
        target_col: str,
        model_type: str,
    ) -> VolatilityRiskModel:
        alpha = self.ridge_alpha if model_type == "ridge_har_x" else 1.0
        model = VolatilityRiskModel(model_type=model_type, alpha=alpha, horizon=self.horizon)
        model.fit(df[ALL_FEATURES], df[target_col].to_numpy(dtype=float))
        return model
