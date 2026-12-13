"""
ML Predictor for Paper Trader

Uses the trained XGBRegressor to predict expected next-day returns.
Outputs:
  - Expected return (float): Predicted percentage return
  - Signal: BUY/SELL/HOLD based on return magnitude thresholds
"""

import joblib
import pandas as pd
import numpy as np
import os
from src.features.indicators import generate_features, FEATURE_COLUMNS

MODEL_PATH = "models"
MODEL_FILE = os.path.join(MODEL_PATH, "xgb_model.joblib")
MODEL_JSON = os.path.join(MODEL_PATH, "xgb_model.json")
METADATA_FILE = os.path.join(MODEL_PATH, "model_metadata.json")

# Quant Standard: Expected prediction range for returns
PREDICTION_MIN = -0.20  # -20% return
PREDICTION_MAX = 0.20   # +20% return


class Predictor:
    """
    Predicts expected returns using trained XGBoost regression model.
    
    The model was trained to predict next-day percentage returns.
    Higher predicted returns → Stronger BUY signal
    Lower (negative) predicted returns → SELL signal
    
    Quant Standards:
    - Loads from portable JSON format (preferred) or legacy pickle
    - Validates predictions are in expected range
    - Logs warnings if model outputs are suspicious
    """
    
    def __init__(self):
        self.model = None
        self.is_regression = True  # Phase 3: regression model
        self.selected_features = FEATURE_COLUMNS  # Default: use all features
        self.metadata = None
        self.prediction_bounds = (PREDICTION_MIN, PREDICTION_MAX)
        
        # Try JSON format first (portable), then fall back to pickle
        if os.path.exists(MODEL_JSON):
            self._load_from_json()
        elif os.path.exists(MODEL_FILE):
            self._load_from_pickle()
        else:
            print("⚠️ Warning: No model found. Run training first.")
    
    def _load_from_json(self):
        """Load model from portable XGBoost JSON format using Booster directly.
        
        Uses Booster instead of XGBRegressor for more reliable cross-version loading.
        """
        import json
        import xgboost as xgb
        
        # Load model using Booster directly (more reliable than XGBRegressor wrapper)
        self._booster = xgb.Booster()
        self._booster.load_model(MODEL_JSON)
        self._use_booster = True  # Flag to use Booster for predictions
        
        # Also create an XGBRegressor wrapper for compatibility
        self.model = xgb.XGBRegressor()
        self.model._Booster = self._booster
        
        # Load metadata
        if os.path.exists(METADATA_FILE):
            with open(METADATA_FILE, 'r') as f:
                self.metadata = json.load(f)
            self.selected_features = self.metadata.get('selected_features', FEATURE_COLUMNS)
            
            # Set prediction bounds from training stats
            pred_stats = self.metadata.get('prediction_stats', {})
            expected_range = pred_stats.get('expected_range', [-0.10, 0.10])
            self.prediction_bounds = tuple(expected_range)
            
            print("Loaded XGBoost model (JSON/Booster format).")
            print(f"   Selected features: {len(self.selected_features)}/{len(FEATURE_COLUMNS)}")
            tsamp = self.metadata.get('training_samples')
            tsamp_str = f"{int(tsamp):,}" if isinstance(tsamp, (int, float)) else "unknown"
            print(f"   Training samples: {tsamp_str}")
            print(f"   Expected prediction range: [{expected_range[0]:.2f}, {expected_range[1]:.2f}]")
        else:
            print(f"✅ Loaded XGBoost model (JSON format, no metadata).")

    
    def _load_from_pickle(self):
        """Load model from legacy pickle format."""
        model_data = joblib.load(MODEL_FILE)
        
        # Handle new model format with metadata
        if isinstance(model_data, dict) and 'model' in model_data:
            self.model = model_data['model']
            self.selected_features = model_data.get('selected_features', FEATURE_COLUMNS)
            print(f"✅ Loaded XGBoost regression model (pickle).")
            print(f"   Selected features: {len(self.selected_features)}/{len(FEATURE_COLUMNS)}")
        else:
            # Legacy format: model only
            self.model = model_data
            print("✅ Loaded XGBoost regression model (legacy pickle).")
        
        # Detect model type
        if hasattr(self.model, 'predict_proba'):
            self.is_regression = False
            print("   (Legacy classification model detected)")

    
    def predict(self, df):
        """
        Predicts expected return for the latest data point.
        
        Args:
            df: Raw OHLCV DataFrame (at least 200 rows for SMA_200)
            
        Returns:
            float: Expected next-day return (as decimal, e.g., 0.02 = 2%)
                   For legacy classifier: returns probability of up move
        """
        if self.model is None:
            return 0.0  # Neutral
        
        # Generate features (no target for inference)
        processed_df = generate_features(df, include_target=False)
        
        if processed_df.empty:
            return 0.0
        
        # Extract features for the latest date (use selected features only)
        try:
            last_row = processed_df.iloc[[-1]][self.selected_features]
        except KeyError as e:
            print(f"⚠️ Missing feature columns: {e}")
            return 0.0
        
        if self.is_regression:
            # Regression model: predict expected return
            # Use Booster directly if available (more reliable)
            if hasattr(self, '_use_booster') and self._use_booster:
                import xgboost as xgb
                dmatrix = xgb.DMatrix(last_row)
                prediction = self._booster.predict(dmatrix)[0]
            else:
                prediction = self.model.predict(last_row)[0]
            
            # Quant Standard: Sanity check on predictions
            # Expected returns should be in reasonable range (-20% to +20%)
            min_bound, max_bound = self.prediction_bounds
            if prediction < min_bound or prediction > max_bound:
                print(f"⚠️ SANITY CHECK FAILED: Prediction {prediction:.4f} outside expected range [{min_bound}, {max_bound}]")
                print(f"   This may indicate model corruption or version mismatch.")
                print(f"   Clamping to bounds.")
                prediction = max(min_bound, min(max_bound, prediction))
            
            return float(prediction)
        else:
            # Legacy classifier: return probability of up move
            proba = self.model.predict_proba(last_row)[0][1]
            return float(proba)


    
    def predict_with_signal(self, df, buy_threshold=0.005, sell_threshold=-0.005):
        """
        Predicts expected return and generates trading signal.
        
        Thresholds:
            - BUY: Expected return > buy_threshold (default: 0.5%)
            - SELL: Expected return < sell_threshold (default: -0.5%)
            - HOLD: Otherwise
            
        Args:
            df: Raw OHLCV DataFrame
            buy_threshold: Minimum expected return to trigger BUY
            sell_threshold: Maximum expected return to trigger SELL
            
        Returns:
            Tuple of (signal, expected_return, confidence)
        """
        expected_return = self.predict(df)
        
        # For legacy classifier, convert probability to return-like scale
        if not self.is_regression:
            # Map 0.5-1.0 → 0-0.02 and 0-0.5 → -0.02-0
            expected_return = (expected_return - 0.5) * 0.04
        
        # Generate signal with confidence
        if expected_return > buy_threshold:
            signal = 'BUY'
            confidence = min(expected_return / 0.02, 1.0)  # Scale to 0-1
        elif expected_return < sell_threshold:
            signal = 'SELL'
            confidence = min(abs(expected_return) / 0.02, 1.0)
        else:
            signal = 'HOLD'
            confidence = 1.0 - abs(expected_return) / buy_threshold
        
        return signal, expected_return, confidence
    
    def predict_batch(self, data_dict):
        """
        Predict expected returns for multiple tickers.
        
        Args:
            data_dict: Dictionary of {ticker: OHLCV DataFrame}
            
        Returns:
            Dictionary of {ticker: expected_return}
        """
        predictions = {}
        
        for ticker, df in data_dict.items():
            try:
                predictions[ticker] = self.predict(df)
            except Exception as e:
                print(f"⚠️ Prediction failed for {ticker}: {e}")
                predictions[ticker] = 0.0
        
        return predictions


# ==================== ENSEMBLE PREDICTOR (Phase 3.6) ====================

ENSEMBLE_FILE = os.path.join(MODEL_PATH, "xgb_ensemble.joblib")


class EnsemblePredictor:
    """
    Multi-horizon ensemble predictor for more stable signals.
    
    Blends predictions from 1-day, 5-day, and 20-day models:
    - 1-day: 50% weight (responsive to short-term moves)
    - 5-day: 30% weight (weekly trend)
    - 20-day: 20% weight (monthly direction)
    
    Also integrates with RegimeDetector for position size adjustments.
    """
    
    def __init__(self):
        self.ensemble = None
        self.models = {}
        self.selected_features = {}
        self.weights = {}
        self.all_features = FEATURE_COLUMNS
        
        # Load ensemble
        if os.path.exists(ENSEMBLE_FILE):
            self.ensemble = joblib.load(ENSEMBLE_FILE)
            self.models = self.ensemble.get('models', {})
            self.selected_features = self.ensemble.get('selected_features', {})
            self.weights = self.ensemble.get('weights', {1: 0.5, 5: 0.3, 20: 0.2})
            self.all_features = self.ensemble.get('all_features', FEATURE_COLUMNS)
            
            print("✅ Loaded multi-horizon ensemble model.")
            print(f"   Horizons: {list(self.models.keys())}")
            print(f"   Weights: {list(self.weights.values())}")
        elif os.path.exists(MODEL_FILE):
            # Fallback to single model
            print("⚠️ No ensemble found, falling back to single model.")
            model_data = joblib.load(MODEL_FILE)
            if isinstance(model_data, dict) and 'model' in model_data:
                self.models = {1: model_data['model']}
                self.selected_features = {1: model_data.get('selected_features', FEATURE_COLUMNS)}
                self.weights = {1: 1.0}
            else:
                self.models = {1: model_data}
                self.selected_features = {1: FEATURE_COLUMNS}
                self.weights = {1: 1.0}
        else:
            print("⚠️ Warning: No model found. Run training first.")
    
    def predict(self, df):
        """
        Predict using ensemble (weighted average of horizons).
        
        Each horizon's prediction is normalized to daily return
        before blending.
        
        Args:
            df: Raw OHLCV DataFrame
            
        Returns:
            Blended expected return (float)
        """
        if not self.models:
            return 0.0
        
        # Generate features once
        processed_df = generate_features(df, include_target=False)
        if processed_df.empty:
            return 0.0
        # Guard against silent stale-bar inference if the latest bar had NaN/inf features
        if len(df) > 0 and processed_df.index[-1] != df.index[-1]:
            return 0.0
        
        predictions = {}
        active_weights = {}
        
        for horizon, model in self.models.items():
            features = self.selected_features.get(horizon, self.all_features)
            try:
                last_row = processed_df.iloc[[-1]][features]
                if last_row.isna().any().any() or np.isinf(last_row.values).any():
                    continue
                pred = float(model.predict(last_row)[0])
                if np.isnan(pred) or np.isinf(pred):
                    continue
                # CAGR-consistent daily normalization: (1 + pred)^(1/h) - 1
                clipped_pred = max(pred, -0.95)
                daily_pred = (1.0 + clipped_pred) ** (1.0 / float(horizon)) - 1.0
                daily_pred = float(np.clip(daily_pred, PREDICTION_MIN, PREDICTION_MAX))
                predictions[horizon] = daily_pred
                active_weights[horizon] = float(self.weights.get(horizon, 0.0))
            except Exception as e:
                print(f"   Warning: {horizon}-day prediction failed: {e}")

        if not predictions:
            return 0.0

        total_weight = sum(active_weights.values())
        if total_weight <= 0:
            return float(np.mean(list(predictions.values())))

        # Renormalize across successful horizons so failed horizons never bias score toward 0
        blended = sum(
            predictions[h] * (active_weights[h] / total_weight)
            for h in predictions.keys()
        )
        
        return float(np.clip(blended, PREDICTION_MIN, PREDICTION_MAX))
    
    def predict_with_regime(self, df, vix_value=None):
        """
        Predict with regime-adjusted position sizing.
        
        Args:
            df: Raw OHLCV DataFrame
            vix_value: Current VIX (if None, fetched from FRED)
            
        Returns:
            Dict with prediction, regime info, and adjusted signal
        """
        from src.trading.regime import RegimeDetector
        from src.data.macro import get_current_vix
        
        # Get VIX if not provided
        if vix_value is None:
            vix_value = get_current_vix()
        
        detector = RegimeDetector()
        regime_info = detector.get_regime_info(vix_value)
        
        # Get base prediction
        expected_return = self.predict(df)
        
        # Apply regime multiplier
        multiplier = regime_info['multiplier']
        adjusted_return = expected_return * multiplier if expected_return > 0 else expected_return
        
        # Generate signal
        if adjusted_return > 0.005:
            signal = 'BUY'
        elif expected_return < -0.005:
            signal = 'SELL'
        else:
            signal = 'HOLD'
        
        # Override to HOLD in crisis
        if regime_info['regime'] == 'CRISIS' and signal == 'BUY':
            signal = 'HOLD'
        
        return {
            'expected_return': expected_return,
            'adjusted_return': adjusted_return,
            'signal': signal,
            'regime': regime_info['regime'],
            'vix': vix_value,
            'position_multiplier': multiplier
        }
    
    def predict_batch(self, data_dict, vix_value=None):
        """
        Predict for multiple tickers with regime awareness.
        
        Args:
            data_dict: Dictionary of {ticker: OHLCV DataFrame}
            vix_value: Current VIX (shared across all predictions)
            
        Returns:
            Dictionary of {ticker: prediction_info}
        """
        from src.data.macro import get_current_vix
        
        if vix_value is None:
            vix_value = get_current_vix()
        
        predictions = {}
        
        for ticker, df in data_dict.items():
            try:
                predictions[ticker] = self.predict_with_regime(df, vix_value)
            except Exception as e:
                print(f"⚠️ Prediction failed for {ticker}: {e}")
                predictions[ticker] = {
                    'expected_return': 0.0,
                    'adjusted_return': 0.0,
                    'signal': 'HOLD',
                    'regime': 'NORMAL',
                    'vix': vix_value,
                    'position_multiplier': 1.0
                }
        
        return predictions
