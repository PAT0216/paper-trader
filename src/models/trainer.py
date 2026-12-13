"""
ML Training Pipeline with Proper Time-Series Cross-Validation

Key improvements over previous version:
1. Uses TimeSeriesSplit for walk-forward validation (no data leakage)
2. XGBRegressor predicts return magnitude (not just direction)
3. Target creation is separate from feature generation
4. Reports metrics across all CV folds for robustness
5. Dynamic noise-based feature selection (Phase 3.7)
"""

from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import spearmanr
import matplotlib.pyplot as plt
import numpy as np
import os
import joblib
import pandas as pd
import xgboost as xgb

from src.features.indicators import generate_features, create_target, FEATURE_COLUMNS

MODEL_PATH = "models"
MODEL_FILE = os.path.join(MODEL_PATH, "xgb_model.joblib")
RESULTS_LIVE_DIR = "results/live"  # Training/live metrics go here
RESULTS_BACKTEST_DIR = "results/backtest"  # Backtest results go here

# Number of random noise features to use as baseline
N_NOISE_FEATURES = 5


def purged_date_splits(dates, n_splits: int = 5, purge_days: int = 1, embargo_days: int = 0):
    """
    Generate walk-forward (train_idx, test_idx) splits strictly by unique sorted calendar dates
    with a purge + embargo gap so multi-ticker panel rows on the same date never straddle
    train/test and multi-day forward targets never overlap validation labels.

    Guarantees: max(dates[train_idx]) < min(dates[test_idx]) with at least
    (purge_days + embargo_days) unique trading dates removed from the tail of each train window.
    """
    date_arr = pd.to_datetime(dates)
    unique_dates = np.array(sorted(pd.unique(date_arr)))
    n_dates = len(unique_dates)
    gap = max(int(purge_days), 0) + max(int(embargo_days), 0)

    if n_dates < n_splits + 2:
        raise ValueError(f"Not enough unique dates ({n_dates}) for {n_splits} purged splits")

    fold_size = n_dates // (n_splits + 1)
    if fold_size < 1:
        raise ValueError(f"Fold size too small for {n_dates} dates and {n_splits} splits")

    splits = []
    for k in range(1, n_splits + 1):
        test_start_pos = k * fold_size
        test_end_pos = (k + 1) * fold_size if k < n_splits else n_dates
        train_end_pos = test_start_pos - gap
        if train_end_pos <= 0 or test_start_pos >= test_end_pos:
            continue

        train_cutoff = unique_dates[train_end_pos - 1]
        test_start = unique_dates[test_start_pos]
        test_end = unique_dates[test_end_pos - 1]

        train_idx = np.where(date_arr <= train_cutoff)[0]
        test_idx = np.where((date_arr >= test_start) & (date_arr <= test_end))[0]
        if len(train_idx) > 0 and len(test_idx) > 0:
            splits.append((train_idx, test_idx))

    if not splits:
        raise ValueError(
            f"Purged split produced 0 valid folds (n_dates={n_dates}, n_splits={n_splits}, gap={gap})"
        )

    return splits


def select_features_better_than_noise(X, y, feature_names, n_noise=N_NOISE_FEATURES):
    """
    Train a quick model with real features + random noise to identify
    which features have importance greater than random baseline.
    
    This is a robust feature selection method that automatically adapts
    to changing market conditions.
    
    Args:
        X: Feature matrix (n_samples, n_features)
        y: Target vector
        feature_names: List of feature names corresponding to X columns
        n_noise: Number of random noise features to add
        
    Returns:
        List of feature names that beat random noise baseline
    """
    # Add random noise features
    np.random.seed(42)  # Fixed seed for reproducible feature selection
    noise = np.random.randn(len(X), n_noise)
    X_with_noise = np.hstack([X, noise])
    
    noise_names = [f'NOISE_{i}' for i in range(n_noise)]
    all_names = list(feature_names) + noise_names
    
    # Train quick model
    model = xgb.XGBRegressor(
        n_estimators=50, 
        learning_rate=0.1, 
        max_depth=4, 
        random_state=42, 
        verbosity=0
    )
    model.fit(X_with_noise, y)
    
    # Calculate noise baseline
    importances = model.feature_importances_
    noise_baseline = np.mean(importances[-n_noise:])
    
    # Select features better than noise
    selected = []
    for i, feat in enumerate(feature_names):
        if importances[i] > noise_baseline:
            selected.append(feat)
    
    # Fallback: if no features beat noise, keep top 8 by importance IN ORIGINAL FEATURE ORDER
    if not selected:
        top8_idx = set(np.argsort(importances[:len(feature_names)])[::-1][:8].tolist())
        selected = [feature_names[i] for i in range(len(feature_names)) if i in top8_idx]
    
    return selected


def train_model(data_dict, n_splits=5, save_model=True):
    """
    Trains XGBoost regressor with proper time-series cross-validation.
    
    Key anti-leakage measures:
    1. Features generated WITHOUT target (no look-ahead)
    2. Target added AFTER feature generation
    3. TimeSeriesSplit ensures train data always before test data
    4. No shuffling in any step
    
    Args:
        data_dict: Dictionary of {ticker: OHLCV DataFrame}
        n_splits: Number of CV folds (default: 5)
        save_model: Whether to save the trained model
        
    Returns:
        Trained model
    """
    print("=" * 60)
    print("ML TRAINING PIPELINE (Phase 3 - Anti-Leakage)")
    print("=" * 60)
    
    print("\n[Data] Preparing training data...")
    all_features = []
    
    for ticker, df in data_dict.items():
        # Step 1: Generate features WITHOUT dropping NaNs so target shift stays contiguous
        processed_df = generate_features(df, include_target=False, drop_na=False)
        
        # Step 2: Add target on contiguous series BEFORE dropping feature NaNs
        processed_df = create_target(processed_df, target_type='regression', horizon=1)
        
        # Drop rows with NaN/inf in features or target
        processed_df = processed_df.replace([np.inf, -np.inf], np.nan)
        processed_df = processed_df.dropna(subset=FEATURE_COLUMNS + ['Target'])
        
        all_features.append(processed_df)
    
    if not all_features:
        print("[Error] No data to train on.")
        return None
    
    full_df = pd.concat(all_features)
    
    # Sort by date to ensure temporal order
    full_df = full_df.sort_index(kind='mergesort')
    
    print(f"   Total samples: {len(full_df):,}")
    print(f"   Date range: {full_df.index.min()} to {full_df.index.max()}")
    
    # Filter to recent data (2010+) for better quality
    MIN_DATE = '2010-01-01'
    full_df = full_df[full_df.index >= MIN_DATE]
    print(f"   After date filter (>= {MIN_DATE}): {len(full_df):,} samples")
    
    # Prepare X (features), y (target), and aligned timestamps
    X = full_df[FEATURE_COLUMNS].values
    y = full_df['Target'].values
    dates = full_df.index
    
    # Clean data: replace inf with NaN, then drop NaN rows in lockstep with dates
    X = np.where(np.isinf(X), np.nan, X)
    valid_rows = ~(np.isnan(X).any(axis=1) | np.isnan(y))
    X = X[valid_rows]
    y = y[valid_rows]
    dates = dates[valid_rows]
    
    dropped = len(full_df) - len(X)
    if dropped > 0:
        print(f"   [Warn] Dropped {dropped:,} rows with inf/NaN values")
    
    print(f"   Final samples: {len(X):,}")
    print(f"   Features: {len(FEATURE_COLUMNS)}")
    print(f"   Target: Next-day return (regression)")
    
    # Date-grouped Purged Walk-Forward Cross-Validation (with fold-local feature selection)
    print(f"\n[CV] Running {n_splits}-fold Purged Date-Grouped Cross-Validation...")
    splits = purged_date_splits(dates, n_splits=n_splits, purge_days=1, embargo_days=1)
    
    fold_metrics = []
    
    for fold, (train_idx, test_idx) in enumerate(splits):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # Fold-local noise-based feature selection (zero leakage from validation fold)
        fold_features = select_features_better_than_noise(X_train, y_train, FEATURE_COLUMNS)
        fold_feat_idx = [FEATURE_COLUMNS.index(f) for f in fold_features]
        
        # Train XGBoost Regressor
        model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            objective='reg:squarederror',
            random_state=42
        )
        
        model.fit(X_train[:, fold_feat_idx], y_train)
        
        # Predict on test set
        y_pred = model.predict(X_test[:, fold_feat_idx])
        
        # Calculate metrics
        mse = mean_squared_error(y_test, y_pred)
        rmse = np.sqrt(mse)
        mae = mean_absolute_error(y_test, y_pred)
        r2 = r2_score(y_test, y_pred)
        
        # Directional accuracy (did we predict the right direction?)
        direction_correct = ((y_pred > 0) == (y_test > 0)).mean()
        
        # RANKING METRICS (Phase 7 - explains R² paradox)
        # Spearman rank correlation: do predicted ranks match actual ranks?
        spearman_corr, _ = spearmanr(y_pred, y_test)
        
        # Top-10 accuracy: if we pick top 10 predictions, how many are actually top 10?
        n_top = min(10, len(y_pred) // 10)  # 10% or top 10, whichever is more meaningful
        if n_top > 0:
            pred_top_idx = np.argsort(y_pred)[-n_top:]
            actual_top_idx = np.argsort(y_test)[-n_top:]
            top_k_overlap = len(set(pred_top_idx) & set(actual_top_idx)) / n_top
        else:
            top_k_overlap = 0.0
        
        fold_metrics.append({
            'fold': fold + 1,
            'train_size': len(train_idx),
            'test_size': len(test_idx),
            'rmse': rmse,
            'mae': mae,
            'r2': r2,
            'direction_accuracy': direction_correct,
            'spearman': spearman_corr,
            'top_k_accuracy': top_k_overlap
        })
        
        print(f"   Fold {fold+1}: RMSE={rmse:.4f}, MAE={mae:.4f}, R²={r2:.4f}, Dir.Acc={direction_correct:.2%}")
    
    # Summary across folds
    avg_rmse = np.mean([m['rmse'] for m in fold_metrics])
    avg_mae = np.mean([m['mae'] for m in fold_metrics])
    avg_r2 = np.mean([m['r2'] for m in fold_metrics])
    avg_dir = np.mean([m['direction_accuracy'] for m in fold_metrics])
    avg_spearman = np.mean([m['spearman'] for m in fold_metrics])
    avg_top_k = np.mean([m['top_k_accuracy'] for m in fold_metrics])
    
    print(f"\n[Results] Cross-Validation Summary:")
    print(f"   Avg RMSE: {avg_rmse:.4f} ({avg_rmse*100:.2f}% return)")
    print(f"   Avg MAE:  {avg_mae:.4f}")
    print(f"   Avg R²:   {avg_r2:.4f}")
    print(f"   Avg Directional Accuracy: {avg_dir:.2%}")
    print(f"")
    print(f"   --- RANKING METRICS (explains R² paradox) ---")
    print(f"   Avg Spearman Rank Corr: {avg_spearman:.4f}")
    print(f"   Avg Top-10% Accuracy:   {avg_top_k:.2%}")
    
    # Final model: train on ALL data
    print(f"\n[Training] Training final model on all {len(X):,} samples...")
    final_model = xgb.XGBRegressor(
        n_estimators=100,
        learning_rate=0.05,
        max_depth=5,
        objective='reg:squarederror',
        random_state=42
    )
    final_model.fit(X, y)
    
    # ==================== NOISE-BASED FEATURE SELECTION (Phase 3.7) ====================
    # Compare features against random noise to keep only those with real predictive power
    
    print(f"\n[Features] Noise-Based Feature Selection:")
    useful_features = select_features_better_than_noise(X, y, FEATURE_COLUMNS)
    dropped_features = [f for f in FEATURE_COLUMNS if f not in useful_features]
    
    print(f"   Keeping: {len(useful_features)} features (beat random noise)")
    print(f"   Selected: {useful_features}")
    
    if dropped_features:
        print(f"   [Warn] Dropping (worse than noise): {dropped_features}")
        
        # Retrain with only useful features (maintaining original order)
        feature_indices = [i for i, f in enumerate(FEATURE_COLUMNS) if f in useful_features]
        X_selected = X[:, feature_indices]
        
        print(f"\n[Retrain] Retraining with {len(useful_features)} selected features...")
        final_model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            objective='reg:squarederror',
            random_state=42
        )
        final_model.fit(X_selected, y)
        
        # Update feature importance for selected features only
        feature_importance = pd.DataFrame({
            'feature': useful_features,
            'importance': final_model.feature_importances_
        }).sort_values('importance', ascending=False)
    else:
        print("   [OK] All features beat noise - keeping all")
        feature_importance = pd.DataFrame({
            'feature': FEATURE_COLUMNS,
            'importance': final_model.feature_importances_
        }).sort_values('importance', ascending=False)
    
    # Store selected features for inference - IN TRAINING ORDER (critical!)
    selected_features = useful_features
    print(f"   Feature order: {selected_features[:3]}... (preserved training order)")
    # ==================== END NOISE-BASED FEATURE SELECTION ====================

    
    # Save metrics to LIVE results directory (separate from backtest)
    os.makedirs(RESULTS_LIVE_DIR, exist_ok=True)
    
    with open(os.path.join(RESULTS_LIVE_DIR, "metrics.txt"), "w") as f:
        f.write("=" * 50 + "\n")
        f.write("ML MODEL METRICS (Phase 3.7 - Noise-Based Feature Selection)\n")
        f.write("=" * 50 + "\n\n")
        f.write("Cross-Validation Results:\n")
        for m in fold_metrics:
            f.write(f"  Fold {m['fold']}: RMSE={m['rmse']:.4f}, ")
            f.write(f"MAE={m['mae']:.4f}, Dir.Acc={m['direction_accuracy']:.2%}\n")
        f.write(f"\nAverage Metrics:\n")
        f.write(f"  RMSE: {avg_rmse:.4f}\n")
        f.write(f"  MAE:  {avg_mae:.4f}\n")
        f.write(f"  R²:   {avg_r2:.4f}\n")
        f.write(f"  Directional Accuracy: {avg_dir:.2%}\n")
        f.write(f"\n  --- RANKING METRICS ---\n")
        f.write(f"  Spearman Rank Corr: {avg_spearman:.4f}\n")
        f.write(f"  Top-10% Accuracy: {avg_top_k:.2%}\n")
        f.write(f"\n  Training Samples: {len(X):,}\n")
        f.write(f"  CV Folds: {n_splits}\n")
        f.write(f"\nNoise-Based Feature Selection:\n")
        f.write(f"  Method: Features beating random noise baseline\n")
        f.write(f"  Selected: {len(selected_features)} of {len(FEATURE_COLUMNS)}\n")
        if dropped_features:
            f.write(f"  Dropped: {dropped_features}\n")
    
    # Feature importance plot (for selected features)
    plt.figure(figsize=(10, 6))
    feat_sorted = feature_importance.sort_values('importance', ascending=True)
    colors = ['green' if feat in selected_features else 'red' for feat in feat_sorted['feature']]
    plt.barh(feat_sorted['feature'], feat_sorted['importance'], color=colors)
    plt.xlabel('Importance')
    plt.title(f'Feature Importance - Noise Selection (Kept: {len(selected_features)})')
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_LIVE_DIR, "feature_importance.png"))
    plt.close()
    
    # Save selected features list for inference
    with open(os.path.join(RESULTS_LIVE_DIR, "selected_features.txt"), "w") as f:
        f.write("# Selected Features (beat random noise baseline)\n")
        for feat in selected_features:
            imp = feature_importance[feature_importance['feature'] == feat]['importance'].values[0]
            f.write(f"{feat}: {imp:.4f}\n")
    
    # Save model with metadata - USE PORTABLE FORMAT
    # Quant Standard: Include training stats for inference validation
    import json
    from datetime import datetime
    
    # Calculate expected prediction range from training data
    train_predictions = final_model.predict(X if 'X_selected' not in dir() else X_selected)
    pred_mean = float(np.mean(train_predictions))
    pred_std = float(np.std(train_predictions))
    
    model_metadata = {
        'selected_features': selected_features,
        'all_features': list(FEATURE_COLUMNS),
        'training_date': datetime.now().isoformat(),
        'training_samples': len(X),
        'xgboost_version': xgb.__version__,
        'prediction_stats': {
            'mean': pred_mean,
            'std': pred_std,
            'min': float(np.min(train_predictions)),
            'max': float(np.max(train_predictions)),
            'expected_range': [-0.10, 0.10]  # Sanity bounds
        },
        'cv_metrics': {
            'avg_rmse': avg_rmse,
            'avg_dir_accuracy': avg_dir,
            'avg_spearman': avg_spearman
        }
    }
    
    if save_model:
        os.makedirs(MODEL_PATH, exist_ok=True)
        
        # Save model in portable JSON format (XGBoost native)
        model_json_path = os.path.join(MODEL_PATH, "xgb_model.json")
        final_model.save_model(model_json_path)
        
        # Save metadata separately
        metadata_path = os.path.join(MODEL_PATH, "model_metadata.json")
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2)
        
        # Also keep legacy pickle for backward compatibility (temporary)
        model_data = {
            'model': final_model,
            'selected_features': selected_features,
            'all_features': FEATURE_COLUMNS
        }
        joblib.dump(model_data, MODEL_FILE)
        
        print(f"\n[Saved] Model saved:")
        print(f"   JSON (portable): {model_json_path}")
        print(f"   Metadata: {metadata_path}")
        print(f"   Legacy pickle: {MODEL_FILE}")
        print(f"   Selected features: {selected_features}")
        print(f"   Prediction range: [{np.min(train_predictions):.4f}, {np.max(train_predictions):.4f}]")
    
    print(f"[Metrics] Metrics saved to {RESULTS_LIVE_DIR}/metrics.txt")
    print(f"[Chart] Feature importance saved to {RESULTS_LIVE_DIR}/feature_importance.png")
    
    return final_model



def evaluate_model(model, test_df, selected_features=None):
    """
    Evaluate model on held-out test data.
    """
    processed_df = generate_features(test_df, include_target=False, drop_na=False)
    processed_df = create_target(processed_df, target_type='regression')
    feats = list(selected_features) if selected_features is not None else list(FEATURE_COLUMNS)
    processed_df = processed_df.replace([np.inf, -np.inf], np.nan).dropna(subset=feats + ['Target'])
    
    X = processed_df[feats].values
    y_true = processed_df['Target'].values
    
    y_pred = model.predict(X)
    
    return {
        'rmse': np.sqrt(mean_squared_error(y_true, y_pred)),
        'mae': mean_absolute_error(y_true, y_pred),
        'r2': r2_score(y_true, y_pred),
        'direction_accuracy': ((y_pred > 0) == (y_true > 0)).mean(),
        'spearman': spearmanr(y_pred, y_true)[0]
    }


# ==================== MULTI-HORIZON ENSEMBLE (Phase 3.6) ====================

ENSEMBLE_FILE = os.path.join(MODEL_PATH, "xgb_ensemble.joblib")
HORIZONS = [1, 5, 20]  # Days ahead to predict
HORIZON_WEIGHTS = {1: 0.5, 5: 0.3, 20: 0.2}  # More weight to short-term


def train_ensemble(data_dict, n_splits=5, save_model=True):
    """
    Train multi-horizon ensemble model.
    
    Trains 3 separate XGBoost models for different prediction horizons:
    - 1-day return (50% weight)
    - 5-day return (30% weight)
    - 20-day return (20% weight)
    
    Final prediction is a weighted blend that provides more stable signals.
    
    Args:
        data_dict: Dictionary of {ticker: OHLCV DataFrame}
        n_splits: Number of CV folds
        save_model: Whether to save the ensemble
        
    Returns:
        Ensemble dict with models and metadata
    """
    print("=" * 60)
    print("ML TRAINING PIPELINE (Phase 3.6 - Multi-Horizon Ensemble)")
    print("=" * 60)
    
    ensemble = {
        'models': {},
        'selected_features': {},
        'weights': HORIZON_WEIGHTS,
        'horizons': HORIZONS,
        'all_features': FEATURE_COLUMNS
    }
    
    for horizon in HORIZONS:
        print(f"\n[Horizon] Training {horizon}-day horizon model...")
        
        # Prepare data with specific horizon on contiguous series BEFORE dropna
        all_features = []
        for ticker, df in data_dict.items():
            processed_df = generate_features(df, include_target=False, drop_na=False)
            processed_df = create_target(processed_df, target_type='regression', horizon=horizon)
            processed_df = processed_df.replace([np.inf, -np.inf], np.nan)
            processed_df = processed_df.dropna(subset=FEATURE_COLUMNS + ['Target'])
            all_features.append(processed_df)
        
        if not all_features:
            print(f"   [Error] No data for {horizon}-day horizon")
            continue
        
        full_df = pd.concat(all_features).sort_index(kind='mergesort')
        
        # Filter to recent data (2010+) for better quality
        MIN_DATE = '2010-01-01'
        full_df = full_df[full_df.index >= MIN_DATE]
        
        X = full_df[FEATURE_COLUMNS].values
        y = full_df['Target'].values
        dates = pd.to_datetime(full_df.index)
        
        # Clean data: replace inf with NaN, then drop NaN rows in lockstep with dates
        X = np.where(np.isinf(X), np.nan, X)
        valid_rows = ~(np.isnan(X).any(axis=1) | np.isnan(y))
        X = X[valid_rows]
        y = y[valid_rows]
        dates = dates[valid_rows]
        
        print(f"   Samples: {len(X):,}")
        
        if len(X) < 1000:
            print(f"   [Error] Insufficient samples for {horizon}-day horizon")
            continue

        # STEP 1: Chronological date-grouped train/val split with horizon purge gap
        unique_dates = np.array(sorted(pd.unique(dates)))
        val_start_pos = int(len(unique_dates) * 0.8)
        purge_gap = max(int(horizon), 1)
        train_end_pos = max(1, val_start_pos - purge_gap)
        train_cutoff = unique_dates[train_end_pos - 1]
        val_start = unique_dates[val_start_pos]

        train_mask = dates <= train_cutoff
        val_mask = dates >= val_start
        X_train_raw, y_train = X[train_mask], y[train_mask]
        X_val_raw, y_val = X[val_mask], y[val_mask]

        # STEP 2: Fold-local feature selection on TRAINING split only (zero leakage)
        val_selected_features = select_features_better_than_noise(X_train_raw, y_train, FEATURE_COLUMNS)
        val_selected_idx = [FEATURE_COLUMNS.index(f) for f in val_selected_features]
        
        # STEP 3: Unbiased validation on held-out post-purge dates
        val_model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            objective='reg:squarederror',
            random_state=42,
            verbosity=0
        )
        val_model.fit(X_train_raw[:, val_selected_idx], y_train)
        y_pred = val_model.predict(X_val_raw[:, val_selected_idx])
        dir_acc = ((y_pred > 0) == (y_val > 0)).mean()
        val_spearman = spearmanr(y_pred, y_val)[0]
        print(f"   Purged Val (gap={purge_gap}d): Dir.Acc={dir_acc:.2%}, Spearman={val_spearman:.4f}")
        
        # STEP 4: Final feature selection + production fit on all available history
        selected_features = select_features_better_than_noise(X, y, FEATURE_COLUMNS)
        dropped = len(FEATURE_COLUMNS) - len(selected_features)
        if dropped > 0:
            print(f"   Dropped {dropped} features (worse than noise)")
        selected_indices = [FEATURE_COLUMNS.index(f) for f in selected_features]
        X_selected = X[:, selected_indices]

        final_model = xgb.XGBRegressor(
            n_estimators=100,
            learning_rate=0.05,
            max_depth=5,
            objective='reg:squarederror',
            random_state=42,
            verbosity=0
        )
        final_model.fit(X_selected, y)
        
        ensemble['models'][horizon] = final_model
        ensemble['selected_features'][horizon] = selected_features
        ensemble.setdefault('training_samples', {})[horizon] = int(len(X))
        ensemble.setdefault('val_metrics', {})[horizon] = {
            'dir_accuracy': float(dir_acc),
            'spearman': float(val_spearman) if not np.isnan(val_spearman) else 0.0,
            'purge_days': purge_gap,
        }
        print(f"   [OK] {horizon}-day model ready ({len(selected_features)} features)")
    
    # Save ensemble
    if save_model:
        os.makedirs(MODEL_PATH, exist_ok=True)
        joblib.dump(ensemble, ENSEMBLE_FILE)
        print(f"\n[Saved] Ensemble saved to {ENSEMBLE_FILE}")
    
    # Also save portable 1-day JSON + metadata + legacy pickle so Predictor and EnsemblePredictor stay in sync
    if save_model and 1 in ensemble['models']:
        import json
        from datetime import datetime
        model_1d = ensemble['models'][1]
        feats_1d = ensemble['selected_features'][1]
        model_json_path = os.path.join(MODEL_PATH, "xgb_model.json")
        model_1d.save_model(model_json_path)

        metadata_path = os.path.join(MODEL_PATH, "model_metadata.json")
        model_metadata = {
            'selected_features': feats_1d,
            'all_features': list(FEATURE_COLUMNS),
            'training_date': datetime.now().isoformat(),
            'training_samples': int(ensemble.get('training_samples', {}).get(1, 0)),
            'xgboost_version': xgb.__version__,
            'ensemble_horizons': list(ensemble['models'].keys()),
            'val_metrics': ensemble.get('val_metrics', {}),
            'prediction_stats': {
                'expected_range': [-0.10, 0.10]
            },
        }
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2)

        single_model_data = {
            'model': model_1d,
            'selected_features': feats_1d,
            'all_features': FEATURE_COLUMNS
        }
        joblib.dump(single_model_data, MODEL_FILE)
        print(f"[Saved] Synced 1-day JSON ({model_json_path}), metadata, and pickle ({MODEL_FILE})")
    
    print("\n" + "=" * 60)
    print("[OK] MULTI-HORIZON ENSEMBLE TRAINING COMPLETE")
    print("=" * 60)
    print(f"   Horizons: {HORIZONS}")
    print(f"   Weights: {list(HORIZON_WEIGHTS.values())}")
    
    return ensemble
