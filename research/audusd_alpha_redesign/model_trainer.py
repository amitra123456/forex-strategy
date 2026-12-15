"""
LightGBM Directional Model Training Engine for AUD/USD (ANT_FOREX Research)
Features:
- Sample weights with exponential half-life decay
- Early stopping & regularization to prevent overfitting
- Fast inference
"""

import sys
from pathlib import Path
from typing import Optional, List, Dict, Any, Tuple
import numpy as np
import pandas as pd
import lightgbm as lgb

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def compute_sample_weights(timestamps: pd.Series, half_life_days: Optional[float]) -> np.ndarray:
    """Computes exponential decay weights giving more importance to recent data."""
    if half_life_days is None:
        return np.ones(len(timestamps), dtype=np.float32)
    ts = pd.to_datetime(timestamps, utc=True)
    max_t = ts.max()
    age_days = (max_t - ts).dt.total_seconds() / 86400.0
    weights = np.exp(-np.log(2.0) * age_days / half_life_days).values
    return weights.astype(np.float32)


def train_lgbm_model(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    weights_train: Optional[np.ndarray] = None,
    n_estimators: int = 180,
    learning_rate: float = 0.03,
    max_depth: int = 5,
    num_leaves: int = 24,
    random_state: int = 42
) -> lgb.LGBMClassifier:
    """Trains a regularized LightGBM classifier."""
    clf = lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        num_leaves=num_leaves,
        subsample=0.85,
        colsample_bytree=0.85,
        min_child_samples=50,
        random_state=random_state,
        n_jobs=-1,
        verbose=-1
    )
    clf.fit(X_train, y_train, sample_weight=weights_train)
    return clf


def predict_probabilities(clf: lgb.LGBMClassifier, X: pd.DataFrame) -> np.ndarray:
    """Returns probability of class 1 (bullish outcome)."""
    return clf.predict_proba(X)[:, 1]
