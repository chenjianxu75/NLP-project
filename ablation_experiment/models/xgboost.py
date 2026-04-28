from __future__ import annotations

from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

import joblib
import numpy as np
from xgboost import XGBClassifier


def pool_feature_tensor(feat) -> np.ndarray:
    """Convert feature tensor [C, F, T] into a fixed-length vector.

    We use mean and std pooling over time, then flatten over channel and frequency.
    This preserves coarse spectral statistics while producing a fixed-size vector for XGBoost.
    """
    x = feat.detach().cpu().numpy()
    if x.ndim != 3:
        raise ValueError(f"Expected feature shape [C, F, T], got {x.shape}")
    mean = x.mean(axis=-1)
    std = x.std(axis=-1)
    pooled = np.concatenate([mean.reshape(-1), std.reshape(-1)], axis=0)
    return pooled.astype(np.float32)


def dataset_to_xy(dataset, limit: int | None = None, verbose: bool = True):
    feats: List[np.ndarray] = []
    labels: List[int] = []
    utt_ids: List[str] = []
    n = len(dataset) if limit is None else min(len(dataset), limit)
    for idx in range(n):
        feat, label, utt_id = dataset[idx]
        feats.append(pool_feature_tensor(feat))
        labels.append(int(label.item()))
        utt_ids.append(utt_id)
        if verbose and (idx + 1) % 1000 == 0:
            print(f"Processed {idx + 1}/{n} examples")
    X = np.stack(feats, axis=0)
    y = np.asarray(labels, dtype=np.int64)
    return X, y, utt_ids


def build_xgb_classifier(cfg: Dict) -> XGBClassifier:
    params = {
        'n_estimators': cfg.get('n_estimators', 300),
        'max_depth': cfg.get('max_depth', 6),
        'learning_rate': cfg.get('learning_rate', 0.05),
        'subsample': cfg.get('subsample', 0.8),
        'colsample_bytree': cfg.get('colsample_bytree', 0.8),
        'objective': 'binary:logistic',
        'eval_metric': 'logloss',
        'tree_method': cfg.get('tree_method', 'hist'),
        'random_state': cfg.get('random_state', 42),
        'n_jobs': cfg.get('n_jobs', -1),
        'reg_lambda': cfg.get('reg_lambda', 1.0),
    }
    return XGBClassifier(**params)


def save_xgb_artifacts(model: XGBClassifier, save_dir: str | Path, payload: Dict) -> Path:
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    model_path = save_dir / 'xgb_model.joblib'
    joblib.dump({'model': model, **payload}, model_path)
    return model_path


def load_xgb_artifacts(path: str | Path) -> Dict:
    return joblib.load(path)
