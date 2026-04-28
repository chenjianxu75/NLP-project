from __future__ import annotations

import argparse
from pathlib import Path

from models.xgboost import build_xgb_classifier, dataset_to_xy, save_xgb_artifacts
from data.dataset import ASVspoofDataset
from data.protocols import load_asvspoof_protocol
from features import build_feature_extractor
from utils.io import ensure_dir, load_config
from utils.metrics import compute_metrics
from utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--train-limit', type=int, default=None)
    parser.add_argument('--dev-limit', type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    set_seed(cfg.get('seed', 42))

    feature_extractor = build_feature_extractor(cfg['feature'])

    train_records = load_asvspoof_protocol(cfg['data']['train_protocol'], cfg['data']['train_audio_dir'])
    dev_records = load_asvspoof_protocol(cfg['data']['dev_protocol'], cfg['data']['dev_audio_dir'])

    train_set = ASVspoofDataset(
        train_records,
        feature_extractor=feature_extractor,
        sample_rate=cfg['feature'].get('sample_rate', 16000),
        max_samples=cfg['data'].get('max_samples', 64000),
    )
    dev_set = ASVspoofDataset(
        dev_records,
        feature_extractor=feature_extractor,
        sample_rate=cfg['feature'].get('sample_rate', 16000),
        max_samples=cfg['data'].get('max_samples', 64000),
    )

    print('Extracting train features...')
    X_train, y_train, _ = dataset_to_xy(train_set, limit=args.train_limit)
    print('Extracting dev features...')
    X_dev, y_dev, _ = dataset_to_xy(dev_set, limit=args.dev_limit)

    model = build_xgb_classifier(cfg['xgboost'])
    model.fit(X_train, y_train)

    dev_score = model.predict_proba(X_dev)[:, 1]
    dev_metrics = compute_metrics(y_dev, dev_score)
    print(
        'Dev metrics | '
        f"acc={dev_metrics['accuracy']:.4f} "
        f"f1={dev_metrics['f1']:.4f} "
        f"eer={dev_metrics['eer']:.4f}"
    )

    save_dir = ensure_dir(Path(cfg['train']['save_root']) / cfg['experiment_name'])
    model_path = save_xgb_artifacts(
        model,
        save_dir,
        {
            'config': cfg,
            'dev_metrics': dev_metrics,
            'feature_pooling': 'mean_std_over_time',
        },
    )
    print(f'Saved XGBoost model to {model_path}')


if __name__ == '__main__':
    main()
