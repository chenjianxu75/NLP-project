from __future__ import annotations

import argparse

from models.xgboost import dataset_to_xy, load_xgb_artifacts
from data.dataset import ASVspoofDataset
from data.protocols import load_asvspoof_protocol
from features import build_feature_extractor
from utils.io import load_config
from utils.metrics import compute_metrics


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--split', type=str, choices=['train', 'dev', 'eval'], default='eval')
    parser.add_argument('--limit', type=int, default=None)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    feature_extractor = build_feature_extractor(cfg['feature'])

    audio_dir = cfg['data'][f'{args.split}_audio_dir']
    protocol = cfg['data'][f'{args.split}_protocol']
    records = load_asvspoof_protocol(protocol, audio_dir)
    dataset = ASVspoofDataset(
        records,
        feature_extractor=feature_extractor,
        sample_rate=cfg['feature'].get('sample_rate', 16000),
        max_samples=cfg['data'].get('max_samples', 64000),
    )

    print(f'Extracting {args.split} features...')
    X, y, _ = dataset_to_xy(dataset, limit=args.limit)
    artifacts = load_xgb_artifacts(args.checkpoint)
    model = artifacts['model']
    score = model.predict_proba(X)[:, 1]
    metrics = compute_metrics(y, score)

    print(
        f"{args.split.capitalize()} metrics | "
        f"acc={metrics['accuracy']:.4f} "
        f"f1={metrics['f1']:.4f} "
        f"eer={metrics['eer']:.4f}"
    )


if __name__ == '__main__':
    main()
