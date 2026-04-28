from __future__ import annotations

import argparse

import torch
from torch.utils.data import DataLoader

from data.dataset import ASVspoofDataset
from data.protocols import load_asvspoof_protocol
from engine.evaluator import evaluate
from features import build_feature_extractor
from models.simple_cnn import SimpleCNN
from utils.io import load_config


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    parser.add_argument('--checkpoint', type=str, required=True)
    parser.add_argument('--split', type=str, choices=['dev', 'eval'], default='eval')
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    feature_extractor = build_feature_extractor(cfg['feature'])
    if args.split == 'dev':
        protocol = cfg['data']['dev_protocol']
        audio_dir = cfg['data']['dev_audio_dir']
    else:
        protocol = cfg['data']['eval_protocol']
        audio_dir = cfg['data']['eval_audio_dir']

    records = load_asvspoof_protocol(protocol, audio_dir)
    dataset = ASVspoofDataset(
        records,
        feature_extractor=feature_extractor,
        sample_rate=cfg['feature'].get('sample_rate', 16000),
        max_samples=cfg['data'].get('max_samples', 64000),
    )
    loader = DataLoader(
        dataset,
        batch_size=cfg['train'].get('batch_size', 32),
        shuffle=False,
        num_workers=cfg['train'].get('num_workers', 4),
        pin_memory=True,
    )

    model = SimpleCNN(in_channels=cfg['feature'].get('in_channels', 1), num_classes=2).to(device)
    ckpt = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(ckpt['model_state_dict'])

    metrics = evaluate(model, loader, device)
    print(f"{args.split.upper()} metrics: {metrics}")


if __name__ == '__main__':
    main()
