from __future__ import annotations

import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from data.dataset import ASVspoofDataset
from data.protocols import load_asvspoof_protocol
from engine.trainer import Trainer
from features import build_feature_extractor
from models.simple_cnn import SimpleCNN
from utils.io import ensure_dir, load_config
from utils.seed import set_seed


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, required=True)
    return parser.parse_args()


def main():
    args = parse_args()
    cfg = load_config(args.config)

    set_seed(cfg.get('seed', 42))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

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

    train_loader = DataLoader(
        train_set,
        batch_size=cfg['train'].get('batch_size', 32),
        shuffle=True,
        num_workers=cfg['train'].get('num_workers', 4),
        pin_memory=True,
    )
    dev_loader = DataLoader(
        dev_set,
        batch_size=cfg['train'].get('batch_size', 32),
        shuffle=False,
        num_workers=cfg['train'].get('num_workers', 4),
        pin_memory=True,
    )

    model = SimpleCNN(
        in_channels=cfg['feature'].get('in_channels', 1),
        num_classes=2,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg['train'].get('lr', 1e-3),
        weight_decay=cfg['train'].get('weight_decay', 1e-5),
    )
    scheduler = None

    save_dir = ensure_dir(Path(cfg['train']['save_root']) / cfg['experiment_name'])
    trainer = Trainer(model, optimizer, scheduler, device, save_dir)
    trainer.fit(train_loader, dev_loader, epochs=cfg['train'].get('epochs', 20))


if __name__ == '__main__':
    main()
