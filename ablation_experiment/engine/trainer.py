from __future__ import annotations

from pathlib import Path
from typing import Dict

import torch
from tqdm import tqdm

from engine.evaluator import evaluate


class Trainer:
    def __init__(self, model, optimizer, scheduler, device, save_dir: str | Path):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.criterion = torch.nn.CrossEntropyLoss()
        self.best_eer = float('inf')

    def train_one_epoch(self, train_loader) -> Dict[str, float]:
        self.model.train()
        total_loss = 0.0
        correct = 0
        count = 0

        for x, y, _ in tqdm(train_loader, desc='Train', leave=False):
            x = x.to(self.device)
            y = y.to(self.device)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(x)
            loss = self.criterion(logits, y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * x.size(0)
            pred = logits.argmax(dim=1)
            correct += (pred == y).sum().item()
            count += x.size(0)

        if self.scheduler is not None:
            self.scheduler.step()

        return {
            'loss': total_loss / count,
            'accuracy': correct / count,
        }

    def fit(self, train_loader, dev_loader, epochs: int):
        history = []
        for epoch in range(1, epochs + 1):
            train_metrics = self.train_one_epoch(train_loader)
            dev_metrics = evaluate(self.model, dev_loader, self.device)
            history.append({'epoch': epoch, 'train': train_metrics, 'dev': dev_metrics})

            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['loss']:.4f} train_acc={train_metrics['accuracy']:.4f} | "
                f"dev_loss={dev_metrics['loss']:.4f} dev_acc={dev_metrics['accuracy']:.4f} "
                f"dev_f1={dev_metrics['f1']:.4f} dev_eer={dev_metrics['eer']:.4f}"
            )

            if dev_metrics['eer'] < self.best_eer:
                self.best_eer = dev_metrics['eer']
                ckpt_path = self.save_dir / 'best.pt'
                torch.save({'model_state_dict': self.model.state_dict(), 'dev_metrics': dev_metrics}, ckpt_path)
                print(f'Saved best checkpoint to {ckpt_path}')

        return history
