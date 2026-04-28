from __future__ import annotations

from typing import Dict

import numpy as np
import torch
from tqdm import tqdm

from utils.metrics import compute_metrics


@torch.no_grad()
def evaluate(model, data_loader, device) -> Dict[str, float]:
    model.eval()
    all_labels = []
    all_scores = []
    total_loss = 0.0
    criterion = torch.nn.CrossEntropyLoss()

    for x, y, _ in tqdm(data_loader, desc='Eval', leave=False):
        x = x.to(device)
        y = y.to(device)
        logits = model(x)
        loss = criterion(logits, y)
        probs = torch.softmax(logits, dim=1)[:, 1]

        total_loss += loss.item() * x.size(0)
        all_labels.append(y.cpu().numpy())
        all_scores.append(probs.cpu().numpy())

    y_true = np.concatenate(all_labels)
    y_score = np.concatenate(all_scores)
    metrics = compute_metrics(y_true, y_score)
    metrics['loss'] = total_loss / len(data_loader.dataset)
    return metrics
