"""From-scratch CNN baseline.

A small convolutional network with no pretraining, trained on the same labeled
images as the few-shot probe. It has to learn every feature from the handful of
labels, which is why it lags well behind the frozen-backbone probe at low budgets.
"""
from __future__ import annotations
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.clay_backbone import DEVICE


class SmallCNN(nn.Module):
    """Three conv blocks (32 -> 64 -> 128) with global average pooling."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1), nn.ReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Flatten(), nn.Linear(128, n_classes),
        )

    def forward(self, x):
        return self.net(x)


def train_from_scratch(imgs_tr, y_tr, imgs_te, y_te, epochs: int = 60) -> float:
    """Train SmallCNN from random initialization; return test accuracy.

    Args:
        imgs_tr: (N, 3, 64, 64) training images in [0, 1].
        y_tr:    training labels.
        imgs_te: (M, 3, 64, 64) test images in [0, 1].
        y_te:    test labels.
    """
    model = SmallCNN().to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(imgs_tr, torch.as_tensor(y_tr)),
                        batch_size=16, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            optimizer.zero_grad()
            loss_fn(model(xb.to(DEVICE)), yb.to(DEVICE)).backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        pred = model(imgs_te.to(DEVICE)).argmax(1).cpu()
    return (pred == torch.as_tensor(y_te)).float().mean().item()
