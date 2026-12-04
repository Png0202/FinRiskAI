"""Train the financial LSTM and restore the weights with the lowest validation loss."""

import math
from copy import deepcopy
from dataclasses import dataclass

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from preprocessing.sequences import Window
from .lstm import RiskLSTM


@dataclass(frozen=True)
class TrainingConfig:
    epochs: int
    patience: int
    batch_size: int
    hidden_size: int
    seed: int
    dropout: float = 0.3
    learning_rate: float = 0.001


def feature_tensor(windows: list[Window]) -> torch.Tensor:
    return torch.tensor(
        [[row.features for row in window.history] for window in windows], dtype=torch.float64
    )


def make_batches(features, windows, mean, scale, batch_size, generator=None):
    normalized = ((features - mean) / scale).float()
    if not torch.isfinite(normalized).all():
        raise ValueError("Normalized features contain non-finite values.")
    labels = torch.tensor([window.target.label for window in windows], dtype=torch.float32)
    return DataLoader(
        TensorDataset(normalized, labels),
        batch_size=batch_size,
        shuffle=generator is not None,
        generator=generator,
    )


@torch.inference_mode()
def evaluate(model, batches, loss_fn) -> tuple[float, list[float]]:
    model.eval()
    total_loss = 0.0
    scores = []
    for features, labels in batches:
        logits = model(features)
        total_loss += loss_fn(logits, labels).item() * labels.numel()
        scores.extend(logits.sigmoid().tolist())
    average_loss = total_loss / len(batches.dataset)
    if not math.isfinite(average_loss):
        raise ValueError("Evaluation loss became non-finite.")
    return average_loss, scores


def train_model(splits: dict[str, list[Window]], config: TrainingConfig) -> dict:
    for name, windows in splits.items():
        if {window.target.label for window in windows} != {0, 1}:
            raise ValueError(f"The {name} split needs at least one window of each label (0 and 1).")

    torch.manual_seed(config.seed)
    generator = torch.Generator().manual_seed(config.seed)
    train_features = feature_tensor(splits["train"])
    mean = train_features.mean(dim=(0, 1))
    scale = train_features.std(dim=(0, 1), correction=0)
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
        raise ValueError("Training feature statistics overflowed. Check the scale of the CSV columns.")
    scale = torch.where(scale > 1e-8, scale, 1.0)

    train_batches = make_batches(
        train_features, splits["train"], mean, scale, config.batch_size, generator
    )
    validation_batches = make_batches(
        feature_tensor(splits["validation"]), splits["validation"], mean, scale, config.batch_size
    )
    model = RiskLSTM(train_features.shape[-1], config.hidden_size, config.dropout)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn = nn.BCEWithLogitsLoss()
    history = []
    best_loss = math.inf
    best_state = None
    best_epoch = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        for features, labels in train_batches:
            optimizer.zero_grad()
            loss = loss_fn(model(features), labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.numel()

        train_loss = loss_sum / len(train_batches.dataset)
        if not math.isfinite(train_loss):
            raise ValueError("Training loss became non-finite.")
        validation_loss, _ = evaluate(model, validation_batches, loss_fn)
        history.append({"epoch": epoch, "loss": train_loss, "val_loss": validation_loss})
        print(f"Epoch {epoch:02d}/{config.epochs:02d}  loss={train_loss:.4f}  val_loss={validation_loss:.4f}")

        if validation_loss < best_loss:
            best_state = deepcopy(model.state_dict())
            best_loss = validation_loss
            best_epoch = epoch
        elif epoch - best_epoch >= config.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}.")
            break

    model.load_state_dict(best_state)
    _, validation_scores = evaluate(model, validation_batches, loss_fn)
    return {
        "model": model,
        "mean": mean,
        "scale": scale,
        "history": history,
        "best_epoch": best_epoch,
        "validation_scores": validation_scores,
    }
