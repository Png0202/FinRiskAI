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
    device: str = "cpu"
    winsorize: bool = False
    weighted_bce: bool = False


def compute_pos_weight(train_windows: list[Window]) -> float:
    negative_count = 0
    positive_count = 0
    for window in train_windows:
        label = window.target.label
        if isinstance(label, bool) or label not in (0, 1):
            raise ValueError(f"Expected binary labels (0 or 1), got {label!r}.")
        if label == 0:
            negative_count += 1
        else:
            positive_count += 1
    if negative_count == 0 or positive_count == 0:
        raise ValueError(
            "Weighted BCE requires at least one negative (0) and one positive (1) window in train."
        )
    pos_weight = negative_count / positive_count
    if not math.isfinite(pos_weight) or pos_weight <= 0:
        raise ValueError("Computed pos_weight must be finite and positive.")
    return float(pos_weight)


def build_loss_fn(
    train_windows: list[Window],
    weighted_bce: bool = False,
    device: str | torch.device = "cpu",
) -> tuple[nn.BCEWithLogitsLoss, float | None]:
    if not weighted_bce:
        return nn.BCEWithLogitsLoss(), None
    pos_weight = compute_pos_weight(train_windows)
    weight_tensor = torch.tensor(pos_weight, dtype=torch.float32, device=device)
    return nn.BCEWithLogitsLoss(pos_weight=weight_tensor), pos_weight


def feature_tensor(windows: list[Window]) -> torch.Tensor:
    return torch.tensor(
        [[row.features for row in window.history] for window in windows], dtype=torch.float64
    )


def fit_preprocessor(train_features: torch.Tensor, winsorize: bool) -> dict[str, torch.Tensor | None] | None:
    if not winsorize and not torch.isnan(train_features).any():
        return None
    flat = train_features.reshape(-1, train_features.shape[-1])
    num_features = flat.shape[-1]
    clip_low = torch.zeros(num_features, dtype=torch.float64) if winsorize else None
    clip_high = torch.zeros(num_features, dtype=torch.float64) if winsorize else None
    impute = torch.zeros(num_features, dtype=torch.float64)

    for idx in range(num_features):
        valid = flat[:, idx]
        valid = valid[torch.isfinite(valid)]
        if valid.numel() == 0:
            continue
        if winsorize:
            low = torch.quantile(valid, 0.01) if valid.numel() >= 10 else valid.min()
            high = torch.quantile(valid, 0.99) if valid.numel() >= 10 else valid.max()
            clip_low[idx] = low
            clip_high[idx] = high
            valid = torch.clamp(valid, min=low, max=high)
        impute[idx] = valid.median()
    return {"clip_low": clip_low, "clip_high": clip_high, "impute": impute}


def apply_preprocessor(features: torch.Tensor, preprocessor: dict[str, torch.Tensor | None] | None) -> torch.Tensor:
    if preprocessor is None:
        return features
    filled = torch.where(torch.isfinite(features), features, preprocessor["impute"])
    if preprocessor["clip_low"] is not None and preprocessor["clip_high"] is not None:
        return torch.clamp(filled, min=preprocessor["clip_low"], max=preprocessor["clip_high"])
    return filled


def make_batches(features, windows, mean, scale, batch_size, generator=None, preprocessor=None):
    prepared = apply_preprocessor(features, preprocessor)
    normalized = ((prepared - mean) / scale).float()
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
        device = next(model.parameters()).device
        logits = model(features.to(device))
        labels = labels.to(device)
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
    raw_train = feature_tensor(splits["train"])
    preprocessor = fit_preprocessor(raw_train, config.winsorize)
    train_features = apply_preprocessor(raw_train, preprocessor)
    mean = train_features.mean(dim=(0, 1))
    scale = train_features.std(dim=(0, 1), correction=0)
    if not torch.isfinite(mean).all() or not torch.isfinite(scale).all():
        raise ValueError("Training feature statistics overflowed. Check the scale of the input columns.")
    scale = torch.where(scale > 1e-8, scale, 1.0)

    train_batches = make_batches(
        raw_train, splits["train"], mean, scale, config.batch_size, generator, preprocessor
    )
    validation_batches = make_batches(
        feature_tensor(splits["validation"]),
        splits["validation"],
        mean,
        scale,
        config.batch_size,
        preprocessor=preprocessor,
    )
    model = RiskLSTM(train_features.shape[-1], config.hidden_size, config.dropout).to(config.device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    loss_fn, pos_weight = build_loss_fn(
        splits["train"], weighted_bce=config.weighted_bce, device=config.device
    )
    history = []
    best_loss = math.inf
    best_state = None
    best_epoch = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        loss_sum = 0.0
        for features, labels in train_batches:
            optimizer.zero_grad()
            loss = loss_fn(model(features.to(config.device)), labels.to(config.device))
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * labels.numel()

        train_loss = loss_sum / len(train_batches.dataset)
        if not math.isfinite(train_loss):
            raise ValueError("Training loss became non-finite.")
        validation_loss, _ = evaluate(model, validation_batches, loss_fn)
        history.append({"epoch": epoch, "loss": train_loss, "val_loss": validation_loss})
        print(f"Epoch {epoch:02d}/{config.epochs:02d}  loss={train_loss:.4f}  val_loss={validation_loss:.4f}", flush=True)

        if validation_loss < best_loss:
            best_state = deepcopy(model.state_dict())
            best_loss = validation_loss
            best_epoch = epoch
        elif epoch - best_epoch >= config.patience:
            print(f"Early stopping at epoch {epoch}. Best epoch: {best_epoch}.", flush=True)
            break

    model.load_state_dict(best_state)
    _, validation_scores = evaluate(model, validation_batches, loss_fn)
    return {
        "model": model,
        "mean": mean,
        "scale": scale,
        "preprocessor": preprocessor,
        "history": history,
        "best_epoch": best_epoch,
        "validation_scores": validation_scores,
        "pos_weight": pos_weight,
    }
