"""Train and evaluate a FinRiskAI LSTM from the repo root."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from preprocessing.sequences import build_windows, parse_date, read_observations
from preprocessing.training_demo import DEMO_DATES, DEMO_FEATURES, make_demo_observations
from preprocessing.v4finbench import (
    DEFAULT_DATES as V4_DEFAULT_DATES,
    DEFAULT_TASK as V4_DEFAULT_TASK,
    KAGGLE_DATASET_REF,
    TASK_HORIZONS,
    read_v4finbench_observations,
    resolve_task_parquet,
)
from evaluation.temporal import split_windows


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return number


def non_negative_int(value: str) -> int:
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("expected a non-negative integer")
    return number


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--demo", action="store_true", help="Use generated monthly data.")
    sources.add_argument("--csv", type=Path, help="Path to dated financial observations.")
    sources.add_argument("--v4finbench", action="store_true", help="Use V4FinBench Parquet benchmark.")
    parser.add_argument("--v4-task", choices=tuple(TASK_HORIZONS), default=V4_DEFAULT_TASK)
    parser.add_argument("--v4-parquet", type=Path, help="Optional explicit path to V4FinBench task Parquet.")
    parser.add_argument("--max-companies", type=non_negative_int, default=0, help="Optional company subsample limit.")
    parser.add_argument("--features", nargs="+", help="Ordered numeric column names, required for CSV.")
    parser.add_argument("--validation-start", type=parse_date)
    parser.add_argument("--test-start", type=parse_date)
    parser.add_argument("--observed-through", type=parse_date, help="Last date with fully observed labels.")
    parser.add_argument("--window", type=positive_int, default=6)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--patience", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--hidden-size", type=positive_int, default=32)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    dates = (args.validation_start, args.test_start, args.observed_through)
    if args.csv and (not args.features or not all(dates)):
        parser.error("--csv requires --features, --validation-start, --test-start and --observed-through")
    if args.demo and (args.features or any(dates)):
        parser.error("--demo supplies its own features and dates")
    if args.v4finbench and any(dates) and not all(dates):
        parser.error("--v4finbench requires either all three split dates or none (to use defaults)")
    return args


def write_run(output_dir: Path, state_dict, config: dict, history: list, metrics: dict) -> Path:
    import torch

    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"lstm-{uuid4().hex}"
    with TemporaryDirectory(dir=output_dir, prefix=".lstm-") as staging:
        payload = Path(staging) / "run"
        payload.mkdir()
        torch.save(state_dict, payload / "model.pt")
        for filename, content in (
            ("config.json", config), ("history.json", history), ("metrics.json", metrics)
        ):
            (payload / filename).write_text(
                json.dumps(content, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                encoding="utf-8",
            )
        payload.rename(destination)
    return destination


def run(args: argparse.Namespace) -> Path:
    import torch

    from evaluation.classification import classification_metrics, select_threshold
    from models.baselines.training import (
        TrainingConfig, evaluate, feature_tensor, make_batches, train_model,
    )

    print("[1/5] Đang nạp dữ liệu và kiểm tra các quan sát...", flush=True)
    if args.demo:
        features = DEMO_FEATURES
        dates = DEMO_DATES
        observations = make_demo_observations(args.seed)
        source_name = "synthetic"
    elif args.v4finbench:
        parquet_path = resolve_task_parquet(args.v4_task, args.v4_parquet)
        features, observations = read_v4finbench_observations(
            parquet_path, task=args.v4_task, max_companies=args.max_companies, seed=args.seed
        )
        dates = (
            (args.validation_start, args.test_start, args.observed_through)
            if args.validation_start
            else V4_DEFAULT_DATES
        )
        source_name = f"v4finbench:{args.v4_task}"
    else:
        features = args.features
        dates = (args.validation_start, args.test_start, args.observed_through)
        observations = read_observations(args.csv, features)
        source_name = str(args.csv)

    print(f"[2/5] Đang tạo cửa sổ thời gian (window={args.window}) và chia tập chống rò rỉ nhãn...", flush=True)
    windows = build_windows(observations, args.window)
    splits = split_windows(windows, *dates)
    counts = {name: len(split) for name, split in splits.items()}
    excluded = len(windows) - sum(counts.values())
    print(f"Windows: {counts}, excluded by label dates: {excluded}", flush=True)

    torch.set_num_threads(min(4, torch.get_num_threads()))
    if args.device == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA was requested but the worker has no available GPU.")
    print(f"[3/5] Đang huấn luyện RiskLSTM trên {args.device.upper()} (tối đa {args.epochs} epoch)...", flush=True)
    config = TrainingConfig(
        args.epochs,
        args.patience,
        args.batch_size,
        args.hidden_size,
        args.seed,
        device=args.device,
        winsorize=bool(args.v4finbench),
    )
    result = train_model(splits, config)
    print("[4/5] Đang chọn ngưỡng cảnh báo tối ưu và đánh giá PR-AUC, Recall, F1-Score trên tập test...", flush=True)
    validation_labels = [sample.target.label for sample in splits["validation"]]
    validation_scores = result["validation_scores"]
    threshold = select_threshold(validation_labels, validation_scores)

    test = splits["test"]
    test_batches = make_batches(
        feature_tensor(test),
        test,
        result["mean"],
        result["scale"],
        config.batch_size,
        preprocessor=result["preprocessor"],
    )
    test_loss, test_scores = evaluate(result["model"], test_batches, torch.nn.BCEWithLogitsLoss())
    metrics = {
        "validation": classification_metrics(validation_labels, validation_scores, threshold),
        "test": {
            "loss": test_loss,
            **classification_metrics([sample.target.label for sample in test], test_scores, threshold),
        },
    }
    normalization = {"mean": result["mean"].tolist(), "scale": result["scale"].tolist()}
    if result["preprocessor"] is not None:
        normalization["impute"] = result["preprocessor"]["impute"].tolist()
        if result["preprocessor"]["clip_low"] is not None:
            normalization["clip_low"] = result["preprocessor"]["clip_low"].tolist()
            normalization["clip_high"] = result["preprocessor"]["clip_high"].tolist()

    metadata = {
        "model": "RiskLSTM",
        "source": source_name,
        "torch_version": str(torch.__version__),
        "features": features,
        "window": args.window,
        "validation_start": dates[0].isoformat(),
        "test_start": dates[1].isoformat(),
        "observed_through": dates[2].isoformat(),
        "samples": counts,
        "excluded_label_windows": excluded,
        "training": asdict(config),
        "best_epoch": result["best_epoch"],
        "threshold": threshold,
        "normalization": normalization,
    }
    if args.v4finbench:
        metadata["dataset"] = KAGGLE_DATASET_REF
        metadata["v4_task"] = args.v4_task
    print("[5/5] Đang lưu trọng số model.pt, cấu hình và chỉ số đánh giá...", flush=True)
    state_dict = {k: v.cpu() for k, v in result["model"].state_dict().items()}
    destination = write_run(
        args.output_dir, state_dict, metadata, result["history"], metrics
    )
    print(f"Test average precision: {metrics['test']['average_precision']:.4f}", flush=True)
    print(f"Saved run: {destination}", flush=True)
    return destination


def main() -> None:
    args = parse_args()
    try:
        run(args)
    except ModuleNotFoundError as exc:
        if exc.name not in {"torch", "sklearn"}:
            raise
        raise SystemExit("Install training dependencies with: python -m pip install -r requirements-training.txt") from exc
    except (OSError, ValueError, RuntimeError) as exc:
        raise SystemExit(f"Training failed: {exc}") from exc


if __name__ == "__main__":
    main()
