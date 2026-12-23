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
from evaluation.temporal import (
    resolve_temporal_split_by_ratios,
    split_windows,
    validate_split_ratios,
)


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
    parser.add_argument(
        "--split-ratios",
        nargs=3,
        type=float,
        metavar=("TRAIN_PCT", "VAL_PCT", "TEST_PCT"),
        help="Chronological split percentages summing to 100.",
    )
    parser.add_argument("--window", type=positive_int, default=6)
    parser.add_argument("--epochs", type=positive_int, default=20)
    parser.add_argument("--patience", type=positive_int, default=4)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--hidden-size", type=positive_int, default=32)
    parser.add_argument("--experiment", choices=("E1", "E2", "E3", "E4"), default="E1")
    parser.add_argument("--negative-ratio", type=int, choices=(1, 3, 5, 10), default=5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts"))
    args = parser.parse_args()
    dates = (args.validation_start, args.test_start, args.observed_through)
    if args.split_ratios is not None:
        if any(dates):
            parser.error("--split-ratios cannot be combined with --validation-start/--test-start/--observed-through")
        try:
            args.split_ratios = validate_split_ratios(*args.split_ratios)
        except ValueError as exc:
            parser.error(str(exc))
    if args.csv and (not args.features or (not all(dates) and args.split_ratios is None)):
        parser.error(
            "--csv requires --features and either (--validation-start, --test-start, --observed-through) or --split-ratios"
        )
    if args.demo and (args.features or any(dates) or args.split_ratios is not None):
        parser.error("--demo supplies its own features and dates")
    if args.v4finbench and any(dates) and not all(dates):
        parser.error("--v4finbench requires either all three split dates, --split-ratios, or none")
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
            else (None if args.split_ratios is not None else V4_DEFAULT_DATES)
        )
        source_name = f"v4finbench:{args.v4_task}"
    else:
        features = args.features
        dates = (
            (args.validation_start, args.test_start, args.observed_through)
            if args.validation_start
            else None
        )
        observations = read_observations(args.csv, features)
        source_name = str(args.csv)

    print(f"[2/5] Đang tạo cửa sổ thời gian (window={args.window}) và chia tập chống rò rỉ nhãn...", flush=True)
    windows = build_windows(observations, args.window)
    if dates is None:
        resolved = resolve_temporal_split_by_ratios(windows, args.split_ratios)
        dates = (
            resolved["validation_start"],
            resolved["test_start"],
            resolved["observed_through"],
        )
    splits = split_windows(windows, *dates)
    for split_name, part in splits.items():
        if {w.target.label for w in part} != {0, 1}:
            raise ValueError(f"Tập {split_name} cần đủ hai nhãn sau khi chia theo thời gian.")
    counts = {name: len(split) for name, split in splits.items()}
    excluded = len(windows) - sum(counts.values())
    print(f"Windows: {counts}, excluded by label dates: {excluded}", flush=True)

    from preprocessing.undersampling import class_counts, undersample_train
    if args.experiment in ("E2", "E4"):
        sampled, sampling_stats = undersample_train(splits["train"], args.negative_ratio, seed=42)
        splits = {**splits, "train": sampled}
        sampling_stats["enabled"] = True
    else:
        train_counts = class_counts(splits["train"])
        sampling_stats = {"enabled": False, "before": train_counts, "after": train_counts}
    print(f"Training sampling: {sampling_stats}", flush=True)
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
        weighted_bce=args.experiment in ("E3", "E4"),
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
        "experiment": args.experiment,
        "sampling": sampling_stats,
        "samples": counts,
        "excluded_label_windows": excluded,
        "pos_weight": result["pos_weight"],
        "training": asdict(config),
        "best_epoch": result["best_epoch"],
        "threshold": threshold,
        "normalization": normalization,
    }
    if args.split_ratios is not None:
        metadata["split_ratios"] = {
            "train": args.split_ratios[0],
            "validation": args.split_ratios[1],
            "test": args.split_ratios[2],
        }
    if args.v4finbench:
        metadata["dataset"] = KAGGLE_DATASET_REF
        metadata["v4_task"] = args.v4_task
        metadata["max_companies"] = args.max_companies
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
