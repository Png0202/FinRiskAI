"""Dataset, model registry, and Kaggle Cloud screens for the local dashboard."""
import ast
import csv
import errno
import json
import os
import re
import secrets
import shutil
import sqlite3
import tempfile
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from flask import (Blueprint, abort, current_app, flash, jsonify, redirect, render_template,
                   request, send_file, session, url_for)
from werkzeug.utils import secure_filename

from backend.csv_import import clean_financial_csv, export_zscores
from backend.dataset_profile import (
    csv_split_buckets,
    parquet_profile,
    parquet_split_buckets,
    serialize_buckets,
)
from backend.cloud import (ROOT, OUTPUTS, import_outputs, kaggle, kaggle_account, kaggle_cli,
                           remote_logs, remote_status)
from backend.training_worker import (
    CANCEL_FLAG,
    append_log,
    save_job,
    terminate_pid,
    worker_subprocess_env,
)
from evaluation.temporal import (
    resolve_split_from_buckets,
    resolve_temporal_split_by_ratios,
    split_windows,
    validate_split_ratios,
)
from preprocessing.sequences import build_windows, parse_date, read_observations
from preprocessing.v4finbench import (
    DEFAULT_DATES as V4_DEFAULT_DATES,
    DEFAULT_TASK as V4_DEFAULT_TASK,
    KAGGLE_DATASET_REF,
    TASK_HORIZONS,
    catalog_features,
    resolve_task_parquet,
)

studio = Blueprint("studio", __name__)
refresh_lock = Lock()
STATUS = {"starting": "Đang khởi chạy", "submitted": "Đã gửi Kaggle", "queued": "Đang xếp hàng",
          "running": "Đang huấn luyện", "complete": "Hoàn tất", "error": "Lỗi", "unconfirmed": "Chưa xác nhận",
          "failed": "Thất bại", "canceled": "Đã hủy", "cancelled": "Đã hủy"}
EXPERIMENTS = {
    "E1": "Baseline · Không cân bằng · BCE gốc",
    "E2": "Random Undersampling (chỉ tập Train)",
    "E3": "Weighted BCEWithLogitsLoss (pos_weight từ Train)",
    "E4": "Random Undersampling + Weighted BCE",
}
EXPERIMENT_CARDS = (
    {
        "code": "E1",
        "title": "Baseline (Nguyên bản)",
        "sampling_badge": "Không giảm mẫu",
        "loss_badge": "BCE gốc (pos_weight = 1.0)",
        "summary": "Giữ nguyên 100% cửa sổ Train sau chia thời gian và huấn luyện bằng hàm mất mát BCEWithLogitsLoss tiêu chuẩn.",
    },
    {
        "code": "E2",
        "title": "Random Undersampling",
        "sampling_badge": "Giảm mẫu âm Train (k:1)",
        "loss_badge": "BCE gốc (pos_weight = 1.0)",
        "summary": "Chỉ áp dụng trên tập Train: giữ nguyên toàn bộ nhãn dương và lấy ngẫu nhiên không lặp tối đa k × N_dương nhãn âm (seed=42, giữ thứ tự thời gian).",
    },
    {
        "code": "E3",
        "title": "Weighted BCE",
        "sampling_badge": "Không giảm mẫu",
        "loss_badge": "Weighted BCE (pos_weight = N_âm / N_dương)",
        "summary": "Giữ nguyên toàn bộ dữ liệu Train (không bỏ mẫu nào), chỉ tăng trọng số phạt sai sót trên lớp dương trực tiếp trong hàm mất mát BCEWithLogitsLoss.",
    },
    {
        "code": "E4",
        "title": "Undersampling + Weighted BCE",
        "sampling_badge": "Giảm mẫu âm Train (k:1)",
        "loss_badge": "Weighted BCE (tính sau giảm mẫu)",
        "summary": "Giảm mẫu âm trên tập Train trước theo tỷ lệ k:1, sau đó tính pos_weight = N_âm_sau / N_dương trên chính tập Train sau giảm mẫu.",
    },
)
NEGATIVE_RATIOS = (1, 3, 5, 10)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def artifacts():
    return Path(current_app.config["ARTIFACTS"])


def dataset_root():
    return Path(current_app.config["STUDIO_DATA"])


def train_python():
    path = ROOT / ".venv-train" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(path) if path.is_file() else sys.executable


def v4_task_parquet_path(task: str) -> Path | None:
    if "V4_DATA_DIR" in current_app.config:
        candidate = Path(current_app.config["V4_DATA_DIR"]) / TASK_HORIZONS[task][1]
        return candidate if candidate.is_file() else None
    try:
        return resolve_task_parquet(task)
    except FileNotFoundError:
        return None


def dataset_split_profiles(key: str) -> dict:
    if key == "v4finbench":
        profiles = {}
        for code, (horizon, _filename, _desc) in TASK_HORIZONS.items():
            path = v4_task_parquet_path(code)
            buckets = parquet_split_buckets(path, horizon) if path is not None else None
            profiles[code] = {
                "buckets": serialize_buckets(buckets),
                "firstYear": 2006,
                "lastYear": 2021,
                "horizonYears": horizon,
            }
        return profiles
    buckets = csv_split_buckets(dataset_root() / key / "selected.csv")
    return {"default": {"buckets": serialize_buckets(buckets)}}


def v4finbench_info():
    root = Path(current_app.config.get("V4_DATA_DIR", ROOT / "data/raw/v4finbench"))
    base = parquet_profile(root / "company_years.parquet", labeled=False)
    path = v4_task_parquet_path(V4_DEFAULT_TASK)
    measured = parquet_profile(path, labeled=True) if path is not None else None
    features = measured["features"] if measured else catalog_features()
    return dict(
        id="v4finbench",
        name="V4FinBench · Financial Distress Benchmark",
        source_type="kaggle",
        kaggle_ref=KAGGLE_DATASET_REF,
        features=features,
        companies=measured["companies"] if measured else None,
        rows=measured["rows"] if measured else None,
        base=base, measured=measured,
        tasks=TASK_HORIZONS,
        default_task=V4_DEFAULT_TASK,
        default_dates=tuple(d.isoformat() for d in V4_DEFAULT_DATES),
    )


@studio.app_context_processor
def csrf_context():
    if "form_key" not in session:
        session["form_key"] = secrets.token_urlsafe(32)
    return {
        "form_key": session["form_key"],
        "status_names": STATUS,
        "experiment_labels": EXPERIMENTS,
        "negative_ratios": NEGATIVE_RATIOS,
    }


@studio.before_request
def verify_form():
    if request.endpoint == "studio.upload":
        # Multipart files spool onto the temp volume before staging on the dataset volume.
        destination = dataset_root()
        volume = next(p for p in (destination, *destination.parents) if p.is_dir())
        request.max_content_length = min(shutil.disk_usage(volume).free,
                                         shutil.disk_usage(tempfile.gettempdir()).free)
    if request.method == "POST" and not secrets.compare_digest(
        session.get("form_key", "!"), request.form.get("form_key", "")
    ):
        abort(400, "Phiên biểu mẫu đã hết hạn. Tải lại trang.")


def dataset(key):
    if key == "v4finbench":
        return v4finbench_info()
    if not re.fullmatch("[a-f0-9]{32}", key):
        abort(404)
    path = dataset_root() / key / "dataset.json"
    if not path.is_file():
        abort(404)
    return read(path)


def model_dir(key):
    if not re.fullmatch("lstm-[a-f0-9]{32}", key):
        abort(404)
    directory = artifacts() / key
    try:
        if all((directory / n).is_file() for n in OUTPUTS):
            config = read(directory / "config.json")
            if config.get("source") != "synthetic":
                return directory
    except (OSError, ValueError):
        pass
    abort(404)


def saved_runs():
    for path in sorted(artifacts().glob("lstm-*")):
        if not re.fullmatch("lstm-[a-f0-9]{32}", path.name):
            continue
        try:
            if all((path / n).is_file() for n in OUTPUTS):
                config = read(path / "config.json")
                report = read(path / "metrics.json")
                if isinstance(config, dict) and isinstance(report, dict) and config.get("source") != "synthetic":
                    yield path.name, config, report
        except (OSError, ValueError):
            continue


def parse_confusion_matrix(block):
    if not isinstance(block, dict):
        return None
    matrix = block.get("confusion_matrix")
    if not isinstance(matrix, list) or len(matrix) != 2:
        return None
    if not all(isinstance(row, list) and len(row) == 2 and
               all(type(n) is int and n >= 0 for n in row) for row in matrix):
        return None
    if sum(map(sum, matrix)) > 2**53 - 1:
        return None
    return {"tn": matrix[0][0], "fp": matrix[0][1], "fn": matrix[1][0], "tp": matrix[1][1], "raw": matrix}


def verified_job_max_companies(model_key: str) -> int | None:
    """Resolve max_companies only from a verifiably linked Studio job.json; never guess."""
    if not re.fullmatch("lstm-[a-f0-9]{32}", model_key):
        return None
    job_id = model_key[5:]
    path = artifacts() / "jobs" / job_id / "job.json"
    if not path.is_file():
        return None
    try:
        job = read(path)
    except (OSError, ValueError):
        return None
    if not isinstance(job, dict) or job.get("id") != job_id or job.get("model") != model_key:
        return None
    explicit = job.get("max_companies")
    if type(explicit) is int and explicit >= 0:
        return explicit
    args = job.get("args")
    if isinstance(args, list) and "--v4finbench" in args:
        if "--max-companies" in args:
            idx = args.index("--max-companies")
            if idx + 1 < len(args):
                try:
                    value = int(args[idx + 1])
                    if value >= 0:
                        return value
                except (TypeError, ValueError):
                    return None
            return None
        return 0
    return None


def comparison_signature(
    config: dict,
    test_cm: dict | None = None,
    linked_max_companies: int | None = None,
) -> tuple[str, str, list[str]]:
    source = config.get("source")
    dataset_ref = config.get("dataset")
    v4_task = config.get("v4_task")
    window = config.get("window")
    features = config.get("features") if isinstance(config.get("features"), list) else []
    val_start = config.get("validation_start")
    test_start = config.get("test_start")
    obs_end = config.get("observed_through")
    max_companies = config.get("max_companies")
    if max_companies is None and isinstance(config.get("training"), dict):
        max_companies = config["training"].get("max_companies")
    if max_companies is None:
        max_companies = linked_max_companies
    samples = config.get("samples") if isinstance(config.get("samples"), dict) else {}
    samples_test = samples.get("test")
    test_total = (
        test_cm["tn"] + test_cm["fp"] + test_cm["fn"] + test_cm["tp"]
        if test_cm is not None
        else samples_test
    )
    test_pos = (test_cm["tp"] + test_cm["fn"]) if test_cm is not None else None
    test_neg = (test_cm["tn"] + test_cm["fp"]) if test_cm is not None else None

    missing = []
    if not source:
        missing.append("nguồn dữ liệu")
    if window is None:
        missing.append("cửa sổ")
    if not features:
        missing.append("tập đặc trưng")
    if not (val_start and test_start and obs_end):
        missing.append("mốc chia thời gian")
    if test_total is None:
        missing.append("quy mô tập test")
    if isinstance(source, str) and source.startswith("v4finbench:") and max_companies is None:
        missing.append("max_companies")

    key = json.dumps(
        [
            source,
            dataset_ref,
            v4_task,
            max_companies,
            window,
            features,
            val_start,
            test_start,
            obs_end,
            samples_test,
            test_total,
            test_pos,
            test_neg,
        ],
        ensure_ascii=False,
        separators=(",", ":"),
    )
    parts = [
        str(source or "—"),
        f"{window} kỳ" if window is not None else "— kỳ",
        f"{len(features)} đặc trưng",
    ]
    if max_companies is not None:
        parts.append(f"max_companies={max_companies}")
    parts.append(f"val≥{val_start or '—'} · test≥{test_start or '—'} · obs≤{obs_end or '—'}")
    if test_total is not None:
        if test_pos is not None and test_neg is not None:
            parts.append(f"test={test_total} ({test_pos}+/{test_neg}-)")
        else:
            parts.append(f"test={test_total}")
    return key, " · ".join(parts), missing


def unit_metric(block, key):
    if not isinstance(block, dict):
        return None
    value = block.get(key)
    if type(value) in (int, float) and 0 <= value <= 1:
        return float(value)
    return None


def models():
    result = []
    for key, config, report in saved_runs():
        if not isinstance(report.get("test"), dict):
            continue
        test_cm = parse_confusion_matrix(report["test"])
        linked_max = verified_job_max_companies(key) if config.get("max_companies") is None else None
        comp_key, comp_label, missing_fields = comparison_signature(
            config, test_cm, linked_max_companies=linked_max
        )
        result.append(dict(
            id=key,
            config=config,
            metrics=report["test"],
            roc_auc=unit_metric(report["test"], "roc_auc"),
            validation=report.get("validation") if isinstance(report.get("validation"), dict) else None,
            test_cm=test_cm,
            val_cm=parse_confusion_matrix(report.get("validation")),
            comparison_key=comp_key,
            comparison_label=comp_label,
            comparison_missing=missing_fields,
        ))
    return result


def recorded_v4_metrics():
    results = []
    sources = {f"v4finbench:{task}" for task in TASK_HORIZONS}
    for key, config, report in saved_runs():
        source = config.get("source")
        if not isinstance(source, str) or source not in sources:
            continue
        for split in ("test", "validation"):
            block = report.get(split)
            parsed = parse_confusion_matrix(block)
            if parsed is None:
                continue
            result = dict(run=key, model=config.get("model") or "LSTM", source=source,
                          split=split, matrix=parsed["raw"])
            if isinstance(config.get("experiment"), str):
                result["experiment"] = config["experiment"]
            for name, value in (("threshold", config.get("threshold")),
                                ("average_precision", block.get("average_precision")),
                                ("brier_score", block.get("brier_score"))):
                if type(value) in (float, int) and 0 <= value <= 1:
                    result[name] = value
            results.append(result)
    return results


def jobs():
    result = []
    for path in artifacts().glob("jobs/*/job.json"):
        try:
            result.append(read(path))
        except (OSError, ValueError, KeyError):
            continue
    return sorted(result, key=lambda j: j["created"], reverse=True)


@studio.get("/datasets")
def datasets():
    items = [v4finbench_info()]
    for path in sorted(dataset_root().glob("*/dataset.json")):
        try:
            items.append(read(path))
        except (OSError, ValueError):
            continue
    return render_template("studio/datasets.html", items=items)


@studio.post("/datasets/upload")
def upload():
    file = request.files.get("csv")
    try:
        if not file or not file.filename.lower().endswith(".csv"):
            raise ValueError("Chọn tệp CSV mã hóa UTF-8.")
        root = dataset_root()
        root.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=root) as temp:
            directory = Path(temp) / "dataset"
            directory.mkdir()
            original = directory / "original.csv"
            file.save(original)
            summary = clean_financial_csv(original, directory / "selected.csv", Path(temp) / "index.sqlite")
            cutoff = request.form.get("normalization_cutoff", "").strip()
            if cutoff:
                summary["normalization"] = export_zscores(directory / "selected.csv", directory / "standardized.csv",
                                                          summary["features"], cutoff)
            key = uuid4().hex
            name = secure_filename(file.filename) or "dataset.csv"
            info = dict(id=key, name=name, source_type="csv", **summary)
            (directory / "dataset.json").write_text(json.dumps(info), encoding="utf-8")
            directory.rename(root / key)
        flash(f"Đã tải lên và kiểm tra bộ dữ liệu «{name}».", "ok")
        return redirect(url_for("studio.dataset_detail", key=key), code=303)
    except (ValueError, csv.Error) as error:
        flash(str(error), "error")
        return redirect(url_for("studio.datasets"), code=303)
    except (OSError, sqlite3.OperationalError) as error:
        if (getattr(error, "errno", None) != errno.ENOSPC and
                getattr(error, "sqlite_errorcode", None) != sqlite3.SQLITE_FULL):
            raise
        flash("Ổ đĩa không đủ chỗ để lưu và xử lý CSV. Hãy giải phóng dung lượng rồi tải lại.", "error")
        return redirect(url_for("studio.datasets"), code=303)


@studio.get("/datasets/<key>/<export>.csv")
def download_csv(key, export):
    item = dataset(key)
    if item.get("source_type") != "csv" or export not in {"cleaned", "standardized"}:
        abort(404)
    if export == "standardized" and not item.get("normalization"):
        abort(404)
    path = dataset_root() / key / ("selected.csv" if export == "cleaned" else "standardized.csv")
    if not path.is_file():
        abort(404)
    return send_file(path, as_attachment=True, download_name=f"{export}.csv")


def selected_train_config(key: str, item: dict) -> dict:
    """Parse optional query params safely so dataset <-> imbalance navigation preserves user choices."""
    is_v4 = key == "v4finbench"
    default_ratios = (60, 20, 20) if is_v4 else (70, 15, 15)
    args = request.args

    exp = (args.get("experiment") or "E1").strip().upper()
    if exp not in EXPERIMENTS:
        exp = "E1"

    try:
        neg_ratio = int((args.get("negative-ratio") or "5").strip())
        if neg_ratio not in NEGATIVE_RATIOS:
            neg_ratio = 5
    except ValueError:
        neg_ratio = 5

    def bounded_int(name: str, default: int, lo: int, hi: int) -> int:
        raw = (args.get(name) or "").strip()
        if not raw:
            return default
        try:
            val = int(raw)
            return val if lo <= val <= hi else default
        except ValueError:
            return default

    def safe_pct(name: str, default: float) -> str:
        raw = (args.get(name) or "").strip()
        if not raw:
            return f"{default:g}"
        try:
            val = float(raw)
            if 1 <= val <= 98:
                return f"{val:g}"
        except ValueError:
            pass
        return f"{default:g}"

    provider = (args.get("provider") or ("kaggle" if is_v4 else "local")).strip().lower()
    if provider not in ("kaggle", "local"):
        provider = "kaggle" if is_v4 else "local"

    device = (args.get("device") or ("cuda" if is_v4 else "cpu")).strip().lower()
    if device not in ("cpu", "cuda"):
        device = "cuda" if is_v4 else "cpu"

    v4_task = (args.get("v4-task") or item.get("default_task") or V4_DEFAULT_TASK).strip()
    if v4_task not in TASK_HORIZONS:
        v4_task = V4_DEFAULT_TASK

    return {
        "experiment": exp,
        "negative_ratio": neg_ratio,
        "window": bounded_int("window", 3 if is_v4 else 6, 1, 60),
        "epochs": bounded_int("epochs", 20, 1, 200),
        "train_pct": safe_pct("train-pct", default_ratios[0]),
        "val_pct": safe_pct("val-pct", default_ratios[1]),
        "test_pct": safe_pct("test-pct", default_ratios[2]),
        "provider": provider,
        "device": device,
        "v4_task": v4_task,
        "max_companies": bounded_int("max-companies", 0, 0, 250000),
    }


@studio.get("/datasets/<key>")
def dataset_detail(key):
    item = dataset(key)
    return render_template("studio/dataset.html", item=item, nonce=uuid4().hex,
                           train_cfg=selected_train_config(key, item),
                           recorded_results=recorded_v4_metrics() if key == "v4finbench" else [],
                           split_profiles=dataset_split_profiles(key),
                           account=kaggle_account())


@studio.get("/datasets/<key>/imbalance")
def dataset_imbalance(key):
    item = dataset(key)
    return render_template("studio/imbalance.html", item=item,
                           train_cfg=selected_train_config(key, item),
                           experiment_cards=EXPERIMENT_CARDS,
                           split_profiles=dataset_split_profiles(key))


def number(name, maximum, minimum=1):
    try:
        value = int(request.form.get(name, ""))
        if minimum <= value <= maximum:
            return value
    except ValueError:
        pass
    raise ValueError(f"{name} phải nằm trong khoảng {minimum}–{maximum}.")


def ratio_value(name):
    try:
        return float(request.form.get(name, ""))
    except ValueError as exc:
        raise ValueError("Nhập tỷ lệ phần trăm hợp lệ cho Training Set, Validation Set và Testing Set.") from exc


@studio.post("/train/<key>")
def train(key):
    item = dataset(key)
    try:
        job_id = request.form.get("nonce", "")
        if not re.fullmatch("[a-f0-9]{32}", job_id):
            raise ValueError("Biểu mẫu không hợp lệ. Hãy tải lại trang.")
        folder = artifacts() / "jobs" / job_id
        epochs, window = number("epochs", 200), number("window", 60)
        experiment = request.form.get("experiment", "E1").strip().upper()
        if experiment not in EXPERIMENTS:
            raise ValueError("Chọn cấu hình thí nghiệm hợp lệ (E1–E4).")
        raw_ratio = request.form.get("negative-ratio", "").strip()
        if raw_ratio:
            try:
                negative_ratio = int(raw_ratio)
            except ValueError as exc:
                raise ValueError("Tỷ lệ undersampling phải là một trong các giá trị: 1, 3, 5, 10.") from exc
            if negative_ratio not in NEGATIVE_RATIOS:
                raise ValueError("Tỷ lệ undersampling phải là một trong các giá trị: 1, 3, 5, 10.")
        else:
            negative_ratio = 5
        exp_args = ["--experiment", experiment]
        if experiment in ("E2", "E4"):
            exp_args.extend(["--negative-ratio", str(negative_ratio)])
        provider = request.form.get("provider")
        device = request.form.get("device", "cpu")
        if provider not in ("local", "kaggle") or device not in ("cpu", "cuda") or (provider == "local" and device != "cpu"):
            raise ValueError("Chọn CPU cục bộ hoặc CPU/GPU Kaggle.")
        reference = None
        if provider == "kaggle":
            user = request.form.get("username", "").strip().lower()
            if not re.fullmatch("[a-z0-9][a-z0-9_-]{1,48}", user) or not request.form.get("consent"):
                raise ValueError("Điền tài khoản Kaggle và xác nhận gửi kernel riêng tư.")
            if not kaggle_cli():
                raise ValueError("Chưa cài Kaggle CLI.")
            reference = f"{user}/finrisk-{job_id[:16]}"

        explicit_dates = None
        ratios = None
        split_args = []
        if any(field in request.form for field in ("train-pct", "val-pct", "test-pct")):
            ratios = validate_split_ratios(
                ratio_value("train-pct"), ratio_value("val-pct"), ratio_value("test-pct")
            )
            split_args = ["--split-ratios", *(f"{val:g}" for val in ratios)]
        else:
            dates = []
            for field in ("validation-start", "test-start", "observed-through"):
                value = request.form.get(field, "")
                dates.append(parse_date(value))
                split_args.extend(["--" + field, value])
            if not dates[0] < dates[1] <= dates[2]:
                raise ValueError("Mốc chia thời gian cần thỏa: bắt đầu validation < bắt đầu test <= ngày quan sát nhãn.")
            explicit_dates = tuple(dates)

        csv_path = None
        dataset_sources = []
        job_name = item["name"]
        job_max_companies = None
        if key == "v4finbench":
            v4_task = request.form.get("v4-task", V4_DEFAULT_TASK)
            if v4_task not in TASK_HORIZONS:
                raise ValueError("Chọn khoảng dự báo V4FinBench hợp lệ (h1–h6).")
            max_companies = number("max-companies", 250000, minimum=0) if request.form.get("max-companies") else 0
            job_max_companies = max_companies
            local_parquet = v4_task_parquet_path(v4_task)
            if provider == "local":
                if local_parquet is None:
                    raise ValueError(
                        "Bộ V4FinBench (~5.18 GB) gắn trực tiếp trên Kaggle Cloud. Hãy chọn Kaggle Cloud hoặc đặt tệp Parquet vào data/raw/v4finbench/."
                    )
            else:
                dataset_sources = [KAGGLE_DATASET_REF]
            if ratios is not None and max_companies == 0 and local_parquet is not None:
                buckets = parquet_split_buckets(local_parquet, TASK_HORIZONS[v4_task][0])
                if buckets:
                    v4_summary = resolve_split_from_buckets(buckets, window, ratios)
                    for split_name, stats in v4_summary["splits"].items():
                        if stats["positive"] == 0 or stats["negative"] == 0:
                            raise ValueError(f"Tập {split_name} cần đủ hai nhãn sau khi chia theo thời gian.")
            args = ["--v4finbench", "--v4-task", v4_task, "--epochs", str(epochs),
                    "--window", str(window), "--device", device, *exp_args, *split_args]
            if provider == "local" and "V4_DATA_DIR" in current_app.config and local_parquet is not None:
                args.extend(["--v4-parquet", str(local_parquet)])
            if max_companies > 0:
                args.extend(["--max-companies", str(max_companies)])
            job_name = f"V4FinBench ({v4_task})"
        else:
            csv_path = str(dataset_root() / key / "selected.csv")
            args = ["--epochs", str(epochs), "--window", str(window), "--device", device,
                    "--features", *item["features"], *exp_args, *split_args]
            rows = read_observations(Path(csv_path), item["features"])
            built_windows = build_windows(rows, window)
            if explicit_dates is not None:
                check_dates = explicit_dates
            else:
                resolved = resolve_temporal_split_by_ratios(built_windows, ratios)
                check_dates = (
                    resolved["validation_start"],
                    resolved["test_start"],
                    resolved["observed_through"],
                )
            for split, windows in split_windows(built_windows, *check_dates).items():
                if {w.target.label for w in windows} != {0, 1}:
                    raise ValueError(f"Tập {split} cần đủ hai nhãn sau khi chia theo thời gian.")

        if (folder / "job.json").is_file():
            try:
                existing = read(folder / "job.json")
            except (OSError, ValueError):
                existing = None
            terminal_states = {"complete", "error", "failed", "canceled", "cancelled"}
            if (
                isinstance(existing, dict)
                and existing.get("status") not in terminal_states
                and existing.get("provider") == provider
                and existing.get("args") == args
            ):
                return redirect(url_for("studio.job_detail", key=job_id), code=303)
            job_id = uuid4().hex
            folder = artifacts() / "jobs" / job_id
            if provider == "kaggle":
                reference = f"{user}/finrisk-{job_id[:16]}"

        folder.parent.mkdir(parents=True, exist_ok=True)
        try:
            folder.mkdir()
        except FileExistsError:
            return redirect(url_for("studio.job_detail", key=job_id, watch=1), code=303)
        job = dict(id=job_id, name=job_name, dataset_key=key, provider=provider, reference=reference, args=args,
                   experiment=experiment,
                   negative_ratio=negative_ratio if experiment in ("E2", "E4") else None,
                   max_companies=job_max_companies,
                   csv=csv_path, dataset_sources=dataset_sources, artifacts=str(artifacts()),
                   status="starting", created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        save_job(folder, job)
        try:
            proc = subprocess.Popen([train_python(), "-m", "backend.training_worker", str(folder)], cwd=ROOT,
                                    stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                    env=worker_subprocess_env(),
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if isinstance(getattr(proc, "pid", None), int):
                job["worker_pid"] = proc.pid
                save_job(folder, job)
            session.pop("_flashes", None)
            flash("Đã khởi tạo tác vụ huấn luyện.", "ok")
        except OSError:
            job.update(status="error", error="Không khởi động được Python huấn luyện.")
            save_job(folder, job)
            session.pop("_flashes", None)
            flash(job["error"], "error")
        return redirect(url_for("studio.job_detail", key=job_id, watch=1), code=303)
    except ValueError as error:
        flash(str(error), "error")
        return redirect(url_for("studio.dataset_detail", key=key), code=303)


def job_folder(key):
    path = artifacts() / "jobs" / key
    if not re.fullmatch("[a-f0-9]{32}", key) or not (path / "job.json").is_file():
        abort(404)
    return path


def combined_job_log(folder):
    local_file = folder / "training.log"
    remote_file = folder / "remote.log"
    local_text = local_file.read_text(encoding="utf-8", errors="replace") if local_file.is_file() else ""
    remote_text = remote_file.read_text(encoding="utf-8", errors="replace") if remote_file.is_file() else ""
    if remote_text.strip():
        merged = f"{local_text.rstrip()}\n\n--- Nhật ký thực thi từ Kaggle Kernel ---\n{remote_text.lstrip()}"
    else:
        merged = local_text
    return merged.strip()[-8000:]


def job_dataset_key(job: dict) -> str | None:
    explicit = job.get("dataset_key")
    if isinstance(explicit, str) and (explicit == "v4finbench" or re.fullmatch("[a-f0-9]{32}", explicit)):
        return explicit
    args = job.get("args")
    if isinstance(args, list) and "--v4finbench" in args:
        return "v4finbench"
    csv_path = job.get("csv")
    if isinstance(csv_path, str):
        parent_name = Path(csv_path).parent.name
        if re.fullmatch("[a-f0-9]{32}", parent_name):
            return parent_name
    return None


def _valid_class_counts(block) -> dict | None:
    if not isinstance(block, dict):
        return None
    pos = block.get("positive")
    neg = block.get("negative")
    tot = block.get("total")
    if all(type(v) is int and v >= 0 for v in (pos, neg, tot)) and pos + neg == tot:
        return {"positive": pos, "negative": neg, "total": tot}
    return None


def extract_real_job_sampling(folder: Path, job: dict, log_text: str) -> dict | None:
    """Extract real Train before/after sampling statistics from artifact config.json or pipeline log only."""
    raw_sampling = None
    pos_weight = None
    source_label = None
    model_key = job.get("model")
    if job.get("status") == "complete" and isinstance(model_key, str) and re.fullmatch("lstm-[a-f0-9]{32}", model_key):
        cfg_path = artifacts() / model_key / "config.json"
        if cfg_path.is_file():
            try:
                cfg = read(cfg_path)
                if isinstance(cfg, dict) and isinstance(cfg.get("sampling"), dict):
                    raw_sampling = cfg["sampling"]
                    pw = cfg.get("pos_weight")
                    if type(pw) in (int, float) and pw > 0:
                        pos_weight = float(pw)
                    source_label = "config.json"
            except (OSError, ValueError):
                pass

    if raw_sampling is None:
        matches = re.findall(r"Training sampling:\s*(\{[^\r\n]+\})", log_text)
        for candidate in reversed(matches):
            try:
                parsed = ast.literal_eval(candidate)
            except (ValueError, SyntaxError):
                continue
            if isinstance(parsed, dict):
                raw_sampling = parsed
                source_label = "training.log"
                break

    if not isinstance(raw_sampling, dict):
        return None
    before = _valid_class_counts(raw_sampling.get("before"))
    after = _valid_class_counts(raw_sampling.get("after"))
    if before is None or after is None:
        return None
    removed_negatives = max(0, before["negative"] - after["negative"])
    before_pos_pct = (100.0 * before["positive"] / before["total"]) if before["total"] else 0.0
    after_pos_pct = (100.0 * after["positive"] / after["total"]) if after["total"] else 0.0
    return {
        "enabled": bool(raw_sampling.get("enabled")),
        "seed": raw_sampling.get("seed"),
        "negative_per_positive": raw_sampling.get("negative_per_positive"),
        "before": before,
        "after": after,
        "removed_negatives": removed_negatives,
        "before_pos_pct": round(before_pos_pct, 2),
        "after_pos_pct": round(after_pos_pct, 2),
        "pos_weight": pos_weight,
        "source": source_label,
    }


def job_progress_snapshot(folder, job):
    log_text = combined_job_log(folder)
    status = job["status"]
    is_kaggle = job["provider"] == "kaggle"
    labels = (
        (
            "Đóng gói mã nguồn & cấu hình kernel riêng tư",
            "Đẩy kernel lên Kaggle Cloud",
            "Xếp hàng & huấn luyện mô hình trên Kaggle",
            "Tự động đồng bộ model.pt, config & metrics",
            "Mở trang Chi tiết mô hình",
        )
        if is_kaggle
        else (
            "Nạp dữ liệu & kiểm tra các quan sát",
            "Tạo cửa sổ thời gian & chia tập chống rò rỉ",
            "Huấn luyện mô hình RiskLSTM trên CPU",
            "Đánh giá PR-AUC, Recall, F1-Score & lưu trọng số",
            "Mở trang Chi tiết mô hình",
        )
    )
    epoch_matches = re.findall(
        r"Epoch\s+(\d+)/(\d+)\s+loss=([0-9.]+)\s+val_loss=([0-9.]+)", log_text
    )
    shimmer = False
    failed = status in ("error", "failed", "canceled", "cancelled")

    if status == "complete" and job.get("model"):
        percent, step = 100, 5
        action = "Hoàn tất huấn luyện và đồng bộ! Xem lại thống kê tiền xử lý bên dưới hoặc bấm «Mở Chi tiết mô hình»."
    elif failed:
        if is_kaggle:
            if "[4/5]" in log_text:
                step, percent = 4, 85
            elif "[3/5]" in log_text or epoch_matches:
                step, percent = 3, 45
            elif "[2/5]" in log_text:
                step, percent = 2, 20
            else:
                step, percent = 1, 0
        else:
            if "[5/5]" in log_text or "[4/5]" in log_text:
                step, percent = 4, 85
            elif epoch_matches:
                cur_ep, tot_ep, _tr_loss, _val_loss = epoch_matches[-1]
                step = 3
                percent = min(84, 22 + round(62 * int(cur_ep) / max(1, int(tot_ep))))
            elif "[3/5]" in log_text:
                step, percent = 3, 22
            elif "[2/5]" in log_text:
                step, percent = 2, 15
            else:
                step, percent = 1, 0
        action = job.get("error") or f"Tác vụ dừng ở trạng thái: {STATUS.get(status, status)}."
    elif status == "unconfirmed":
        step, percent, shimmer = 2, 28, True
        action = job.get("error") or "Chưa xác nhận phản hồi từ Kaggle. Hệ thống sẽ thử kiểm tra lại..."
    elif status == "starting":
        if is_kaggle:
            if "[2/5]" in log_text:
                step, percent, shimmer = 2, 22, True
                action = f"Đang đẩy kernel «{job.get('reference', '')}» lên Kaggle Cloud..."
            else:
                step, percent, shimmer = 1, 10, True
                action = "Đang đóng gói mã nguồn huấn luyện và cấu hình kernel riêng tư..."
        else:
            if "[5/5]" in log_text:
                step, percent = 4, 96
                action = "Đang lưu trọng số model.pt, cấu hình và chỉ số đánh giá..."
            elif "[4/5]" in log_text:
                step, percent = 4, 90
                action = "Đang chọn ngưỡng cảnh báo tối ưu và đánh giá trên tập test..."
            elif epoch_matches:
                cur_ep, tot_ep, tr_loss, val_loss = epoch_matches[-1]
                step = 3
                percent = min(88, 22 + round(66 * int(cur_ep) / max(1, int(tot_ep))))
                action = f"Đang huấn luyện Epoch {cur_ep}/{tot_ep} · loss={tr_loss} · val_loss={val_loss}"
            elif "[3/5]" in log_text:
                step, percent = 3, 22
                action = "Đang khởi tạo vòng lặp huấn luyện RiskLSTM..."
            elif "[2/5]" in log_text:
                step, percent = 2, 15
                action = "Đang tạo cửa sổ chuỗi thời gian và chia tập train/validation/test..."
            else:
                step, percent, shimmer = 1, 8, True
                action = "Đang nạp dữ liệu và kiểm tra các quan sát..."
    elif status == "submitted":
        step, percent, shimmer = 3, 34, True
        action = "Đã đẩy kernel lên Kaggle Cloud · Đang kiểm tra hàng đợi thực thi..."
    elif status == "queued":
        step, percent, shimmer = 3, 44, True
        action = "Đang xếp hàng chờ Kaggle cấp phát tài nguyên tính toán..."
    else:  # running
        step = 3
        if epoch_matches:
            cur_ep, tot_ep, tr_loss, val_loss = epoch_matches[-1]
            percent = min(88, 52 + round(36 * int(cur_ep) / max(1, int(tot_ep))))
            action = f"Kaggle đang huấn luyện Epoch {cur_ep}/{tot_ep} · loss={tr_loss} · val_loss={val_loss}"
        else:
            percent, shimmer = 65, True
            action = "Kernel đang thực thi huấn luyện mô hình trên Kaggle Cloud..."

    steps = []
    for idx, title in enumerate(labels, start=1):
        if percent == 100 or idx < step:
            state = "done"
        elif idx == step:
            state = "error" if failed else "active"
        else:
            state = "pending"
        steps.append({"title": title, "state": state})

    redirect_url = (
        url_for("studio.model_detail", key=job["model"])
        if status == "complete" and job.get("model")
        else None
    )
    return {
        "status": status,
        "status_label": STATUS.get(status, status),
        "percent": percent,
        "shimmer": shimmer,
        "current_action": action,
        "steps": steps,
        "log": log_text or "Đang chờ luồng nhật ký đầu tiên từ tiến trình huấn luyện...",
        "error": job.get("error"),
        "terminal": status in ("complete", "error", "failed", "canceled", "cancelled"),
        "redirect_url": redirect_url,
        "sampling_actual": extract_real_job_sampling(folder, job, log_text),
        "dataset_key": job_dataset_key(job),
    }


def sync_job_state(folder, key):
    with refresh_lock:
        job = read(folder / "job.json")
        if job["provider"] == "kaggle" and job.get("reference") and job["status"] not in (
            "starting", "complete", "error", "failed", "canceled", "cancelled"
        ):
            try:
                state = remote_status(job["reference"])
                if state in ("running", "complete", "error", "failed"):
                    rlog = remote_logs(job["reference"])
                    if rlog.strip():
                        (folder / "remote.log").write_text(rlog, encoding="utf-8")
                if state != job["status"]:
                    append_log(folder, f"Trạng thái Kaggle chuyển sang: {STATUS.get(state, state)}.")
                if state == "complete":
                    append_log(
                        folder,
                        "[4/5] Kernel Kaggle đã hoàn tất. Đang tự động tải model.pt, config.json và metrics.json...",
                    )
                    job["model"] = import_outputs(job["reference"], artifacts(), key)
                    append_log(folder, f"[5/5] Đã đồng bộ mô hình {job['model']} về Kho mô hình.")
                err = (
                    "Kernel trên Kaggle dừng do lỗi. Xem cửa sổ trạng thái hoặc mở liên kết kernel."
                    if state in ("error", "failed")
                    else None
                )
                job.update(status=state, error=err)
                save_job(folder, job)
            except (ValueError, OSError) as error:
                return job, str(error)
        return job, None


@studio.get("/jobs/<key>")
def job_detail(key):
    folder = job_folder(key)
    job = read(folder / "job.json")
    snapshot = job_progress_snapshot(folder, job)
    watch = request.args.get("watch") == "1"
    return render_template("studio/job.html", job=job, snapshot=snapshot, watch=watch)


@studio.post("/jobs/<key>/sync")
def sync(key):
    folder = job_folder(key)
    job, sync_error = sync_job_state(folder, key)
    if job["status"] == "complete" and job.get("model") and not job.get("notified"):
        with refresh_lock:
            latest = read(folder / "job.json")
            if not latest.get("notified"):
                latest["notified"] = True
                save_job(folder, latest)
                flash("Đã hoàn tất huấn luyện và tự động đồng bộ mô hình.", "ok")
            job = latest
    payload = job_progress_snapshot(folder, job)
    payload["sync_error"] = sync_error
    return jsonify(payload)


@studio.post("/jobs/<key>/cancel")
def cancel_job(key):
    folder = job_folder(key)
    terminal_states = {"complete", "error", "failed", "canceled", "cancelled"}
    with refresh_lock:
        job = read(folder / "job.json")
        if job.get("status") in terminal_states:
            flash("Tác vụ đã kết thúc, không thể hủy.", "error")
            return redirect(url_for("studio.job_detail", key=key), code=303)
        (folder / CANCEL_FLAG).write_text("1", encoding="utf-8")
        if job.get("provider") == "local":
            terminate_pid(job.get("trainer_pid"))
            terminate_pid(job.get("worker_pid"))
            job["status"] = "canceled"
            job["error"] = "Tác vụ huấn luyện đã bị hủy bởi người dùng."
            append_log(folder, "[Đã hủy] Người dùng đã yêu cầu hủy tác vụ huấn luyện cục bộ.")
            flash("Đã hủy tác vụ huấn luyện.", "ok")
        else:
            if job.get("status") == "starting":
                terminate_pid(job.get("worker_pid"))
            job["status"] = "canceled"
            job["error"] = (
                "Đã hủy theo dõi tác vụ trong Studio. Nếu kernel đã đẩy lên Kaggle Cloud, "
                "hãy mở liên kết kernel để dừng trên Kaggle nếu cần."
            )
            append_log(folder, "[Đã hủy] Người dùng đã hủy theo dõi tác vụ Kaggle trong Studio.")
            flash("Đã hủy theo dõi tác vụ trong Studio.", "ok")
        job.pop("trainer_pid", None)
        job.pop("worker_pid", None)
        save_job(folder, job)
    return redirect(url_for("studio.job_detail", key=key), code=303)


@studio.post("/jobs/<key>/refresh")
def refresh(key):
    folder = job_folder(key)
    job, sync_error = sync_job_state(folder, key)
    if sync_error:
        flash(sync_error, "error")
        return redirect(url_for("studio.job_detail", key=key), code=303)
    if job["status"] == "complete" and job.get("model"):
        with refresh_lock:
            latest = read(folder / "job.json")
            latest["notified"] = True
            save_job(folder, latest)
        flash("Đã hoàn tất huấn luyện và đồng bộ mô hình.", "ok")
        return redirect(url_for("studio.model_detail", key=job["model"]), code=303)
    flash(f"Trạng thái hiện tại: {STATUS.get(job['status'], job['status'])}.", "ok")
    return redirect(url_for("studio.job_detail", key=key), code=303)


@studio.route("/kaggle", methods=["GET", "POST"])
def connection():
    if request.method == "POST":
        try:
            kaggle("kernels", "list", "--mine", "--page-size", "1", timeout=25)
            account = kaggle_account()
            if account:
                flash(f"Kết nối thành công với tài khoản Kaggle: {account['username']}.", "ok")
            else:
                flash("Kết nối tài khoản Kaggle thành công.", "ok")
        except ValueError as error:
            flash(str(error), "error")
        return redirect(url_for("studio.connection"), code=303)
    cli_installed = bool(kaggle_cli())
    account = kaggle_account() if cli_installed else None
    return render_template("studio/kaggle.html", cli=cli_installed, account=account, jobs=jobs())


@studio.post("/kaggle/login")
def login():
    cli = kaggle_cli()
    if not cli:
        flash("Chưa cài Kaggle CLI. Xem hướng dẫn ở trang Kaggle.", "error")
        return redirect(url_for("studio.connection"), code=303)
    try:
        subprocess.Popen(
            [cli, "auth", "login", "--force"],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        flash("Đã mở trình duyệt đăng nhập Kaggle. Hoàn tất xác thực rồi bấm Kiểm tra kết nối.", "ok")
    except OSError:
        flash("Không mở được trình duyệt đăng nhập Kaggle.", "error")
    return redirect(url_for("studio.connection"), code=303)


@studio.get("/models")
def registry():
    items = models()
    groups = {}
    for item in items:
        groups.setdefault(item["comparison_key"], item["comparison_label"])
    comparison_groups = [{"key": k, "label": v} for k, v in groups.items()]
    unverified_runs = [item for item in items if item["comparison_missing"]]
    return render_template(
        "studio/models.html",
        models=items,
        comparison_groups=comparison_groups,
        unverified_runs=unverified_runs,
        jobs=jobs(),
    )


@studio.get("/models/<key>")
def model_detail(key):
    folder = model_dir(key)
    report = read(folder / "metrics.json")
    confusion_matrices = {
        split: parse_confusion_matrix(block)
        for split, block in report.items()
        if parse_confusion_matrix(block) is not None
    }
    return render_template("studio/model.html", key=key, config=read(folder / "config.json"),
                           metrics=report, confusion_matrices=confusion_matrices,
                           history=read(folder / "history.json"))
