"""Dataset, model registry, and Kaggle Cloud screens for the local dashboard."""
import csv
import json
import os
import re
import secrets
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from uuid import uuid4

from flask import (Blueprint, abort, current_app, flash, jsonify, redirect, render_template,
                   request, session, url_for)
from werkzeug.utils import secure_filename

from backend.cloud import (ROOT, OUTPUTS, import_outputs, kaggle, kaggle_account, kaggle_cli,
                           remote_logs, remote_status)
from backend.training_worker import append_log, save_job
from evaluation.temporal import split_windows
from preprocessing.sequences import METADATA, build_windows, parse_date, read_observations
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


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def artifacts():
    return Path(current_app.config["ARTIFACTS"])


def dataset_root():
    return Path(current_app.config["STUDIO_DATA"])


def train_python():
    path = ROOT / ".venv-train" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    return str(path) if path.is_file() else sys.executable


def v4finbench_info():
    features = catalog_features()
    return dict(
        id="v4finbench",
        name="V4FinBench · Financial Distress Benchmark",
        source_type="kaggle",
        kaggle_ref=KAGGLE_DATASET_REF,
        features=features,
        companies=203900,
        rows=1106879,
        tasks=TASK_HORIZONS,
        default_task=V4_DEFAULT_TASK,
        default_dates=tuple(d.isoformat() for d in V4_DEFAULT_DATES),
    )


@studio.app_context_processor
def csrf_context():
    if "form_key" not in session:
        session["form_key"] = secrets.token_urlsafe(32)
    return {"form_key": session["form_key"], "status_names": STATUS}


@studio.before_request
def verify_form():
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


def models():
    result = []
    for path in sorted(artifacts().glob("lstm-*")):
        if not re.fullmatch("lstm-[a-f0-9]{32}", path.name):
            continue
        try:
            if all((path / n).is_file() for n in OUTPUTS):
                config = read(path / "config.json")
                if config.get("source") == "synthetic":
                    continue
                result.append(dict(id=path.name, config=config,
                                   metrics=read(path / "metrics.json")["test"]))
        except (OSError, ValueError, KeyError):
            continue
    return result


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
            path = directory / "selected.csv"
            file.save(path)
            with path.open(encoding="utf-8-sig", newline="") as stream:
                columns = next(csv.reader(stream), [])
            features = [col for col in columns if col not in METADATA]
            if not 1 <= len(features) <= 256 or any(not f.strip() or f.startswith("-") for f in features):
                raise ValueError("CSV cần từ 1 đến 256 cột đặc trưng số có tên hợp lệ.")
            observations = read_observations(path, features)
            if not observations:
                raise ValueError("CSV chưa có quan sát.")
            build_windows(observations, 1)
            key = uuid4().hex
            name = secure_filename(file.filename) or "dataset.csv"
            info = dict(id=key, name=name, source_type="csv", features=features,
                        companies=len({r.company_id for r in observations}), rows=len(observations))
            (directory / "dataset.json").write_text(json.dumps(info), encoding="utf-8")
            directory.rename(root / key)
        flash(f"Đã tải lên và kiểm tra bộ dữ liệu «{name}».", "ok")
        return redirect(url_for("studio.dataset_detail", key=key), code=303)
    except (ValueError, csv.Error) as error:
        flash(str(error), "error")
        return redirect(url_for("studio.datasets"), code=303)


@studio.get("/datasets/<key>")
def dataset_detail(key):
    return render_template("studio/dataset.html", item=dataset(key), nonce=uuid4().hex,
                           account=kaggle_account())


def number(name, maximum, minimum=1):
    try:
        value = int(request.form.get(name, ""))
        if minimum <= value <= maximum:
            return value
    except ValueError:
        pass
    raise ValueError(f"{name} phải nằm trong khoảng {minimum}–{maximum}.")


@studio.post("/train/<key>")
def train(key):
    item = dataset(key)
    try:
        job_id = request.form.get("nonce", "")
        if not re.fullmatch("[a-f0-9]{32}", job_id):
            raise ValueError("Biểu mẫu không hợp lệ. Hãy tải lại trang.")
        folder = artifacts() / "jobs" / job_id
        if (folder / "job.json").is_file():
            return redirect(url_for("studio.job_detail", key=job_id), code=303)
        epochs, window = number("epochs", 200), number("window", 60)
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

        dates = []
        date_args = []
        for field in ("validation-start", "test-start", "observed-through"):
            value = request.form.get(field, "")
            dates.append(parse_date(value))
            date_args.extend(["--" + field, value])
        if not dates[0] < dates[1] <= dates[2]:
            raise ValueError("Mốc chia thời gian cần thỏa: bắt đầu validation < bắt đầu test <= ngày quan sát nhãn.")

        csv_path = None
        dataset_sources = []
        job_name = item["name"]
        if key == "v4finbench":
            v4_task = request.form.get("v4-task", V4_DEFAULT_TASK)
            if v4_task not in TASK_HORIZONS:
                raise ValueError("Chọn khoảng dự báo V4FinBench hợp lệ (h1–h6).")
            max_companies = number("max-companies", 250000, minimum=0) if request.form.get("max-companies") else 0
            if provider == "local":
                try:
                    resolve_task_parquet(v4_task)
                except FileNotFoundError as exc:
                    raise ValueError(
                        "Bộ V4FinBench (~5.18 GB) gắn trực tiếp trên Kaggle Cloud. Hãy chọn Kaggle Cloud hoặc đặt tệp Parquet vào data/raw/v4finbench/."
                    ) from exc
            else:
                dataset_sources = [KAGGLE_DATASET_REF]
            args = ["--v4finbench", "--v4-task", v4_task, "--epochs", str(epochs),
                    "--window", str(window), "--device", device, *date_args]
            if max_companies > 0:
                args.extend(["--max-companies", str(max_companies)])
            job_name = f"V4FinBench ({v4_task})"
        else:
            csv_path = str(dataset_root() / key / "selected.csv")
            args = ["--epochs", str(epochs), "--window", str(window), "--device", device,
                    "--features", *item["features"], *date_args]
            rows = read_observations(Path(csv_path), item["features"])
            for split, windows in split_windows(build_windows(rows, window), *dates).items():
                if {w.target.label for w in windows} != {0, 1}:
                    raise ValueError(f"Tập {split} cần đủ hai nhãn sau khi chia theo thời gian.")

        folder.parent.mkdir(parents=True, exist_ok=True)
        try:
            folder.mkdir()
        except FileExistsError:
            return redirect(url_for("studio.job_detail", key=job_id, watch=1), code=303)
        job = dict(id=job_id, name=job_name, provider=provider, reference=reference, args=args,
                   csv=csv_path, dataset_sources=dataset_sources, artifacts=str(artifacts()),
                   status="starting", created=datetime.now(timezone.utc).isoformat(timespec="seconds"))
        save_job(folder, job)
        try:
            subprocess.Popen([train_python(), "-m", "backend.training_worker", str(folder)], cwd=ROOT,
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            flash("Đã khởi tạo tác vụ huấn luyện.", "ok")
        except OSError:
            job.update(status="error", error="Không khởi động được Python huấn luyện.")
            save_job(folder, job)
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
        action = "Hoàn tất huấn luyện và đồng bộ! Đang mở trang Chi tiết mô hình..."
    elif failed:
        step = 3 if status != "starting" else 1
        percent = 45 if is_kaggle else 25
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
    return render_template("studio/models.html", models=models(), jobs=jobs())


@studio.get("/models/<key>")
def model_detail(key):
    folder = model_dir(key)
    return render_template("studio/model.html", key=key, config=read(folder / "config.json"),
                           metrics=read(folder / "metrics.json"), history=read(folder / "history.json"))
