"""Build private Kaggle kernels from the same modules used by local training."""
import base64
import io
import json
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = (
    "scripts/train_lstm.py", "preprocessing/sequences.py", "preprocessing/training_demo.py",
    "preprocessing/undersampling.py", "preprocessing/v4finbench.py",
    "models/baselines/lstm.py", "models/baselines/training.py",
    "evaluation/classification.py", "evaluation/temporal.py",
)
OUTPUTS = ("config.json", "metrics.json", "history.json", "model.pt")


def kaggle_cli():
    name = "kaggle.exe" if sys.platform == "win32" else "kaggle"
    for directory in (ROOT / ".venv-train" / ("Scripts" if sys.platform == "win32" else "bin"),
                      Path(sys.executable).parent):
        if (directory / name).is_file():
            return str(directory / name)
    return shutil.which("kaggle")


def kaggle(*args, timeout=120):
    cli = kaggle_cli()
    if not cli:
        raise ValueError("Chưa cài Kaggle CLI. Xem hướng dẫn ở trang Kaggle.")
    try:
        result = subprocess.run([cli, *args], capture_output=True, text=True, encoding="utf-8",
                                errors="replace", timeout=timeout, stdin=subprocess.DEVNULL)
    except subprocess.TimeoutExpired as exc:
        raise ValueError("Kaggle chưa phản hồi trong thời gian chờ. Kiểm tra trạng thái trước khi gửi lại.") from exc
    if result.returncode:
        output = (result.stdout + result.stderr).lower()
        if any(word in output for word in ("authenticat", "credential", "unauthorized", "401", "access token")):
            raise ValueError("Kaggle yêu cầu đăng nhập. Xem mục Kết nối Kaggle.")
        if "403" in output or "permission" in output:
            raise ValueError("Kaggle từ chối quyền. Kiểm tra tài khoản, quyền dữ liệu và hạn mức.")
        raise ValueError(f"Kaggle CLI báo lỗi ở bước {args[0]} {args[1]} (mã {result.returncode}).")
    return result.stdout


def kaggle_account():
    """Return connected Kaggle account metadata from CLI config if available."""
    if not kaggle_cli():
        return None
    try:
        output = kaggle("config", "view", timeout=10)
    except ValueError:
        return None
    values = {}
    for line in output.splitlines():
        match = re.match(r"^\s*-\s*([a-z_]+)\s*:\s*(.+?)\s*$", line)
        if match:
            key, val = match.group(1), match.group(2)
            if val and val.lower() != "none":
                values[key] = val
    username = values.get("username")
    if not username:
        return None
    return {"username": username, "auth_method": values.get("auth_method") or "API Token"}


def write_kernel(directory, reference, args, csv_path=None, dataset_sources=None):
    """Bundle only the training source and, if explicitly chosen, one validated CSV."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name in SOURCES:
            archive.write(ROOT / name, name)
        for package in ("scripts", "models", "models/baselines", "preprocessing", "evaluation"):
            archive.writestr(package + "/__init__.py", "")
        if csv_path is not None:
            archive.write(csv_path, "selected.csv")
    payload = base64.b64encode(buffer.getvalue()).decode("ascii")
    # Kaggle accepts a single Python script; unpack our own fixed manifest in scratch space.
    script = f"""import base64, io, subprocess, sys, tempfile, zipfile
from pathlib import Path
print('[Kaggle] Đang giải nén mã nguồn huấn luyện trong môi trường kernel...', flush=True)
with tempfile.TemporaryDirectory() as workspace:
    with zipfile.ZipFile(io.BytesIO(base64.b64decode({payload!r}))) as bundle:
        bundle.extractall(workspace)
    subprocess.run([sys.executable, '-u', '-m', 'scripts.train_lstm', *{args!r},
                    '--output-dir', str(Path.cwd() / 'artifacts')], cwd=workspace, check=True)
"""
    directory.mkdir()
    (directory / "train.py").write_text(script, encoding="utf-8")
    metadata = dict(id=reference, title=reference.split("/")[1], code_file="train.py",
                    language="python", kernel_type="script", is_private=True,
                    enable_gpu="cuda" in args, enable_internet=False,
                    dataset_sources=list(dataset_sources or []))
    (directory / "kernel-metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


def remote_status(reference):
    output = kaggle("kernels", "status", reference)
    # The CLI prints either "KernelWorkerStatus.COMPLETE" or a quoted plain status.
    match = re.search(r"(?:status\s*[:=]?\s*['\"]?(?:KernelWorkerStatus\.)?)(complete|running|queued|error|failed|cancelled|canceled)\b",
                      output, re.I)
    if not match:
        raise ValueError("Chưa nhận diện được trạng thái Kaggle. Mở liên kết kernel để kiểm tra.")
    return match.group(1).lower()


def remote_logs(reference):
    """Return available execution logs for a Kaggle kernel, or empty string if unavailable."""
    try:
        raw = kaggle("kernels", "logs", reference, timeout=20)
    except ValueError:
        return ""
    text = raw.strip()
    if not text:
        return ""
    if text.startswith("[") or text.startswith("{"):
        try:
            parsed = json.loads(text)
            events = parsed if isinstance(parsed, list) else [parsed]
            chunks = [e.get("data", "") for e in events if isinstance(e, dict) and e.get("data")]
            if chunks:
                return "".join(chunks)
        except ValueError:
            pass
    return raw


def import_outputs(reference, artifacts, job_id):
    dest = artifacts / ("lstm-" + job_id)
    if dest.is_dir():
        return dest.name
    with tempfile.TemporaryDirectory(dir=artifacts) as staging:
        stage = Path(staging)
        kaggle("kernels", "output", reference, "-p", str(stage), timeout=300)
        matches = [p.parent for p in stage.rglob("config.json") if all((p.parent / n).is_file() for n in OUTPUTS)]
        if len(matches) != 1:
            raise ValueError("Kernel thiếu bộ checkpoint, cấu hình, metrics hoặc lịch sử duy nhất.")
        source, = matches
        config = json.loads((source / "config.json").read_text(encoding="utf-8"))
        if config.get("model") != "RiskLSTM":
            raise ValueError("Kết quả tải về không phải mô hình RiskLSTM.")
        for name in ("metrics.json", "history.json"):
            json.loads((source / name).read_text(encoding="utf-8"))
        ready = stage / "verified-model"
        ready.mkdir()
        for name in OUTPUTS:
            shutil.copyfile(source / name, ready / name)
        try:
            ready.rename(dest)
        except FileExistsError:
            if not dest.is_dir():
                raise
    return dest.name
