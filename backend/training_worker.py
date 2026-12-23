"""Run one submitted training job independently of the Flask request."""
from datetime import datetime, timezone
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from backend.cloud import ROOT, kaggle, write_kernel

CANCEL_FLAG = "cancel.requested"


def is_cancel_requested(folder: Path) -> bool:
    return (folder / CANCEL_FLAG).is_file()


def terminate_pid(pid: int | None) -> None:
    """Terminate a local process (and its children on Windows), ignoring already-exited PIDs."""
    if not isinstance(pid, int) or pid <= 0:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                stdin=subprocess.DEVNULL,
                timeout=10,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            pass
    else:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def worker_subprocess_env() -> dict[str, str]:
    """Force UTF-8 stdout/stderr in child Python processes without altering OS codepage."""
    env = os.environ.copy()
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def trainer_python(needs_parquet: bool = False) -> str:
    candidate = ROOT / ".venv-train" / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    if candidate.is_file():
        python_exe = str(candidate)
    else:
        probe = subprocess.run(
            [sys.executable, "-c", "import torch"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=30,
        )
        if probe.returncode != 0:
            raise ValueError(
                "Không tìm thấy môi trường .venv-train và Python hiện tại không nạp được PyTorch "
                "(lỗi DLL/WinError trong .venv). Hãy dùng .venv-train cho huấn luyện cục bộ hoặc chọn Kaggle Cloud."
            )
        python_exe = sys.executable

    if needs_parquet:
        parquet_probe = subprocess.run(
            [
                python_exe,
                "-c",
                "import importlib.util, sys; "
                "missing = [m for m in ('pandas', 'pyarrow') if importlib.util.find_spec(m) is None]; "
                "sys.exit(1 if missing else 0)",
            ],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            stdin=subprocess.DEVNULL,
            timeout=15,
        )
        if parquet_probe.returncode != 0:
            raise ValueError(
                "Môi trường .venv-train có PyTorch nhưng thiếu pandas/pyarrow để đọc tệp Parquet V4FinBench cục bộ. "
                "Hãy chọn Kaggle Cloud cho V4FinBench, hoặc dùng huấn luyện cục bộ với bộ dữ liệu CSV."
            )
    return python_exe


def save_job(folder, job):
    temp = folder / (uuid4().hex + ".tmp")
    temp.write_text(json.dumps(job, ensure_ascii=False), encoding="utf-8")
    temp.replace(folder / "job.json")


def append_log(folder: Path, message: str) -> None:
    stamp = datetime.now(timezone.utc).strftime("%H:%M:%S UTC")
    with (folder / "training.log").open("a", encoding="utf-8") as stream:
        stream.write(f"[{stamp}] {message}\n")


def run(folder):
    job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
    args = job["args"].copy()
    if is_cancel_requested(folder) or job.get("status") in ("canceled", "cancelled"):
        job["status"] = "canceled"
        job["error"] = job.get("error") or "Tác vụ huấn luyện đã bị hủy bởi người dùng."
        job.pop("trainer_pid", None)
        job.pop("worker_pid", None)
        append_log(folder, "[Đã hủy] Tác vụ huấn luyện đã bị hủy trước khi khởi chạy.")
        save_job(folder, job)
        return
    try:
        if job["provider"] == "kaggle":
            append_log(folder, f"Khởi tạo tác vụ Kaggle Cloud cho «{job['name']}».")
            source = Path(job["csv"]) if job["csv"] else None
            if source:
                args.extend(["--csv", "selected.csv"])
            kernel = folder / "kernel"
            append_log(folder, "[1/5] Đang đóng gói mã nguồn huấn luyện và tạo kernel-metadata.json riêng tư...")
            write_kernel(kernel, job["reference"], args, source, job.get("dataset_sources"))
            if is_cancel_requested(folder):
                job["status"] = "canceled"
                job["error"] = "Tác vụ đã bị hủy trước khi đẩy kernel lên Kaggle Cloud."
                append_log(folder, "[Đã hủy] Đã dừng trước khi đẩy kernel lên Kaggle Cloud.")
                job.pop("worker_pid", None)
                save_job(folder, job)
                return
            append_log(folder, f"[2/5] Đang đẩy kernel «{job['reference']}» lên Kaggle Cloud...")
            kaggle("kernels", "push", "-p", str(kernel), timeout=180)
            job["status"] = "submitted"
            append_log(folder, "[3/5] Đã gửi kernel lên Kaggle thành công. Đang chờ Kaggle cấp phát tài nguyên...")
        else:
            python_exe = trainer_python(needs_parquet="--v4finbench" in args)
            if job["csv"]:
                args.extend(["--csv", job["csv"]])
            append_log(folder, f"Khởi tạo tiến trình huấn luyện cục bộ cho «{job['name']}» bằng {python_exe}.")
            with TemporaryDirectory(dir=folder) as output, (folder / "training.log").open("ab") as log:
                proc = subprocess.Popen(
                    [python_exe, "-u", "-m", "scripts.train_lstm", *args, "--output-dir", output],
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=worker_subprocess_env(),
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                job["trainer_pid"] = proc.pid
                save_job(folder, job)
                deadline = time.monotonic() + 7200
                canceled = False
                while True:
                    if is_cancel_requested(folder):
                        canceled = True
                        terminate_pid(proc.pid)
                        try:
                            proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            proc.kill()
                            proc.wait(timeout=5)
                        break
                    try:
                        proc.wait(timeout=0.3)
                        break
                    except subprocess.TimeoutExpired:
                        if time.monotonic() >= deadline:
                            terminate_pid(proc.pid)
                            raise subprocess.TimeoutExpired(proc.args, 7200)
                if canceled or is_cancel_requested(folder):
                    job["status"] = "canceled"
                    job["error"] = "Tác vụ huấn luyện đã bị hủy bởi người dùng."
                    job.pop("trainer_pid", None)
                    job.pop("worker_pid", None)
                    append_log(folder, "[Đã hủy] Đã dừng tiến trình huấn luyện cục bộ theo yêu cầu người dùng.")
                    save_job(folder, job)
                    return
                if proc.returncode != 0:
                    raise subprocess.CalledProcessError(proc.returncode, proc.args)
                run_dir, = Path(output).glob("lstm-*")
                job["model"] = "lstm-" + job["id"]
                run_dir.rename(Path(job["artifacts"]) / job["model"])
            job["status"] = "complete"
            append_log(folder, f"[Hoàn tất] Đã lưu mô hình {job['model']} vào Kho mô hình.")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        if is_cancel_requested(folder):
            job["status"] = "canceled"
            job["error"] = "Tác vụ huấn luyện đã bị hủy bởi người dùng."
            append_log(folder, "[Đã hủy] Tác vụ huấn luyện đã bị hủy bởi người dùng.")
        else:
            job["status"] = "unconfirmed" if job["provider"] == "kaggle" else "error"
            job["error"] = str(error) if isinstance(error, ValueError) else "Tác vụ không hoàn tất. Xem cửa sổ trạng thái."
            append_log(folder, f"[Cảnh báo] {job['error']}")
    job.pop("trainer_pid", None)
    job.pop("worker_pid", None)
    save_job(folder, job)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
