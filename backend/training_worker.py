"""Run one submitted training job independently of the Flask request."""
from datetime import datetime, timezone
import json
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4

from backend.cloud import ROOT, kaggle, write_kernel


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
    try:
        if job["provider"] == "kaggle":
            append_log(folder, f"Khởi tạo tác vụ Kaggle Cloud cho «{job['name']}».")
            source = Path(job["csv"]) if job["csv"] else None
            if source:
                args.extend(["--csv", "selected.csv"])
            kernel = folder / "kernel"
            append_log(folder, "[1/5] Đang đóng gói mã nguồn huấn luyện và tạo kernel-metadata.json riêng tư...")
            write_kernel(kernel, job["reference"], args, source, job.get("dataset_sources"))
            append_log(folder, f"[2/5] Đang đẩy kernel «{job['reference']}» lên Kaggle Cloud...")
            kaggle("kernels", "push", "-p", str(kernel), timeout=180)
            job["status"] = "submitted"
            append_log(folder, "[3/5] Đã gửi kernel lên Kaggle thành công. Đang chờ Kaggle cấp phát tài nguyên...")
        else:
            if job["csv"]:
                args.extend(["--csv", job["csv"]])
            append_log(folder, f"Khởi tạo tiến trình huấn luyện cục bộ cho «{job['name']}».")
            with TemporaryDirectory(dir=folder) as output, (folder / "training.log").open("a", encoding="utf-8") as log:
                subprocess.run([sys.executable, "-u", "-m", "scripts.train_lstm", *args,
                                "--output-dir", output], cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                               check=True, timeout=7200)
                run_dir, = Path(output).glob("lstm-*")
                job["model"] = "lstm-" + job["id"]
                run_dir.rename(Path(job["artifacts"]) / job["model"])
            job["status"] = "complete"
            append_log(folder, f"[Hoàn tất] Đã lưu mô hình {job['model']} vào Kho mô hình.")
    except (OSError, ValueError, subprocess.SubprocessError) as error:
        job["status"] = "unconfirmed" if job["provider"] == "kaggle" else "error"
        job["error"] = str(error) if isinstance(error, ValueError) else "Tác vụ không hoàn tất. Xem cửa sổ trạng thái."
        append_log(folder, f"[Cảnh báo] {job['error']}")
    save_job(folder, job)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
