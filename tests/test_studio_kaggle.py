import base64
import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import MagicMock, patch
import zipfile

from backend.app import app
from backend.cloud import OUTPUTS, SOURCES, import_outputs, kaggle_account, remote_status, write_kernel
from backend.training_worker import run as run_worker
from preprocessing.v4finbench import KAGGLE_DATASET_REF, catalog_features, observation_dates


def extract_hidden(html: str, name: str) -> str:
    match = re.search(rf'name="{re.escape(name)}"\s+value="([^"]+)"', html)
    if not match:
        raise AssertionError(f"Missing hidden field {name!r}")
    return match.group(1)


def make_valid_csv_bytes() -> bytes:
    lines = ["company_id,as_of_date,label,label_end_date,debt_to_assets,current_ratio"]
    rows = [
        ("ANP", "2023-01-31", 0, "2023-03-01", 0.42, 1.50),
        ("ANP", "2023-02-28", 1, "2023-03-25", 0.68, 1.05),
        ("ANP", "2023-04-30", 0, "2023-06-01", 0.45, 1.42),
        ("ANP", "2023-05-31", 1, "2023-06-25", 0.71, 0.98),
        ("ANP", "2023-08-31", 0, "2023-10-01", 0.40, 1.60),
        ("ANP", "2023-09-30", 1, "2023-10-25", 0.75, 0.92),
    ]
    for company, as_of, label, end_date, f1, f2 in rows:
        lines.append(f"{company},{as_of},{label},{end_date},{f1},{f2}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_fake_run(directory: Path, source: str = "selected.csv") -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.pt").write_bytes(b"fake-weights")
    (directory / "config.json").write_text(
        json.dumps(
            {
                "model": "RiskLSTM",
                "source": source,
                "window": 2,
                "features": ["debt_to_assets", "current_ratio"],
                "best_epoch": 5,
                "test_start": "2023-08-01",
            }
        ),
        encoding="utf-8",
    )
    metric_block = {
        "average_precision": 0.812,
        "precision": 0.75,
        "recall": 0.8,
        "f1": 0.774,
        "brier_score": 0.142,
    }
    (directory / "metrics.json").write_text(
        json.dumps({"validation": metric_block, "test": metric_block}),
        encoding="utf-8",
    )
    (directory / "history.json").write_text(
        json.dumps([{"epoch": 1, "loss": 0.65, "val_loss": 0.61}]),
        encoding="utf-8",
    )


class StudioKaggleTest(TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        root = Path(self.temp.name)
        self.artifacts = root / "artifacts"
        self.studio_data = root / "studio_data"
        self.artifacts.mkdir()
        self.studio_data.mkdir()
        self.previous_config = {
            "ARTIFACTS": app.config["ARTIFACTS"],
            "STUDIO_DATA": app.config["STUDIO_DATA"],
        }
        app.config.update(
            ARTIFACTS=str(self.artifacts),
            STUDIO_DATA=str(self.studio_data),
        )
        self.client = app.test_client()

    def tearDown(self):
        app.config.update(self.previous_config)
        self.temp.cleanup()

    def test_active_screens_render_enforce_csrf_and_hide_synthetic_models(self):
        synthetic_id = "lstm-" + "b" * 32
        real_id = "lstm-" + "c" * 32
        write_fake_run(self.artifacts / synthetic_id, source="synthetic")
        write_fake_run(self.artifacts / real_id, source="selected.csv")

        for path, heading in (
            ("/datasets", "Bộ dữ liệu"),
            ("/datasets/v4finbench", "V4FinBench"),
            ("/kaggle", "Kết nối Kaggle"),
            ("/models", "Kho mô hình"),
        ):
            with self.subTest(path=path):
                response = self.client.get(path)
                self.assertEqual(response.status_code, 200)
                self.assertIn(heading, response.get_data(as_text=True))

        models_html = self.client.get("/models").get_data(as_text=True)
        self.assertNotIn(synthetic_id[:13], models_html)
        self.assertIn(real_id[5:13], models_html)
        self.assertEqual(self.client.get(f"/models/{synthetic_id}").status_code, 404)
        self.assertEqual(self.client.get(f"/models/{real_id}").status_code, 200)

        rejected = self.client.post("/kaggle", data={"form_key": "invalid"})
        self.assertEqual(rejected.status_code, 400)

    def test_kaggle_account_display_and_floating_toast_notifications(self):
        with (
            patch("backend.cloud.kaggle_cli", return_value="kaggle"),
            patch(
                "backend.cloud.kaggle",
                side_effect=[
                    "Configuration values from ~/.kaggle\n- username: png0202\n- auth_method: OAUTH\n",
                    "Configuration values from ~/.kaggle\n- username: None\n- auth_method: None\n",
                ],
            ),
        ):
            self.assertEqual(kaggle_account(), {"username": "png0202", "auth_method": "OAUTH"})
            self.assertIsNone(kaggle_account())

        with (
            patch("backend.studio.kaggle_cli", return_value="kaggle"),
            patch("backend.studio.kaggle_account", return_value={"username": "png0202", "auth_method": "OAUTH"}),
        ):
            page = self.client.get("/kaggle").get_data(as_text=True)
            self.assertIn("@png0202", page)
            self.assertIn("OAUTH", page)
            form_key = extract_hidden(page, "form_key")

            with patch("backend.studio.kaggle", return_value="ref\n") as mocked_kaggle:
                response = self.client.post(
                    "/kaggle", data={"form_key": form_key}, follow_redirects=True
                )
                html = response.get_data(as_text=True)
                self.assertEqual(response.status_code, 200)
                self.assertIn("toast-stack", html)
                self.assertIn('data-autodismiss="4000"', html)
                self.assertIn("Kết nối thành công với tài khoản Kaggle: png0202.", html)
                mocked_kaggle.assert_called_once_with(
                    "kernels", "list", "--mine", "--page-size", "1", timeout=25
                )

            with patch("backend.studio.subprocess.Popen") as mocked_popen:
                response = self.client.post(
                    "/kaggle/login", data={"form_key": form_key}, follow_redirects=True
                )
                html = response.get_data(as_text=True)
                self.assertEqual(response.status_code, 200)
                self.assertIn("toast-ok", html)
                self.assertIn("Đã mở trình duyệt đăng nhập Kaggle", html)
                self.assertEqual(mocked_popen.call_args[0][0], ["kaggle", "auth", "login", "--force"])

    def test_write_kernel_and_remote_status_and_import_outputs(self):
        kernel_dir = Path(self.temp.name) / "kernel"
        csv_file = Path(self.temp.name) / "sample.csv"
        csv_file.write_text("company_id,as_of_date,label,label_end_date,f1\n", encoding="utf-8")

        write_kernel(
            kernel_dir,
            "png0202/finrisk-0123456789abcdef",
            ["--epochs", "10", "--window", "6", "--device", "cuda", "--csv", "selected.csv"],
            csv_path=csv_file,
        )
        metadata = json.loads((kernel_dir / "kernel-metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(metadata["id"], "png0202/finrisk-0123456789abcdef")
        self.assertTrue(metadata["is_private"])
        self.assertTrue(metadata["enable_gpu"])
        self.assertFalse(metadata["enable_internet"])

        script_text = (kernel_dir / "train.py").read_text(encoding="utf-8")
        encoded = re.search(r"b64decode\('([^']+)'\)", script_text).group(1)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(encoded))) as archive:
            names = set(archive.namelist())
        for source in SOURCES:
            self.assertIn(source, names)
        self.assertIn("selected.csv", names)

        with patch(
            "backend.cloud.kaggle",
            side_effect=[
                'png0202/finrisk-0123456789abcdef has status "KernelWorkerStatus.RUNNING"',
                'png0202/finrisk-0123456789abcdef has status "complete"',
            ],
        ):
            self.assertEqual(remote_status("png0202/finrisk-0123456789abcdef"), "running")
            self.assertEqual(remote_status("png0202/finrisk-0123456789abcdef"), "complete")

        job_id = "a" * 32

        def fake_download(*args, **_kwargs):
            stage = Path(args[4])
            write_fake_run(stage / "artifacts" / "lstm-remote")
            return ""

        with patch("backend.cloud.kaggle", side_effect=fake_download):
            model_name = import_outputs("png0202/finrisk-0123456789abcdef", self.artifacts, job_id)
        self.assertEqual(model_name, f"lstm-{job_id}")
        self.assertTrue(all((self.artifacts / model_name / name).is_file() for name in OUTPUTS))

    def test_end_to_end_csv_upload_kaggle_job_submission_worker_and_sync(self):
        datasets_page = self.client.get("/datasets").get_data(as_text=True)
        form_key = extract_hidden(datasets_page, "form_key")

        with patch("backend.studio.kaggle_account", return_value={"username": "png0202", "auth_method": "OAUTH"}):
            uploaded = self.client.post(
                "/datasets/upload",
                data={"form_key": form_key, "csv": (io.BytesIO(make_valid_csv_bytes()), "vn_firms.csv")},
                content_type="multipart/form-data",
            )
            self.assertEqual(uploaded.status_code, 303)
            dataset_url = uploaded.headers["Location"]
            dataset_key = dataset_url.rsplit("/", 1)[-1]

            detail_html = self.client.get(dataset_url).get_data(as_text=True)
            self.assertIn("toast-ok", detail_html)
            self.assertIn('value="png0202"', detail_html)
            nonce = extract_hidden(detail_html, "nonce")

        rejected = self.client.post(
            f"/train/{dataset_key}",
            data={
                "form_key": form_key,
                "nonce": nonce,
                "provider": "kaggle",
                "device": "cuda",
                "username": "png0202",
                "epochs": "15",
                "window": "1",
                "validation-start": "2023-04-01",
                "test-start": "2023-08-01",
                "observed-through": "2023-11-30",
            },
            follow_redirects=True,
        )
        rejected_html = rejected.get_data(as_text=True)
        self.assertEqual(rejected.status_code, 200)
        self.assertIn("toast-error", rejected_html)
        self.assertIn("xác nhận gửi kernel riêng tư", rejected_html)

        nonce = extract_hidden(rejected_html, "nonce")
        with (
            patch("backend.studio.kaggle_cli", return_value="kaggle"),
            patch("backend.studio.subprocess.Popen", return_value=MagicMock()) as mocked_popen,
        ):
            submitted = self.client.post(
                f"/train/{dataset_key}",
                data={
                    "form_key": form_key,
                    "nonce": nonce,
                    "provider": "kaggle",
                    "device": "cuda",
                    "username": "png0202",
                    "consent": "on",
                    "epochs": "15",
                    "window": "1",
                    "validation-start": "2023-04-01",
                    "test-start": "2023-08-01",
                    "observed-through": "2023-11-30",
                },
            )
            self.assertEqual(submitted.status_code, 303)
            self.assertIn(f"/jobs/{nonce}?watch=1", submitted.headers["Location"])
            mocked_popen.assert_called_once()

        job_dir = self.artifacts / "jobs" / nonce
        with patch("backend.training_worker.kaggle", return_value="pushed") as mocked_push:
            run_worker(job_dir)
            mocked_push.assert_called_once_with(
                "kernels", "push", "-p", str(job_dir / "kernel"), timeout=180
            )

        saved_job = json.loads((job_dir / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(saved_job["status"], "submitted")
        self.assertEqual(saved_job["reference"], f"png0202/finrisk-{nonce[:16]}")

        job_page = self.client.get(f"/jobs/{nonce}?watch=1").get_data(as_text=True)
        self.assertIn('role="progressbar"', job_page)
        self.assertIn("Cửa sổ trạng thái thực thi", job_page)

        state_calls = {"count": 0}

        def fake_kaggle(*args, **_kwargs):
            if args[:2] == ("kernels", "status"):
                state_calls["count"] += 1
                state = "running" if state_calls["count"] == 1 else "complete"
                return f'{saved_job["reference"]} has status "{state}"'
            if args[:2] == ("kernels", "logs"):
                return json.dumps(
                    [{"stream_name": "stdout", "data": "Epoch 08/15  loss=0.4210  val_loss=0.3980\n"}]
                )
            if args[:2] == ("kernels", "output"):
                write_fake_run(Path(args[4]) / "artifacts" / "lstm-remote")
                return ""
            raise AssertionError(f"Unexpected kaggle call: {args}")

        with patch("backend.cloud.kaggle", side_effect=fake_kaggle):
            poll_running = self.client.post(f"/jobs/{nonce}/sync", data={"form_key": form_key})
            self.assertEqual(poll_running.status_code, 200)
            running_data = poll_running.get_json()
            self.assertEqual(running_data["status"], "running")
            self.assertEqual(running_data["percent"], 71)
            self.assertIn("Epoch 08/15", running_data["current_action"])
            self.assertIn("Epoch 08/15", running_data["log"])
            self.assertIsNone(running_data["redirect_url"])

            poll_done = self.client.post(f"/jobs/{nonce}/sync", data={"form_key": form_key})
            self.assertEqual(poll_done.status_code, 200)
            done_data = poll_done.get_json()
            self.assertEqual(done_data["status"], "complete")
            self.assertEqual(done_data["percent"], 100)
            self.assertTrue(done_data["terminal"])
            self.assertEqual(done_data["redirect_url"], f"/models/lstm-{nonce}")

        model_page = self.client.get(done_data["redirect_url"])
        model_html = model_page.get_data(as_text=True)
        self.assertEqual(model_page.status_code, 200)
        self.assertIn("toast-ok", model_html)
        self.assertIn("PR-AUC", model_html)
        self.assertIn("0.812", model_html)

    def test_v4finbench_catalog_and_direct_kaggle_dataset_attachment(self):
        features = catalog_features()
        self.assertEqual(len(features), 116)
        self.assertIn("Current_assets/short_term_liabilities", features)
        self.assertIn("EBITDA/total_assets", features)
        self.assertIn("Equity/total_assets", features)
        self.assertNotIn("year", features)

        as_of, label_end = observation_dates(2019, 1)
        self.assertEqual(as_of.isoformat(), "2019-12-31")
        self.assertEqual(label_end.isoformat(), "2020-12-31")

        v4_html = self.client.get("/datasets/v4finbench").get_data(as_text=True)
        self.assertIn(KAGGLE_DATASET_REF, v4_html)
        self.assertIn("company_years_h2.parquet", v4_html)
        form_key = extract_hidden(v4_html, "form_key")
        nonce = extract_hidden(v4_html, "nonce")

        with (
            patch("backend.studio.kaggle_cli", return_value="kaggle"),
            patch("backend.studio.subprocess.Popen", return_value=MagicMock()),
        ):
            submitted = self.client.post(
                "/train/v4finbench",
                data={
                    "form_key": form_key,
                    "nonce": nonce,
                    "provider": "kaggle",
                    "device": "cuda",
                    "username": "png0202",
                    "consent": "on",
                    "v4-task": "h2",
                    "max-companies": "10000",
                    "epochs": "20",
                    "window": "3",
                    "validation-start": "2015-01-01",
                    "test-start": "2018-01-01",
                    "observed-through": "2021-12-31",
                },
            )
            self.assertEqual(submitted.status_code, 303)

        job_dir = self.artifacts / "jobs" / nonce
        with patch("backend.training_worker.kaggle", return_value="pushed"):
            run_worker(job_dir)

        kernel_meta = json.loads(
            (job_dir / "kernel" / "kernel-metadata.json").read_text(encoding="utf-8")
        )
        self.assertEqual(kernel_meta["dataset_sources"], [KAGGLE_DATASET_REF])
        self.assertTrue(kernel_meta["enable_gpu"])
        self.assertTrue(kernel_meta["is_private"])
        train_script = (job_dir / "kernel" / "train.py").read_text(encoding="utf-8")
        self.assertIn("'--v4finbench'", train_script)
        self.assertIn("'--v4-task', 'h2'", train_script)
        self.assertIn("'--max-companies', '10000'", train_script)
