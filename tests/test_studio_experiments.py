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
from backend.cloud import SOURCES, write_kernel


def extract_hidden(html: str, name: str) -> str:
    match = re.search(rf'name="{re.escape(name)}"\s+value="([^"]+)"', html)
    if not match:
        raise AssertionError(f"Missing hidden field {name!r}")
    return match.group(1)


def make_csv_bytes() -> bytes:
    lines = ["company_id,as_of_date,label,label_end_date,debt_to_assets,current_ratio"]
    rows = [
        ("C1", "2023-01-31", 0, "2023-02-20", 0.42, 1.50),
        ("C2", "2023-01-31", 0, "2023-02-20", 0.44, 1.48),
        ("C3", "2023-01-31", 0, "2023-02-20", 0.41, 1.55),
        ("C4", "2023-01-31", 1, "2023-02-20", 0.78, 0.90),
        ("C1", "2023-04-30", 0, "2023-05-20", 0.45, 1.42),
        ("C4", "2023-04-30", 1, "2023-05-20", 0.71, 0.98),
        ("C1", "2023-08-31", 0, "2023-09-20", 0.40, 1.60),
        ("C4", "2023-08-31", 1, "2023-09-20", 0.75, 0.92),
    ]
    for company, as_of, label, end_date, f1, f2 in rows:
        lines.append(f"{company},{as_of},{label},{end_date},{f1},{f2}")
    return ("\n".join(lines) + "\n").encode("utf-8")


def write_experiment_run(
    directory: Path,
    *,
    source: str = "v4finbench:h2",
    experiment: str = "E1",
    pos_weight: float | None = None,
    sampling: dict | None = None,
    test_cm: list[list[int]] | None = None,
    val_cm: list[list[int]] | None = None,
    test_ap: float = 0.612,
    test_recall: float = 0.720,
    test_f1: float = 0.650,
    test_roc_auc: float | None = None,
    max_companies: int | None = None,
    split_dates: tuple[str, str, str] | None = ("2015-01-01", "2018-01-01", "2021-12-31"),
    samples: dict | None = None,
) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "model.pt").write_bytes(b"weights")
    resolved_test_cm = test_cm or [[85, 15], [7, 18]]
    config = {
        "model": "RiskLSTM",
        "source": source,
        "window": 3,
        "features": ["debt_to_assets", "current_ratio"],
        "best_epoch": 8,
        "threshold": 0.42,
        "experiment": experiment,
        "pos_weight": pos_weight,
        "sampling": sampling
        or {
            "enabled": experiment in ("E2", "E4"),
            "negative_per_positive": 5 if experiment in ("E2", "E4") else None,
            "before": {"positive": 100, "negative": 1000, "total": 1100},
            "after": (
                {"positive": 100, "negative": 500, "total": 600}
                if experiment in ("E2", "E4")
                else {"positive": 100, "negative": 1000, "total": 1100}
            ),
        },
        "training": {"epochs": 20, "weighted_bce": experiment in ("E3", "E4")},
    }
    if split_dates is not None:
        config["validation_start"] = split_dates[0]
        config["test_start"] = split_dates[1]
        config["observed_through"] = split_dates[2]
    if max_companies is not None:
        config["max_companies"] = max_companies
    if samples is not None:
        config["samples"] = samples
    else:
        config["samples"] = {"train": 1100, "validation": 120, "test": sum(sum(r) for r in resolved_test_cm)}
    (directory / "config.json").write_text(json.dumps(config), encoding="utf-8")
    test_block = {
        "loss": 0.410,
        "average_precision": test_ap,
        "precision": 0.590,
        "recall": test_recall,
        "f1": test_f1,
        "brier_score": 0.135,
        "confusion_matrix": test_cm or [[85, 15], [7, 18]],
    }
    if test_roc_auc is not None:
        test_block["roc_auc"] = test_roc_auc
    (directory / "metrics.json").write_text(
        json.dumps(
            {
                "validation": {
                    "average_precision": 0.640,
                    "precision": 0.600,
                    "recall": 0.700,
                    "f1": 0.646,
                    "brier_score": 0.120,
                    "confusion_matrix": val_cm or [[90, 10], [6, 14]],
                },
                "test": test_block,
            }
        ),
        encoding="utf-8",
    )
    (directory / "history.json").write_text(
        json.dumps([{"epoch": 1, "loss": 0.62, "val_loss": 0.58}]),
        encoding="utf-8",
    )


class StudioExperimentsTest(TestCase):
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

    @patch("backend.studio.kaggle_account", return_value=None)
    def test_dataset_page_renders_e1_to_e4_and_default_ratio_5(self, _account):
        detail_html = self.client.get("/datasets/v4finbench").get_data(as_text=True)
        self.assertIn('name="experiment" value="E1"', detail_html)
        self.assertIn('name="negative-ratio" value="5"', detail_html)
        self.assertIn("/datasets/v4finbench/imbalance", detail_html)

        html = self.client.get("/datasets/v4finbench/imbalance").get_data(as_text=True)
        self.assertIn('name="experiment"', html)
        for code in ("E1", "E2", "E3", "E4"):
            self.assertIn(f'value="{code}"', html)
        self.assertIn('name="negative-ratio"', html)
        self.assertRegex(html, r'<option value="5"[^>]*selected')
        self.assertIn("data-train-sampling-preview", html)
        self.assertIn("data-train-sampling-chart", html)
        for bar in ("before-pos", "before-neg", "after-pos", "after-neg", "before-share-pos", "after-share-pos"):
            self.assertIn(f'data-sampling-bar="{bar}"', html)

    @patch("backend.studio.kaggle_account", return_value=None)
    def test_train_endpoint_validates_and_forwards_experiment_and_ratio(self, _account):
        datasets_html = self.client.get("/datasets").get_data(as_text=True)
        form_key = extract_hidden(datasets_html, "form_key")
        uploaded = self.client.post(
            "/datasets/upload",
            data={"form_key": form_key, "csv": (io.BytesIO(make_csv_bytes()), "exp.csv")},
            content_type="multipart/form-data",
        )
        dataset_key = uploaded.headers["Location"].rstrip("/").split("/")[-1]
        detail_html = self.client.get(f"/datasets/{dataset_key}").get_data(as_text=True)
        nonce = extract_hidden(detail_html, "nonce")

        bad_exp = self.client.post(
            f"/train/{dataset_key}",
            data={
                "form_key": form_key,
                "nonce": nonce,
                "provider": "local",
                "device": "cpu",
                "epochs": "2",
                "window": "1",
                "experiment": "E9",
                "negative-ratio": "5",
                "train-pct": "50",
                "val-pct": "25",
                "test-pct": "25",
            },
            follow_redirects=True,
        ).get_data(as_text=True)
        self.assertIn("toast-error", bad_exp)

        nonce = extract_hidden(bad_exp, "nonce")
        bad_ratio = self.client.post(
            f"/train/{dataset_key}",
            data={
                "form_key": form_key,
                "nonce": nonce,
                "provider": "local",
                "device": "cpu",
                "epochs": "2",
                "window": "1",
                "experiment": "E2",
                "negative-ratio": "2",
                "train-pct": "50",
                "val-pct": "25",
                "test-pct": "25",
            },
            follow_redirects=True,
        ).get_data(as_text=True)
        self.assertIn("toast-error", bad_ratio)

        nonce = extract_hidden(bad_ratio, "nonce")
        with patch("backend.studio.subprocess.Popen", return_value=MagicMock()):
            ok_e4 = self.client.post(
                f"/train/{dataset_key}",
                data={
                    "form_key": form_key,
                    "nonce": nonce,
                    "provider": "local",
                    "device": "cpu",
                    "epochs": "2",
                    "window": "1",
                    "experiment": "E4",
                    "negative-ratio": "3",
                    "train-pct": "50",
                    "val-pct": "25",
                    "test-pct": "25",
                },
            )
            self.assertEqual(ok_e4.status_code, 303)

        job_data = json.loads((self.artifacts / "jobs" / nonce / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(job_data["experiment"], "E4")
        self.assertEqual(job_data["negative_ratio"], 3)
        self.assertIn("--experiment", job_data["args"])
        self.assertEqual(job_data["args"][job_data["args"].index("--experiment") + 1], "E4")
        self.assertIn("--negative-ratio", job_data["args"])
        self.assertEqual(job_data["args"][job_data["args"].index("--negative-ratio") + 1], "3")

        job_html = self.client.get(f"/jobs/{nonce}").get_data(as_text=True)
        self.assertIn("E4", job_html)

    def test_cloud_bundle_includes_undersampling_module(self):
        self.assertIn("preprocessing/undersampling.py", SOURCES)
        kernel_dir = Path(self.temp.name) / "kernel"
        write_kernel(kernel_dir, "user/finrisk-test", ["--v4finbench", "--experiment", "E4", "--negative-ratio", "5"])
        script = (kernel_dir / "train.py").read_text(encoding="utf-8")
        match = re.search(r"b64decode\('([^']+)'\)", script)
        self.assertIsNotNone(match)
        with zipfile.ZipFile(io.BytesIO(base64.b64decode(match.group(1)))) as archive:
            self.assertIn("preprocessing/undersampling.py", archive.namelist())

    def test_models_comparison_and_detail_use_real_artifacts_only(self):
        empty_html = self.client.get("/models").get_data(as_text=True)
        self.assertIn("Chưa có checkpoint thực tế nào", empty_html)

        run_e1 = "lstm-" + "1" * 32
        run_e4 = "lstm-" + "4" * 32
        run_syn = "lstm-" + "9" * 32
        write_experiment_run(
            self.artifacts / run_e1,
            experiment="E1",
            pos_weight=None,
            test_cm=[[900, 100], [40, 60]],
            test_ap=0.512,
            test_recall=0.600,
            test_f1=0.462,
        )
        write_experiment_run(
            self.artifacts / run_e4,
            experiment="E4",
            pos_weight=5.0,
            test_cm=[[840, 160], [15, 85]],
            test_ap=0.734,
            test_recall=0.850,
            test_f1=0.493,
        )
        write_experiment_run(
            self.artifacts / run_syn,
            source="synthetic",
            experiment="E2",
            test_ap=0.999,
        )

        models_html = self.client.get("/models").get_data(as_text=True)
        self.assertIn("So sánh thực nghiệm", models_html)
        self.assertIn("E1", models_html)
        self.assertIn("E4", models_html)
        self.assertIn("0.734", models_html)
        self.assertIn("840", models_html)
        self.assertIn("160", models_html)
        self.assertIn("500", models_html)
        self.assertNotIn("0.999", models_html)
        self.assertNotIn(run_syn[5:13], models_html)

        detail_html = self.client.get(f"/models/{run_e4}").get_data(as_text=True)
        self.assertIn("E4", detail_html)
        self.assertIn("5.0", detail_html)
        self.assertIn("1,000", detail_html)
        self.assertIn("500", detail_html)
        self.assertIn("Ma trận nhầm lẫn", detail_html)
        self.assertIn("840", detail_html)

    def test_local_worker_selects_venv_train_or_reports_clear_torch_error(self):
        from backend.training_worker import trainer_python

        resolved = trainer_python()
        self.assertIn(".venv-train", resolved)

        missing_root = Path(self.temp.name) / "no_venv_root"
        missing_root.mkdir()
        fake_probe = MagicMock(returncode=1, stderr="OSError: [WinError 126] torch_python.dll")
        with (
            patch("backend.training_worker.ROOT", missing_root),
            patch("backend.training_worker.subprocess.run", return_value=fake_probe),
        ):
            with self.assertRaisesRegex(ValueError, r"\.venv-train|PyTorch"):
                trainer_python()

        missing_pandas = MagicMock(returncode=1, stdout="MISSING:pandas,pyarrow")
        with patch("backend.training_worker.subprocess.run", return_value=missing_pandas):
            with self.assertRaisesRegex(ValueError, r"pandas|Parquet|Kaggle"):
                trainer_python(needs_parquet=True)

    def test_models_comparison_flags_mismatched_split_or_horizon_and_groups_comparable_runs(self):
        run_e1 = "lstm-" + "a" * 32
        run_e4 = "lstm-" + "b" * 32
        write_experiment_run(self.artifacts / run_e1, source="v4finbench:h2", experiment="E1")
        write_experiment_run(self.artifacts / run_e4, source="v4finbench:h3", experiment="E4", pos_weight=5.0)

        html = self.client.get("/models").get_data(as_text=True)
        self.assertIn("data-comparability-warning", html)
        self.assertIn("v4finbench:h2", html)
        self.assertIn("v4finbench:h3", html)

    def test_models_comparison_displays_real_roc_auc_or_blank_when_missing(self):
        run_with_roc = "lstm-" + "c" * 32
        run_without_roc = "lstm-" + "d" * 32
        write_experiment_run(self.artifacts / run_with_roc, experiment="E1", test_roc_auc=0.814)
        write_experiment_run(self.artifacts / run_without_roc, experiment="E2", test_roc_auc=None)

        models_html = self.client.get("/models").get_data(as_text=True)
        self.assertIn("ROC-AUC", models_html)
        self.assertIn("0.814", models_html)
        self.assertRegex(models_html, re.compile(rf'{run_without_roc[5:13]}.*?data-roc-auc>—<', re.S))

        detail_with = self.client.get(f"/models/{run_with_roc}").get_data(as_text=True)
        self.assertIn("ROC-AUC", detail_with)
        self.assertIn("0.814", detail_with)

        detail_without = self.client.get(f"/models/{run_without_roc}").get_data(as_text=True)
        self.assertIn("data-roc-auc>—<", detail_without)

    def test_preflight_failure_reports_zero_progress_and_no_completed_steps(self):
        from backend.studio import job_progress_snapshot

        job_id = "e" * 32
        folder = self.artifacts / "jobs" / job_id
        folder.mkdir(parents=True)
        (folder / "training.log").write_text(
            "[11:31:34 UTC] [Cảnh báo] Môi trường .venv-train thiếu pandas/pyarrow.\n",
            encoding="utf-8",
        )
        job = {
            "id": job_id,
            "name": "V4FinBench (h2)",
            "provider": "local",
            "status": "error",
            "error": "Môi trường .venv-train thiếu pandas/pyarrow.",
        }
        with app.test_request_context():
            snap = job_progress_snapshot(folder, job)
        self.assertEqual(snap["percent"], 0)
        self.assertEqual([s["state"] for s in snap["steps"]], ["error", "pending", "pending", "pending", "pending"])

    def test_mid_pipeline_failure_and_complete_job_step_states(self):
        from backend.studio import job_progress_snapshot

        mid_id = "f" * 32
        mid_folder = self.artifacts / "jobs" / mid_id
        mid_folder.mkdir(parents=True)
        (mid_folder / "training.log").write_text(
            "[1/5] Đang nạp dữ liệu...\n[2/5] Đang tạo cửa sổ thời gian...\n[Cảnh báo] Lỗi chia tập.\n",
            encoding="utf-8",
        )
        mid_job = {"id": mid_id, "name": "CSV", "provider": "local", "status": "error", "error": "Lỗi chia tập."}
        with app.test_request_context():
            mid_snap = job_progress_snapshot(mid_folder, mid_job)
        self.assertEqual(mid_snap["percent"], 15)
        self.assertEqual([s["state"] for s in mid_snap["steps"]], ["done", "error", "pending", "pending", "pending"])

        ok_id = "0" * 32
        ok_folder = self.artifacts / "jobs" / ok_id
        ok_folder.mkdir(parents=True)
        ok_job = {"id": ok_id, "name": "CSV", "provider": "local", "status": "complete", "model": "lstm-" + ok_id}
        with app.test_request_context():
            ok_snap = job_progress_snapshot(ok_folder, ok_job)
        self.assertEqual(ok_snap["percent"], 100)
        self.assertEqual([s["state"] for s in ok_snap["steps"]], ["done", "done", "done", "done", "done"])

    @patch("backend.studio.kaggle_account", return_value=None)
    def test_new_training_submission_clears_stale_completion_flash(self, _account):
        datasets_html = self.client.get("/datasets").get_data(as_text=True)
        form_key = extract_hidden(datasets_html, "form_key")
        uploaded = self.client.post(
            "/datasets/upload",
            data={"form_key": form_key, "csv": (io.BytesIO(make_csv_bytes()), "stale_flash.csv")},
            content_type="multipart/form-data",
        )
        dataset_key = uploaded.headers["Location"].rstrip("/").split("/")[-1]
        detail_html = self.client.get(f"/datasets/{dataset_key}").get_data(as_text=True)
        nonce = extract_hidden(detail_html, "nonce")

        with self.client.session_transaction() as sess:
            sess["_flashes"] = [("ok", "Đã hoàn tất huấn luyện và tự động đồng bộ mô hình.")]

        with patch("backend.studio.subprocess.Popen", return_value=MagicMock()):
            response = self.client.post(
                f"/train/{dataset_key}",
                data={
                    "form_key": form_key,
                    "nonce": nonce,
                    "provider": "local",
                    "device": "cpu",
                    "epochs": "1",
                    "window": "1",
                    "experiment": "E4",
                    "negative-ratio": "5",
                    "train-pct": "50",
                    "val-pct": "25",
                    "test-pct": "25",
                },
                follow_redirects=True,
            )
        html = response.get_data(as_text=True)
        self.assertIn("Đã khởi tạo tác vụ huấn luyện.", html)
        self.assertNotIn("Đã hoàn tất huấn luyện và tự động đồng bộ mô hình.", html)

    def test_models_comparison_separates_different_max_companies_and_different_test_sets(self):
        run_full = "lstm-" + "1" * 32
        run_sub = "lstm-" + "2" * 32
        write_experiment_run(self.artifacts / run_full, source="v4finbench:h2", experiment="E1", max_companies=0)
        write_experiment_run(self.artifacts / run_sub, source="v4finbench:h2", experiment="E4", max_companies=10000, pos_weight=5.0)

        html = self.client.get("/models").get_data(as_text=True)
        self.assertIn("data-comparability-warning", html)
        self.assertIn("max_companies=10000", html)

        # Same split dates and source, but different test set counts -> must NOT be in the same group
        for p in (self.artifacts / run_full, self.artifacts / run_sub):
            for child in p.iterdir():
                child.unlink()
            p.rmdir()
        run_t1 = "lstm-" + "3" * 32
        run_t2 = "lstm-" + "4" * 32
        write_experiment_run(self.artifacts / run_t1, source="selected.csv", experiment="E1", test_cm=[[80, 10], [5, 15]])
        write_experiment_run(self.artifacts / run_t2, source="selected.csv", experiment="E2", test_cm=[[40, 5], [2, 8]])

        html_diff_test = self.client.get("/models").get_data(as_text=True)
        self.assertIn("data-comparability-warning", html_diff_test)
        self.assertIn("test=110", html_diff_test)
        self.assertIn("test=55", html_diff_test)

    def test_models_comparison_warns_when_comparability_metadata_is_missing(self):
        run_unverified = "lstm-" + "5" * 32
        write_experiment_run(
            self.artifacts / run_unverified,
            source="v4finbench:h2",
            experiment="E1",
            max_companies=None,
            split_dates=None,
        )
        html = self.client.get("/models").get_data(as_text=True)
        self.assertIn("data-comparability-unverified", html)
        self.assertIn("max_companies", html)
        self.assertIn("mốc chia thời gian", html)

    def test_local_worker_forces_utf8_io_for_vietnamese_logs_under_cp1252(self):
        import subprocess
        import sys
        from backend.training_worker import worker_subprocess_env

        with patch.dict("os.environ", {"PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}, clear=False):
            env = worker_subprocess_env()
        self.assertEqual(env["PYTHONUTF8"], "1")
        self.assertEqual(env["PYTHONIOENCODING"], "utf-8")

        log_path = Path(self.temp.name) / "vietnamese.log"
        with log_path.open("wb") as stream:
            proc = subprocess.run(
                [sys.executable, "-c", "print('[1/5] Đang nạp dữ liệu và kiểm tra các quan sát...')"],
                stdout=stream,
                stderr=subprocess.STDOUT,
                env=env,
            )
        self.assertEqual(proc.returncode, 0)
        self.assertIn("[1/5] Đang nạp dữ liệu", log_path.read_text(encoding="utf-8"))

    def test_linked_job_metadata_verifies_max_companies_without_guessing_unlinked_runs(self):
        id_e1 = "a" * 32
        id_e4 = "b" * 32
        run_e1 = "lstm-" + id_e1
        run_e4 = "lstm-" + id_e4
        write_experiment_run(self.artifacts / run_e1, source="v4finbench:h2", experiment="E1", max_companies=None)
        write_experiment_run(self.artifacts / run_e4, source="v4finbench:h2", experiment="E4", max_companies=None, pos_weight=5.0)

        for job_id, run_id, exp in ((id_e1, run_e1, "E1"), (id_e4, run_e4, "E4")):
            jdir = self.artifacts / "jobs" / job_id
            jdir.mkdir(parents=True)
            (jdir / "job.json").write_text(
                json.dumps(
                    {
                        "id": job_id,
                        "model": run_id,
                        "args": ["--v4finbench", "--v4-task", "h2", "--experiment", exp, "--max-companies", "10000"],
                        "status": "complete",
                        "created": "2026-12-22T11:42:00+00:00",
                    }
                ),
                encoding="utf-8",
            )

        html_verified = self.client.get("/models").get_data(as_text=True)
        self.assertIn("max_companies=10000", html_verified)
        self.assertNotIn("data-comparability-unverified", html_verified)
        self.assertNotIn("data-comparability-warning", html_verified)

        # Adding an unlinked V4 run without max_companies must still warn unverified
        run_unlinked = "lstm-" + "c" * 32
        write_experiment_run(self.artifacts / run_unlinked, source="v4finbench:h2", experiment="E2", max_companies=None)
        html_unlinked = self.client.get("/models").get_data(as_text=True)
        self.assertIn("data-comparability-unverified", html_unlinked)
        self.assertIn("data-comparability-warning", html_unlinked)

        # A linked run with different max_companies (5000) must be separated into another group
        id_e3 = "d" * 32
        run_e3 = "lstm-" + id_e3
        write_experiment_run(self.artifacts / run_e3, source="v4finbench:h2", experiment="E3", max_companies=None)
        jdir_e3 = self.artifacts / "jobs" / id_e3
        jdir_e3.mkdir(parents=True)
        (jdir_e3 / "job.json").write_text(
            json.dumps(
                {
                    "id": id_e3,
                    "model": run_e3,
                    "args": ["--v4finbench", "--v4-task", "h2", "--experiment", "E3", "--max-companies", "5000"],
                    "status": "complete",
                    "created": "2026-12-22T11:43:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        html_diff = self.client.get("/models").get_data(as_text=True)
        self.assertIn("max_companies=5000", html_diff)
        self.assertIn("data-comparability-warning", html_diff)

    @patch("backend.studio.kaggle_account", return_value=None)
    def test_reused_nonce_after_back_creates_new_job_while_inflight_identical_dedups(self, _account):
        datasets_html = self.client.get("/datasets").get_data(as_text=True)
        form_key = extract_hidden(datasets_html, "form_key")
        uploaded = self.client.post(
            "/datasets/upload",
            data={"form_key": form_key, "csv": (io.BytesIO(make_csv_bytes()), "back_nonce.csv")},
            content_type="multipart/form-data",
        )
        dataset_key = uploaded.headers["Location"].rstrip("/").split("/")[-1]
        detail_html = self.client.get(f"/datasets/{dataset_key}").get_data(as_text=True)
        reused_nonce = extract_hidden(detail_html, "nonce")

        base_form = {
            "form_key": form_key,
            "nonce": reused_nonce,
            "provider": "local",
            "device": "cpu",
            "epochs": "1",
            "window": "1",
            "experiment": "E2",
            "negative-ratio": "5",
            "train-pct": "50",
            "val-pct": "25",
            "test-pct": "25",
        }

        # 1) First submit creates E2 job in 'starting' state
        with patch("backend.studio.subprocess.Popen", return_value=MagicMock()) as popen_first:
            first = self.client.post(f"/train/{dataset_key}", data=base_form)
            self.assertEqual(first.status_code, 303)
            self.assertIn(f"/jobs/{reused_nonce}", first.headers["Location"])
            popen_first.assert_called_once()

        # 2) Identical double-submit while still in-flight deduplicates (no second Popen)
        with patch("backend.studio.subprocess.Popen", return_value=MagicMock()) as popen_dup:
            dup = self.client.post(f"/train/{dataset_key}", data=base_form)
            self.assertEqual(dup.status_code, 303)
            self.assertIn(f"/jobs/{reused_nonce}", dup.headers["Location"])
            popen_dup.assert_not_called()

        # 3) Mark E2 complete, simulate Browser Back with same nonce + changed experiment E3
        job_path = self.artifacts / "jobs" / reused_nonce / "job.json"
        done_job = json.loads(job_path.read_text(encoding="utf-8"))
        done_job["status"] = "complete"
        job_path.write_text(json.dumps(done_job), encoding="utf-8")

        e3_form = {**base_form, "experiment": "E3"}
        with patch("backend.studio.subprocess.Popen", return_value=MagicMock()) as popen_e3:
            second = self.client.post(f"/train/{dataset_key}", data=e3_form)
            self.assertEqual(second.status_code, 303)
            popen_e3.assert_called_once()

        new_location = second.headers["Location"]
        match = re.search(r"/jobs/([a-f0-9]{32})", new_location)
        self.assertIsNotNone(match)
        new_job_id = match.group(1)
        self.assertNotEqual(new_job_id, reused_nonce)
        new_job = json.loads((self.artifacts / "jobs" / new_job_id / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(new_job["experiment"], "E3")
        self.assertIn("--experiment", new_job["args"])
        self.assertEqual(new_job["args"][new_job["args"].index("--experiment") + 1], "E3")

    def test_cancel_local_and_kaggle_jobs_via_studio_endpoint(self):
        # 1) Active local job
        local_id = "1" * 32
        local_dir = self.artifacts / "jobs" / local_id
        local_dir.mkdir(parents=True)
        (local_dir / "job.json").write_text(
            json.dumps(
                {
                    "id": local_id,
                    "name": "V4FinBench (h2)",
                    "provider": "local",
                    "status": "starting",
                    "worker_pid": 99991,
                    "trainer_pid": 99992,
                    "args": ["--v4finbench"],
                    "created": "2026-12-22T14:40:00+00:00",
                }
            ),
            encoding="utf-8",
        )

        job_html = self.client.get(f"/jobs/{local_id}").get_data(as_text=True)
        form_key = extract_hidden(job_html, "form_key")
        self.assertIn(f'/jobs/{local_id}/cancel', job_html)
        self.assertIn('id="cancel-job-form"', job_html)

        with patch("backend.studio.terminate_pid") as mocked_term:
            res = self.client.post(f"/jobs/{local_id}/cancel", data={"form_key": form_key}, follow_redirects=True)
            self.assertEqual(res.status_code, 200)
            mocked_term.assert_any_call(99992)
            mocked_term.assert_any_call(99991)

        updated = json.loads((local_dir / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(updated["status"], "canceled")
        self.assertTrue((local_dir / "cancel.requested").is_file())
        self.assertIn("[Đã hủy]", (local_dir / "training.log").read_text(encoding="utf-8"))
        after_html = res.get_data(as_text=True)
        self.assertIn("Đã hủy", after_html)
        self.assertNotIn('id="cancel-job-form"', after_html)

        # Canceling an already terminal job rejects cleanly
        again = self.client.post(f"/jobs/{local_id}/cancel", data={"form_key": form_key}, follow_redirects=True)
        self.assertIn("toast-error", again.get_data(as_text=True))

        # 2) Active Kaggle job
        kaggle_id = "2" * 32
        kaggle_dir = self.artifacts / "jobs" / kaggle_id
        kaggle_dir.mkdir(parents=True)
        (kaggle_dir / "job.json").write_text(
            json.dumps(
                {
                    "id": kaggle_id,
                    "name": "V4FinBench (h2)",
                    "provider": "kaggle",
                    "reference": "user/finrisk-2222222222222222",
                    "status": "running",
                    "args": ["--v4finbench"],
                    "created": "2026-12-22T14:40:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        res_k = self.client.post(f"/jobs/{kaggle_id}/cancel", data={"form_key": form_key})
        self.assertEqual(res_k.status_code, 303)
        k_job = json.loads((kaggle_dir / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(k_job["status"], "canceled")
        with patch("backend.studio.remote_status") as mocked_remote:
            sync_res = self.client.post(f"/jobs/{kaggle_id}/sync", data={"form_key": form_key})
            self.assertEqual(sync_res.status_code, 200)
            self.assertTrue(sync_res.get_json()["terminal"])
            mocked_remote.assert_not_called()

    def test_worker_honors_cancel_requested_and_writes_no_partial_model(self):
        from backend.training_worker import run as run_worker

        job_id = "3" * 32
        folder = self.artifacts / "jobs" / job_id
        folder.mkdir(parents=True)
        (folder / "job.json").write_text(
            json.dumps(
                {
                    "id": job_id,
                    "name": "Cancel Test",
                    "provider": "local",
                    "status": "starting",
                    "args": ["--demo", "--epochs", "1"],
                    "csv": None,
                    "artifacts": str(self.artifacts),
                    "created": "2026-12-22T14:40:00+00:00",
                }
            ),
            encoding="utf-8",
        )
        (folder / "cancel.requested").write_text("1", encoding="utf-8")
        run_worker(folder)
        final_job = json.loads((folder / "job.json").read_text(encoding="utf-8"))
        self.assertEqual(final_job["status"], "canceled")
        self.assertFalse((self.artifacts / f"lstm-{job_id}").exists())
