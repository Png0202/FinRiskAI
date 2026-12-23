import io
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from backend.app import app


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


class DedicatedImbalancePageTest(TestCase):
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
    def test_v4_and_csv_have_dedicated_imbalance_page_with_flow_cards_and_formulas(self, _account):
        # V4FinBench dataset page links to dedicated imbalance page
        v4_detail = self.client.get("/datasets/v4finbench").get_data(as_text=True)
        self.assertIn("/datasets/v4finbench/imbalance", v4_detail)

        # Dedicated V4 imbalance page renders E1-E4 cards, ratio 1/3/5/10 (default 5), flow diagram & formulas
        v4_imb = self.client.get("/datasets/v4finbench/imbalance")
        self.assertEqual(v4_imb.status_code, 200)
        html = v4_imb.get_data(as_text=True)
        self.assertIn("Xử lý mất cân bằng lớp", html)
        self.assertNotIn("xem trước chính xác", html)
        self.assertIn("tác động dự kiến", html)
        for code in ("E1", "E2", "E3", "E4"):
            self.assertIn(f'value="{code}"', html)
        self.assertIn('name="negative-ratio"', html)
        self.assertRegex(html, r'<option value="5"[^>]*selected')
        self.assertIn("data-imbalance-flow", html)
        self.assertIn("data-train-sampling-chart", html)
        self.assertIn("pos_weight", html)
        self.assertIn("Validation", html)
        self.assertIn("Testing", html)

        # Uploaded CSV also has its own dedicated imbalance page
        datasets_html = self.client.get("/datasets").get_data(as_text=True)
        form_key = extract_hidden(datasets_html, "form_key")
        up = self.client.post(
            "/datasets/upload",
            data={"form_key": form_key, "csv": (io.BytesIO(make_csv_bytes()), "imb_test.csv")},
            content_type="multipart/form-data",
        )
        csv_key = up.headers["Location"].rstrip("/").split("/")[-1]
        csv_detail = self.client.get(f"/datasets/{csv_key}").get_data(as_text=True)
        self.assertIn(f"/datasets/{csv_key}/imbalance", csv_detail)

        csv_imb = self.client.get(f"/datasets/{csv_key}/imbalance")
        self.assertEqual(csv_imb.status_code, 200)
        self.assertIn("imb_test.csv", csv_imb.get_data(as_text=True))

    @patch("backend.studio.kaggle_account", return_value=None)
    def test_configuration_roundtrip_preserves_all_selections_and_never_launches_silently(self, _account):
        query = (
            "?experiment=E4&negative-ratio=3&window=4&train-pct=50&val-pct=25&test-pct=25"
            "&v4-task=h3&max-companies=10000&epochs=7&provider=local&device=cpu"
        )
        imb_html = self.client.get(f"/datasets/v4finbench/imbalance{query}").get_data(as_text=True)
        self.assertRegex(imb_html, r'value="E4"[^>]*checked')
        self.assertRegex(imb_html, r'<option value="3"[^>]*selected')
        self.assertIn('value="10000"', imb_html)
        self.assertIn('value="7"', imb_html)

        # Returning to /datasets/v4finbench preserves all settings and does NOT create any job
        back_html = self.client.get(f"/datasets/v4finbench{query}").get_data(as_text=True)
        self.assertIn('name="experiment" value="E4"', back_html)
        self.assertIn('name="negative-ratio" value="3"', back_html)
        self.assertIn('value="10000"', back_html)
        self.assertIn('value="7"', back_html)
        self.assertIn('value="4"', back_html)
        self.assertRegex(back_html, r'<option value="local"[^>]*selected')
        self.assertFalse((self.artifacts / "jobs").exists())

        # Invalid query parameters fall back safely without 500
        safe = self.client.get("/datasets/v4finbench/imbalance?experiment=BAD&negative-ratio=99&train-pct=abc")
        self.assertEqual(safe.status_code, 200)
        self.assertRegex(safe.get_data(as_text=True), r'value="E1"[^>]*checked')

    def test_job_snapshot_and_page_show_real_sampling_only_when_present(self):
        from backend.studio import job_progress_snapshot

        # 1) Job with real Training sampling log line -> parsed accurately
        job_id = "a" * 32
        folder = self.artifacts / "jobs" / job_id
        folder.mkdir(parents=True)
        (folder / "training.log").write_text(
            "[2/5] Đang tạo cửa sổ...\n"
            "Training sampling: {'seed': 42, 'negative_per_positive': 5, "
            "'before': {'positive': 41, 'negative': 16045, 'total': 16086}, "
            "'after': {'positive': 41, 'negative': 205, 'total': 246}, 'enabled': True}\n"
            "[3/5] Đang huấn luyện...\n",
            encoding="utf-8",
        )
        job = {
            "id": job_id,
            "name": "V4FinBench (h2)",
            "dataset_key": "v4finbench",
            "provider": "local",
            "experiment": "E4",
            "negative_ratio": 5,
            "status": "starting",
            "args": ["--v4finbench", "--experiment", "E4", "--negative-ratio", "5"],
            "created": "2026-12-22T14:50:00+00:00",
        }
        (folder / "job.json").write_text(json.dumps(job), encoding="utf-8")

        with app.test_request_context():
            snap = job_progress_snapshot(folder, job)
        self.assertIsNotNone(snap["sampling_actual"])
        self.assertEqual(snap["sampling_actual"]["before"]["negative"], 16045)
        self.assertEqual(snap["sampling_actual"]["after"]["negative"], 205)
        self.assertEqual(snap["sampling_actual"]["removed_negatives"], 15840)

        job_html = self.client.get(f"/jobs/{job_id}").get_data(as_text=True)
        self.assertIn("16,045", job_html)
        self.assertIn("205", job_html)
        self.assertIn("15,840", job_html)
        self.assertIn("/datasets/v4finbench/imbalance", job_html)

        # 2) Preflight failed / canceled job without sampling log -> sampling_actual is None (no fake stats)
        fail_id = "b" * 32
        fail_folder = self.artifacts / "jobs" / fail_id
        fail_folder.mkdir(parents=True)
        (fail_folder / "training.log").write_text("[Cảnh báo] Lỗi preflight.\n", encoding="utf-8")
        fail_job = {
            "id": fail_id,
            "name": "V4FinBench (h2)",
            "dataset_key": "v4finbench",
            "provider": "local",
            "experiment": "E4",
            "status": "canceled",
            "error": "Tác vụ đã bị hủy.",
            "args": ["--v4finbench"],
            "created": "2026-12-22T14:51:00+00:00",
        }
        (fail_folder / "job.json").write_text(json.dumps(fail_job), encoding="utf-8")
        with app.test_request_context():
            fail_snap = job_progress_snapshot(fail_folder, fail_job)
        self.assertIsNone(fail_snap["sampling_actual"])
        fail_html = self.client.get(f"/jobs/{fail_id}").get_data(as_text=True)
        self.assertIn("Chưa có thống kê thực tế từ pipeline", fail_html)

        # 3) Completed job with ?watch=1 stays on job page (no auto-redirect) so user can inspect real sampling & click model link
        done_id = "c" * 32
        model_id = "lstm-" + done_id
        model_dir = self.artifacts / model_id
        model_dir.mkdir(parents=True)
        (model_dir / "config.json").write_text(
            json.dumps(
                {
                    "model": "RiskLSTM",
                    "source": "v4finbench:h2",
                    "experiment": "E4",
                    "pos_weight": 5.0,
                    "sampling": {
                        "enabled": True,
                        "seed": 42,
                        "negative_per_positive": 5,
                        "before": {"positive": 41, "negative": 16045, "total": 16086},
                        "after": {"positive": 41, "negative": 205, "total": 246},
                    },
                }
            ),
            encoding="utf-8",
        )
        done_folder = self.artifacts / "jobs" / done_id
        done_folder.mkdir(parents=True)
        done_job = {
            "id": done_id,
            "name": "V4FinBench (h2)",
            "dataset_key": "v4finbench",
            "provider": "local",
            "experiment": "E4",
            "negative_ratio": 5,
            "status": "complete",
            "model": model_id,
            "args": ["--v4finbench", "--experiment", "E4", "--negative-ratio", "5"],
            "created": "2026-12-22T14:55:00+00:00",
        }
        (done_folder / "job.json").write_text(json.dumps(done_job), encoding="utf-8")

        done_html = self.client.get(f"/jobs/{done_id}?watch=1").get_data(as_text=True)
        self.assertNotIn("window.location.replace", done_html)
        self.assertIn(f'href="/models/{model_id}"', done_html)
        self.assertIn("config.json", done_html)
        self.assertIn("16,045", done_html)
        self.assertIn("pos_weight = 5.000", done_html)
