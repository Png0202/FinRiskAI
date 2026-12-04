from unittest import TestCase

from backend.app import app


class DemoAppTest(TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_lookup_uses_only_snapshots_available_on_requested_date(self):
        response = self.client.get("/api/predict?company=anp&as_of=2026-04-01")
        self.assertEqual(response.status_code, 200)
        report = response.get_json()
        self.assertEqual(report["mode"], "demo")
        self.assertEqual(report["snapshot_date"], "2026-03-31")
        self.assertEqual([entry["date"] for entry in report["history"]], [
            "2025-12-31", "2026-03-31",
        ])
        self.assertEqual(report["score"], 54)
        self.assertEqual(report["change"], 9)
        self.assertEqual(report["score"], report["base_score"] + sum(
            factor["points"] for factor in report["factors"]
        ))

    def test_lookup_reports_missing_history_and_rejects_invalid_input(self):
        cases = (
            ("ANP", "2025-12-30", 404),
            ("UNKNOWN", "2026-11-30", 404),
            ("ANP", "2026-02-30", 400),
            ("ANP", "20260331", 400),
            ("ANP", "", 400),
            ("", "2026-11-30", 400),
        )
        for company, as_of, status in cases:
            with self.subTest(company=company, as_of=as_of):
                response = self.client.get(
                    "/api/predict", query_string={"company": company, "as_of": as_of}
                )
                self.assertEqual(response.status_code, status)
                self.assertIn("error", response.get_json())

    def test_dashboard_renders_defaults_and_supports_querying_another_company(self):
        response = self.client.get("/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Giám sát rủi ro tài chính", response.get_data(as_text=True))
        self.assertIn("risk-trend", response.get_data(as_text=True))
        response = self.client.get("/?company=BHM&as_of=2025-12-31")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Bình Minh", response.get_data(as_text=True))
        self.assertIn("Chưa có kỳ trước", response.get_data(as_text=True))
        response = self.client.get("/?company=BHM&as_of=2025-12-30")
        self.assertEqual(response.status_code, 404)
        self.assertIn("Chưa có dữ liệu", response.get_data(as_text=True))

    def test_health_and_static_assets(self):
        self.assertEqual(self.client.get("/health").get_json(), {"status": "ok", "mode": "demo"})
        for path in ("/static/style.css", "/static/trend.js"):
            with self.subTest(path=path), self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.get_data())
