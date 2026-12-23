from unittest import TestCase

from backend.app import app


class AppRoutingTest(TestCase):
    def setUp(self):
        self.client = app.test_client()

    def test_root_redirects_to_datasets_and_removed_pages_return_404(self):
        root = self.client.get("/")
        self.assertEqual(root.status_code, 302)
        self.assertTrue(root.headers["Location"].endswith("/datasets"))

        for removed in ("/api/predict", "/datasets/demo", "/reports", "/test"):
            with self.subTest(path=removed):
                self.assertEqual(self.client.get(removed).status_code, 404)

    def test_health_and_static_assets(self):
        self.assertEqual(self.client.get("/health").get_json(), {"status": "ok"})
        for path in ("/static/style.css", "/static/toast.js"):
            with self.subTest(path=path), self.client.get(path) as response:
                self.assertEqual(response.status_code, 200)
                self.assertTrue(response.get_data())
