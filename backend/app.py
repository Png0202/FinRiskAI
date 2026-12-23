"""Local Flask application for FinRiskAI Studio and Kaggle Cloud training."""

import os
from pathlib import Path
import secrets

from flask import Flask, jsonify, redirect, url_for

from backend.studio import studio

ROOT = Path(__file__).resolve().parents[1]
WEB_DIR = ROOT / "frontend"
app = Flask(
    __name__,
    template_folder=str(WEB_DIR / "templates"),
    static_folder=str(WEB_DIR / "static"),
)
app.secret_key = os.environ.get("FINRISK_SECRET_KEY") or secrets.token_urlsafe(32)
app.config.update(
    ARTIFACTS=str(ROOT / "artifacts"),
    STUDIO_DATA=str(ROOT / "data" / "interim" / "studio"),
    MAX_CONTENT_LENGTH=2 * 1024 * 1024,
)
app.register_blueprint(studio)


@app.get("/")
def index():
    return redirect(url_for("studio.datasets"), code=302)


@app.get("/health")
def health():
    return jsonify(status="ok")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
