"""Local Flask dashboard and JSON endpoints for FinRiskAI's demo."""

from datetime import date
from pathlib import Path

from flask import Flask, jsonify, render_template, request

from backend.demo_data import COMPANIES
from backend.demo_report import build_demo_report

WEB_DIR = Path(__file__).resolve().parents[1] / "frontend"
app = Flask(
    __name__,
    template_folder=str(WEB_DIR / "templates"),
    static_folder=str(WEB_DIR / "static"),
)

LEVEL_LABELS = {"high": "Cao", "watch": "Theo dõi", "low": "Thấp"}


class QueryError(ValueError):
    def __init__(self, message: str, status: int):
        super().__init__(message)
        self.status = status


def lookup_report(company: str, as_of: str) -> dict:
    if not company:
        raise QueryError("Chọn doanh nghiệp để tra cứu.", 400)
    if company not in COMPANIES:
        raise QueryError("Mã doanh nghiệp này chưa có trong dữ liệu demo.", 404)
    try:
        lookup_date = date.fromisoformat(as_of)
        if lookup_date.isoformat() != as_of:
            raise ValueError
    except ValueError:
        raise QueryError("Nhập ngày tra cứu theo định dạng YYYY-MM-DD.", 400) from None

    report = build_demo_report(company, lookup_date)
    if report is None:
        raise QueryError("Chưa có dữ liệu vào hoặc trước ngày đã chọn.", 404)
    return report


@app.template_filter("local_date")
def local_date(value: str) -> str:
    return date.fromisoformat(value).strftime("%d/%m/%Y")


@app.get("/")
def index():
    company = request.args.get("company", next(iter(COMPANIES))).strip().upper()
    default_date = COMPANIES[company]["snapshots"][-1][0] if company in COMPANIES else ""
    as_of = request.args.get("as_of", default_date)

    report = None
    error = None
    status = 200
    try:
        report = lookup_report(company, as_of)
    except QueryError as exc:
        error = str(exc)
        status = exc.status

    return render_template(
        "index.html",
        companies=COMPANIES,
        selected_company=company,
        as_of=as_of,
        report=report,
        error=error,
        level_labels=LEVEL_LABELS,
    ), status


@app.get("/api/predict")
def api_predict():
    company = request.args.get("company", "").strip().upper()
    as_of = request.args.get("as_of", "")
    try:
        report = lookup_report(company, as_of)
    except QueryError as exc:
        return jsonify(error=str(exc)), exc.status
    return jsonify(report)


@app.get("/health")
def health():
    return jsonify(status="ok", mode="demo")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
