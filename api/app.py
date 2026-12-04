"""Compatibility imports for backend.app."""

from backend.app import (
    WEB_DIR,
    app,
    LEVEL_LABELS,
    QueryError,
    lookup_report,
    local_date,
    index,
    api_predict,
    health,
)


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000)
