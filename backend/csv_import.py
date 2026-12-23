"""Clean a financial CSV with disk-backed ordering and duplicate detection."""
import csv
import json
import math
import sqlite3
from contextlib import closing
from datetime import datetime
from itertools import chain
from pathlib import Path

from preprocessing.sequences import METADATA, parse_date, parse_observation


def clean_financial_csv(original: Path, selected: Path, index: Path) -> dict:
    with original.open(encoding="utf-8-sig", newline="") as source, closing(sqlite3.connect(index)) as db:
        leading_blanks = 0
        header = source.readline(65537)
        while header and len(header) <= 65536 and not header.strip():
            leading_blanks += 1
            header = source.readline(65537)
        if not header:
            raise ValueError("CSV trống.")
        if len(header) > 65536:
            raise ValueError("Dòng tiêu đề CSV dài quá 65.536 ký tự.")
        delimiter = csv.Sniffer().sniff(header, delimiters=",;\t").delimiter
        reader = csv.reader(chain([header], source), delimiter=delimiter, strict=True)
        columns = [name.strip() for name in next(reader)]
        columns = [name.lower() if name.lower() in METADATA else name for name in columns]
        features = [name for name in columns if name not in METADATA]
        if (set(METADATA).difference(columns) or len(columns) != len(set(columns))
                or not 1 <= len(features) <= 256 or any(not f or f.startswith("-") for f in features)):
            raise ValueError("Kiểm tra bốn cột bắt buộc, tên cột trùng và 1–256 đặc trưng số.")
        db.execute("CREATE TABLE obs(company TEXT, day TEXT, payload TEXT, PRIMARY KEY(company, day)) WITHOUT ROWID")
        duplicates = missing = 0
        blanks = leading_blanks
        for fields in reader:
            if not fields or all(not field.strip() for field in fields):
                blanks += 1
                continue
            try:
                if len(fields) != len(columns):
                    raise ValueError("số trường khác tiêu đề")
                row = dict(zip(columns, (v.strip() for v in fields)))
                for name in ("as_of_date", "label_end_date"):
                    if "/" in row[name]:
                        row[name] = datetime.strptime(row[name], "%d/%m/%Y").date().isoformat()
                for name in features:
                    value = row[name]
                    if value.upper() in {"", "NA", "N/A", "NULL", "NAN"}:
                        row[name] = ""
                    elif delimiter == ";" and "," in value:
                        row[name] = value.replace(",", ".")
                obs = parse_observation(row, features)
                values = ["" if math.isnan(v) else repr(v) for v in obs.features]
                payload = json.dumps([row["label"], row["label_end_date"], *values])
                key = (obs.company_id, obs.as_of_date.isoformat())
                inserted = db.execute("INSERT OR IGNORE INTO obs VALUES(?,?,?)", (*key, payload))
                if inserted.rowcount:
                    missing += values.count("")
                else:
                    previous = db.execute("SELECT payload FROM obs WHERE company=? AND day=?", key).fetchone()[0]
                    if previous != payload:
                        raise ValueError("cùng doanh nghiệp và ngày nhưng giá trị hoặc nhãn khác nhau")
                    duplicates += 1
            except ValueError as exc:
                raise ValueError(f"Dòng {leading_blanks + reader.line_num}: {exc}") from exc
        rows, companies, first, last, positive, negative = db.execute(
            """SELECT count(*), count(distinct company), min(day), max(day),
                      count(*) filter(where json_extract(payload,'$[0]')='1'),
                      count(*) filter(where json_extract(payload,'$[0]')='0') FROM obs""").fetchone()
        if not rows:
            raise ValueError("CSV chưa có quan sát.")
        with selected.open("w", encoding="utf-8", newline="") as output:
            writer = csv.writer(output)
            writer.writerow([*METADATA, *features])
            for company, day, payload in db.execute("SELECT company,day,payload FROM obs ORDER BY company,day"):
                writer.writerow([company, day, *json.loads(payload)])
        return dict(features=features, rows=rows, companies=companies, duplicates=duplicates,
                    missing=missing, blanks=blanks, first=first, last=last, positive=positive,
                    negative=negative, bytes=original.stat().st_size)


def export_zscores(cleaned: Path, target: Path, features: list[str], cutoff: str) -> dict:
    """Fit population moments in one pass over eligible rows, then transform in a second pass."""
    parse_date(cutoff)
    counts = dict.fromkeys(features, 0)
    means = dict.fromkeys(features, 0.0)
    sums = dict.fromkeys(features, 0.0)
    train_rows = 0
    with cleaned.open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            end = row["label_end_date"]
            if not end or row["as_of_date"] >= cutoff or end >= cutoff:
                continue
            train_rows += 1
            for name in features:
                if row[name] == "":
                    continue
                value = float(row[name])
                counts[name] += 1
                delta = value - means[name]
                means[name] += delta / counts[name]
                sums[name] += delta * (value - means[name])
    if not train_rows:
        raise ValueError("Chưa có dòng có kỳ nhãn kết thúc trước mốc chuẩn hóa đã chọn.")
    scales = {}
    for name in features:
        if not counts[name]:
            raise ValueError(f"Cột {name} thiếu toàn bộ giá trị trong tập train.")
        if not math.isfinite(sums[name]) or sums[name] < 0:
            raise ValueError(f"Giá trị cột {name} vượt phạm vi tính z-score.")
        scales[name] = math.sqrt(sums[name] / counts[name]) or 1.0
    with cleaned.open(encoding="utf-8", newline="") as source, target.open("w", encoding="utf-8", newline="") as output:
        writer = csv.DictWriter(output, fieldnames=[*METADATA, *features])
        writer.writeheader()
        for row in csv.DictReader(source):
            for name in features:
                if row[name] != "":
                    value = (float(row[name]) - means[name]) / scales[name]
                    if not math.isfinite(value):
                        raise ValueError(f"Giá trị cột {name} vượt phạm vi tính z-score.")
                    row[name] = value
            writer.writerow(row)
    return dict(cutoff=cutoff, train_rows=train_rows, means=means, scales=scales, counts=counts)
