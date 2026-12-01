from datetime import datetime

import db


def test_time_format_is_unchanged(db_path):
    row = db.query_violations(db_path=db_path)[-1]
    assert row["time"] == "29.07.2026 | Время: 13:18:15"


def test_query_order_and_filters(db_path):
    rows = db.query_violations(db_path=db_path)
    assert [r["number"] for r in rows] == ["123XYZ01", "UNKNOWN", "777ABC02"]  # новые сверху

    assert len(db.query_violations(db.ViolationFilter(number="777"), db_path=db_path)) == 1
    assert len(db.query_violations(db.ViolationFilter(date="31.07.2026"), db_path=db_path)) == 2
    assert len(db.query_violations(db.ViolationFilter(date="2026-07-31"), db_path=db_path)) == 0  # без нормализации
    assert len(db.query_violations(db.ViolationFilter(time="18:15"), db_path=db_path)) == 1


def test_time_filter_matches_old_format(db_path):
    with db.connect(db_path) as conn:
        conn.execute("INSERT INTO violations (number, time, violation) VALUES (?, ?, ?)",
                     ("OLD1", "29.07.2026 | Время видео: 14:17:14", "старая запись"))
    found = db.query_violations(db.ViolationFilter(time="14:17"), db_path=db_path)
    assert [r["number"] for r in found] == ["OLD1"]


def test_filter_from_args_normalizes():
    flt = db.ViolationFilter.from_args({"number": " ab12 ", "date": "2026-07-31", "time": " 10:00 "})
    assert flt.as_dict() == {"number": "AB12", "date": "31.07.2026", "time": "10:00"}


def test_pagination_and_count(db_path):
    assert db.count_violations(db_path=db_path) == 3
    page = db.query_violations(limit=2, offset=2, db_path=db_path)
    assert [r["number"] for r in page] == ["777ABC02"]


def test_find_latest_by_number(db_path):
    db.insert_violation("777ABC02", "повтор", when=datetime(2026, 8, 1, 9, 0, 0), db_path=db_path)
    row = db.find_latest_by_number("777abc02", db_path=db_path)
    assert row["violation"] == "повтор"
    assert db.find_latest_by_number("NOPE", db_path=db_path) is None
    assert db.find_latest_by_number("", db_path=db_path) is None


def test_stats(db_path):
    s = db.stats(db_path)
    assert s["total"] == 3 and s["unknown"] == 1 and s["recognized"] == 2
    assert s["by_day"] == [{"day": "29.07.2026", "count": 1}, {"day": "31.07.2026", "count": 2}]


def test_normalize_plate():
    assert db.normalize_plate(" a 123-bc 01 ") == "A123BC01"
    assert db.normalize_plate("") == ""
