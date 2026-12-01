"""Тесты вспомогательных частей детектора (без загрузки YOLO и без Tesseract)."""

import os

import numpy as np

import db
import script
import view_db


def test_clean_plate_text():
    assert script.clean_plate_text(" a12-3bc\n") == "A123BC"
    assert script.clean_plate_text("") == ""


def test_exhaust_roi_is_inside_frame():
    roi = script.SmokeDetector.get_exhaust_roi((100, 200, 3), [150, 50, 220, 120])
    rx1, ry1, rx2, ry2 = roi
    assert 0 <= rx1 < rx2 <= 200 and 0 <= ry1 < ry2 <= 100


def test_smoke_detector_without_background_returns_false():
    det = script.SmokeDetector(script.Config())
    frame = np.zeros((100, 200, 3), np.uint8)
    assert det.detect(frame, [10, 10, 50, 50]) is False


def test_smoke_detector_detects_moving_gray_area():
    cfg = script.Config()
    det = script.SmokeDetector(cfg)
    black = np.zeros((120, 160, 3), np.uint8)
    for _ in range(30):
        det.update_background(black)
    smoke = black.copy()
    smoke[60:120, :] = (128, 128, 128)  # серое «облако» под машиной
    det.update_background(smoke)
    assert det.detect(smoke, [40, 20, 120, 80]) is True
    det.reset()
    assert det.fg_mask is None


def test_find_videos(tmp_path):
    for name in ("a.mp4", "b.AVI", "c.txt"):
        (tmp_path / name).write_bytes(b"")
    assert [os.path.basename(p) for p in script.find_videos(str(tmp_path))] == ["a.mp4", "b.AVI"]
    assert script.find_videos(str(tmp_path / "missing")) == []


def test_database_logger_writes_rows(tmp_path):
    path = str(tmp_path / "log.db")
    logger = script.DatabaseLogger(path)
    logger.log(" ab123 ", "дым")
    logger.flush()
    logger.stop()
    rows = db.query_violations(db_path=path)
    assert rows[0]["number"] == "AB123"


def test_view_db_report(db_path, tmp_path):
    report = tmp_path / "report.txt"
    assert view_db.main(db_path, str(report)) == 0
    text = report.read_text(encoding="utf-8")
    assert "777ABC02" in text and "ОТЧЕТ" in text
    assert view_db.main(str(tmp_path / "missing.db"), str(report)) == 1
