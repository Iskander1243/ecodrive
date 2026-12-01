"""Тесты распознавания номеров и логики нескольких попыток OCR на одну машину."""

from concurrent.futures import Future

import cv2
import numpy as np
import pytest

import db
import plate_ocr
import script


def test_clean_plate_text_maps_cyrillic():
    assert plate_ocr.clean_plate_text("777 авс 02") == "777ABC02"
    assert plate_ocr.clean_plate_text("а123вс77") == "A123BC77"


@pytest.mark.parametrize("plate, expected_min", [
    ("777ABC02", 1.0),   # формат РК
    ("A123BC77", 1.0),   # формат РФ
    ("AB12CD", 0.1),     # похоже на номер, но формат неизвестен
])
def test_plate_score_accepts_plates(plate, expected_min):
    assert plate_ocr.plate_score(plate, 0.9) >= expected_min


@pytest.mark.parametrize("text", ["TSGDRIFTCLIPS", "TIKTOK", "1234", "ABCDEFGH1", "12345678901"])
def test_plate_score_rejects_garbage(text):
    assert plate_ocr.plate_score(text, 0.99) == 0.0


def test_best_candidate_prefers_known_format_and_joins_parts():
    cands = [("TikTok", 0.99), ("AB12CD", 0.95), ("777 ABC 02", 0.80)]
    assert plate_ocr.best_candidate(cands)[0] == "777ABC02"
    assert plate_ocr.best_candidate([("tsg.drift.clips", 1.0)]) == ("", 0.0)


def _car_with_plate(text: str) -> np.ndarray:
    img = np.full((260, 400, 3), (90, 60, 40), np.uint8)
    cv2.rectangle(img, (105, 182), (295, 226), (255, 255, 255), -1)
    cv2.putText(img, text, (113, 216), cv2.FONT_HERSHEY_SIMPLEX, 1.05, (0, 0, 0), 3)
    return img


def test_rapidocr_reads_synthetic_plate():
    pytest.importorskip("rapidocr")
    ocr = plate_ocr.OcrProcessor(max_workers=1, engine="rapidocr")
    try:
        img = _car_with_plate("777ABC02")
        plate, score = ocr.submit(img, [0, 0, 400, 260]).result(timeout=60)
    finally:
        ocr.shutdown()
    assert plate == "777ABC02" and score > 1.5


def test_empty_region_returns_nothing():
    ocr = plate_ocr.OcrProcessor.__new__(plate_ocr.OcrProcessor)
    assert ocr.read_plate(np.zeros((10, 10, 3), np.uint8), [5, 5, 5, 5]) == ("", 0.0)


# ---------- Несколько попыток OCR на одну машину ----------

class FakeOcr:
    """Возвращает заранее заданные результаты по очереди."""

    def __init__(self, results):
        self.results = list(results)
        self.calls = 0

    def submit(self, frame, box):
        self.calls += 1
        fut = Future()
        fut.set_result(self.results.pop(0) if self.results else ("", 0.0))
        return fut

    def shutdown(self):
        pass


class AlwaysSmoke:
    def detect(self, frame, box):
        return True

    def reset(self):
        pass


def _controller(tmp_path, ocr_results, **cfg):
    c = script.EcoDriveController.__new__(script.EcoDriveController)
    c.config = script.Config(db_path=str(tmp_path / "t.db"), **cfg)
    c.smoke_detector = AlwaysSmoke()
    c.ocr = FakeOcr(ocr_results)
    c.logger = script.DatabaseLogger(c.config.db_path)
    c.active_tracks, c.pending_ocrs, c.readings = {}, [], {}
    return c


def _run(c, seconds, fps=10, track_id=7):
    frame = np.zeros((100, 100, 3), np.uint8)
    logged = 0
    for i in range(int(seconds * fps)):
        c._process_single_track(track_id, [10, 10, 90, 90], [10, 10, 90, 90], frame, frame, i / fps, "v.mp4")
        logged += c._process_completed_ocrs()
    return logged + c._wait_pending_ocrs()


def test_best_of_several_attempts_is_logged_once(tmp_path):
    c = _controller(tmp_path, [("", 0.0), ("777ABCO2", 0.6), ("777ABC02", 1.9)], ocr_max_attempts=5)
    assert _run(c, 5) == 1
    assert c.ocr.calls == 3  # после уверенного номера попытки прекращаются
    rows = db.query_violations(db_path=c.config.db_path)
    assert [r["number"] for r in rows] == ["777ABC02"]
    c.logger.stop()


def test_attempts_are_limited_and_unknown_logged(tmp_path):
    c = _controller(tmp_path, [], ocr_max_attempts=3)
    assert _run(c, 10) == 1
    assert c.ocr.calls == 3
    assert db.query_violations(db_path=c.config.db_path)[0]["number"] == "UNKNOWN"
    c.logger.stop()


def test_no_violation_before_smoke_threshold(tmp_path):
    c = _controller(tmp_path, [], smoke_duration_threshold=2.0)
    assert _run(c, 1.5) == 0
    assert c.ocr.calls == 0
    c.logger.stop()
