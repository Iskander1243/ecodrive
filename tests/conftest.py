"""Общие фикстуры: временная база, приложение с фальшивым анализатором (без загрузки YOLO)."""

import os
import sys
from datetime import datetime

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import db  # noqa: E402
from web import create_app  # noqa: E402


class FakeAnalyzer:
    """Подменяет EcoDriveController: «находит» одно нарушение в каждом видео."""

    def __init__(self, db_path):
        self.db_path = db_path
        self.calls = []

    def process_video(self, path, show=False, progress=None, stop_event=None):
        self.calls.append(path)
        if progress:
            progress(50, 100)
        if os.path.basename(path).endswith("_bad.mp4"):
            raise ValueError("Не удалось открыть видео")
        db.insert_violation("777ABC02", "Тестовое нарушение", db_path=self.db_path)
        return 1


@pytest.fixture
def db_path(tmp_path):
    path = str(tmp_path / "test.db")
    db.init_db(path)
    db.insert_violation("777ABC02", "Превышение (дым)", when=datetime(2026, 7, 29, 13, 18, 15), db_path=path)
    db.insert_violation("UNKNOWN", "Превышение (дым)", when=datetime(2026, 7, 31, 17, 39, 27), db_path=path)
    db.insert_violation("123XYZ01", "Превышение (дым)", when=datetime(2026, 7, 31, 18, 15, 19), db_path=path)
    return path


@pytest.fixture
def analyzer(db_path):
    return FakeAnalyzer(db_path)


@pytest.fixture
def app(db_path, tmp_path, analyzer):
    application = create_app(
        {
            "TESTING": True,
            "WTF_CSRF_ENABLED": False,
            "DB_PATH": db_path,
            "UPLOAD_FOLDER": str(tmp_path / "videos"),
            "SECRET_KEY": "test",
            "ADMIN_USERNAME": "admin",
            "ADMIN_PASSWORD": "admin123",
        },
        analyzer_factory=lambda: analyzer,
    )
    return application


@pytest.fixture
def client(app):
    return app.test_client()


@pytest.fixture
def admin(client):
    resp = client.post("/login", data={"username": "admin", "password": "admin123"})
    assert resp.status_code == 302
    return client
