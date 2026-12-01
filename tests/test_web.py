import io

import openpyxl
from docx import Document

import db


def test_index_page(client):
    resp = client.get("/")
    assert resp.status_code == 200
    html = resp.get_data(as_text=True)
    assert "Народный контроль" in html and "Проверить статус автомобиля" in html


def test_404_page(client):
    resp = client.get("/no-such-page")
    assert resp.status_code == 404
    assert "Страница не найдена" in resp.get_data(as_text=True)


def test_check_found_and_not_found(client):
    data = client.post("/check", json={"number": "777 abc02"}).get_json()
    assert data["found"] is True and data["number"] == "777ABC02"
    assert client.post("/check", json={"number": "000AAA00"}).get_json()["found"] is False
    assert client.post("/check", json={}).get_json()["found"] is False
    assert client.post("/check", json={"number": "unknown"}).get_json()["found"] is False


def test_dashboard_requires_login(client):
    resp = client.get("/dashboard")
    assert resp.status_code == 302 and "/login" in resp.headers["Location"]
    assert client.get("/get_violations").status_code == 401
    assert client.get("/export/csv").status_code == 302


def test_login_wrong_password(client):
    resp = client.post("/login", data={"username": "admin", "password": "bad"})
    assert resp.status_code == 200
    assert "Неверный логин или пароль" in resp.get_data(as_text=True)


def test_login_redirects_to_safe_next_only(client):
    resp = client.post("/login?next=/export/csv", data={"username": "admin", "password": "admin123"})
    assert resp.headers["Location"].endswith("/export/csv")
    client.get("/logout")
    resp = client.post("/login?next=https://evil.example", data={"username": "admin", "password": "admin123"})
    assert resp.headers["Location"].endswith("/dashboard")


def test_dashboard_with_filters(admin):
    resp = admin.get("/dashboard")
    html = resp.get_data(as_text=True)
    assert resp.status_code == 200 and "777ABC02" in html and "123XYZ01" in html

    html = admin.get("/dashboard?number=777").get_data(as_text=True)
    assert "777ABC02" in html and "123XYZ01" not in html

    assert admin.get("/dashboard?page=abc").status_code == 200
    assert admin.get("/admin").status_code == 200


def test_dashboard_pagination(admin, db_path):
    for i in range(30):
        db.insert_violation(f"P{i:03d}", "x", db_path=db_path)
    html = admin.get("/dashboard?page=2").get_data(as_text=True)
    assert "Страница 2 из 2" in html


def test_exports(admin):
    resp = admin.get("/export/csv?number=777")
    text = resp.get_data().decode("utf-8")
    assert resp.status_code == 200 and text.startswith("﻿") and "777ABC02" in text and "123XYZ01" not in text

    resp = admin.get("/export/excel")
    wb = openpyxl.load_workbook(io.BytesIO(resp.data))
    assert wb.active.max_row == 4  # заголовок + 3 записи

    resp = admin.get("/export/word")
    doc = Document(io.BytesIO(resp.data))
    assert len(doc.tables[0].rows) == 4


def test_api_json(admin):
    assert len(admin.get("/get_violations").get_json()) == 3
    assert admin.get("/api/stats").get_json()["total"] == 3


def test_upload_rejects_bad_requests(client):
    assert client.post("/upload_video").status_code == 400
    resp = client.post("/upload_video", data={"video": (io.BytesIO(b"x"), "virus.exe")},
                       content_type="multipart/form-data")
    assert resp.status_code == 400 and "Недопустимый формат" in resp.get_json()["error"]


def test_upload_runs_background_job(app, client, analyzer, db_path):
    resp = client.post("/upload_video", data={"video": (io.BytesIO(b"fake"), "Видео регистратора.mp4")},
                       content_type="multipart/form-data")
    data = resp.get_json()
    assert data["success"] is True
    assert app.extensions["ecodrive_jobs"].wait_idle(10)

    job = client.get(f"/api/jobs/{data['job_id']}").get_json()
    assert job["status"] == "done" and job["violations"] == 1 and job["progress"] == 100
    assert "path" not in job
    assert analyzer.calls[0].endswith(".mp4")
    assert db.count_violations(db_path=db_path) == 4


def test_upload_job_error_is_reported(app, client):
    data = client.post("/upload_video", data={"video": (io.BytesIO(b"x"), "bad.mp4")},
                       content_type="multipart/form-data").get_json()
    app.extensions["ecodrive_jobs"].wait_idle(10)
    job = client.get(f"/api/jobs/{data['job_id']}").get_json()
    assert job["status"] == "error" and "открыть" in job["error"]


def test_unknown_job(client):
    assert client.get("/api/jobs/nope").status_code == 404


def test_csrf_enabled_by_default(db_path, tmp_path):
    from web import create_app
    app = create_app({"TESTING": True, "DB_PATH": db_path, "UPLOAD_FOLDER": str(tmp_path / "v")},
                     analyzer_factory=lambda: None)
    resp = app.test_client().post("/login", data={"username": "admin", "password": "admin123"})
    assert resp.status_code == 400
