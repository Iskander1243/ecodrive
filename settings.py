"""
Единая конфигурация проекта EcoDrive.

Значения читаются из переменных окружения и файла `.env` (см. `.env.example`).
Если переменная не задана, используется значение по умолчанию, совпадающее
с прежним поведением проекта, поэтому без `.env` всё работает как раньше.
"""

import logging
import os
import secrets
from pathlib import Path

try:
    from dotenv import load_dotenv
except ImportError:  # python-dotenv не установлен: работаем только с переменными окружения
    load_dotenv = None

BASE_DIR = Path(__file__).resolve().parent

if load_dotenv is not None:
    load_dotenv(BASE_DIR / ".env")


def _path(name: str, default: str) -> str:
    """Возвращает путь из окружения; относительные пути считаются от папки проекта."""
    value = Path(os.getenv(name, default))
    if not value.is_absolute():
        value = BASE_DIR / value
    return str(value)


# --- Данные ---
DB_PATH = _path("ECODRIVE_DB_PATH", "database.db")
VIDEOS_DIR = _path("ECODRIVE_VIDEOS_DIR", "videos")
YOLO_WEIGHTS = _path("ECODRIVE_YOLO_WEIGHTS", "yolov8s.pt")
TESSERACT_CMD = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
# Движок распознавания номеров: auto (RapidOCR, если установлен, иначе Tesseract) | rapidocr | tesseract
OCR_ENGINE = os.getenv("OCR_ENGINE", "auto")

# --- Веб-приложение ---
_log = logging.getLogger(__name__)

# Секретный ключ не хранится в коде: если SECRET_KEY не задан в .env,
# генерируется случайный ключ на время работы процесса (сессии сбросятся после перезапуска).
SECRET_KEY = os.getenv("SECRET_KEY") or secrets.token_hex(32)
if not os.getenv("SECRET_KEY"):
    _log.warning("SECRET_KEY не задан в .env — используется временный случайный ключ.")

ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "admin")
# Пароль по умолчанию оставлен для локального запуска; для реального использования задайте свой в .env.
DEFAULT_ADMIN_PASSWORD = "admin123"
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", DEFAULT_ADMIN_PASSWORD)
if ADMIN_PASSWORD == DEFAULT_ADMIN_PASSWORD:
    _log.warning("Используется пароль админки по умолчанию — смените ADMIN_PASSWORD в .env.")

MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "1024"))
# По умолчанию сервер доступен только с этого компьютера и без режима отладки
# (отладчик Werkzeug в сети позволяет выполнять код). Прежние значения можно вернуть в .env.
WEB_HOST = os.getenv("WEB_HOST", "127.0.0.1")
FLASK_DEBUG = os.getenv("FLASK_DEBUG", "0") == "1"
# Показывать окно OpenCV при анализе видео, загруженного через сайт
SHOW_VIDEO_WINDOW = os.getenv("SHOW_VIDEO_WINDOW", "0") == "1"

ALLOWED_VIDEO_EXTENSIONS = ("mp4", "avi", "mov", "mkv", "webm")
VIOLATION_DESCRIPTION = "Превышение нормы токсичности выхлопа (Зафиксирован дым)"


def setup_logging(level: int = logging.INFO) -> None:
    """Настраивает единый формат логов для всех модулей."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
