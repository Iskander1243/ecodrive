"""
EcoDrive Control System
Автоматическая детекция дымящих автомобилей и распознавание госномеров (LPR).

Особенности:
- YOLOv8 + ByteTrack для надежного трекинга транспортных средств.
- Динамическая ROI-маска для выхлопной зоны.
- Гибридная детекция дыма: MOG2 (движение) + HSV (цвет дыма) + Морфология.
- Асинхронный OCR (RapidOCR, запасной — Tesseract): несколько снимков каждой машины,
  выбирается лучший номер по уверенности и формату.
- Многопоточный SQLite-логгер для интеграции с веб-сайтом (database.db).
- Автоматический поиск видеофайлов в папке 'videos'.

Запуск из консоли: python script.py  (обрабатывает все видео из папки videos).
"""

import logging
import os
import queue
import threading
import time
from concurrent.futures import Future
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

import db
import settings
from plate_ocr import OcrProcessor, clean_plate_text  # noqa: F401 (clean_plate_text — для обратной совместимости)

logger = logging.getLogger("ecodrive.detector")

VIDEO_EXTENSIONS = tuple(f".{ext}" for ext in settings.ALLOWED_VIDEO_EXTENSIONS)

# Колбэк прогресса: (обработано_кадров, всего_кадров)
ProgressCallback = Callable[[int, int], None]


# ==========================================
# 1. КОНФИГУРАЦИЯ И СТРУКТУРЫ ДАННЫХ
# ==========================================

@dataclass
class Config:
    target_fps: int = 15  # Искусственное ограничение FPS для обработки
    det_width: int = 960  # Ширина кадра для расчета MOG2 (для скорости)
    yolo_imgsz: int = 960  # Внутренний размер YOLO

    target_classes: List[int] = field(default_factory=lambda: [2, 5, 7])  # car, bus, truck (COCO)
    conf_threshold: float = 0.35
    iou_threshold: float = 0.45
    track_timeout: float = 5.0  # Сек до удаления потерянного ID из памяти

    smoke_duration_threshold: float = 2.0  # Сек непрерывного дымления для триггера OCR
    smoke_area_ratio: float = 0.05  # Минимальная доля дыма в ROI (5%)

    ocr_engine: str = settings.OCR_ENGINE  # auto | rapidocr | tesseract
    ocr_max_attempts: int = 5  # Сколько снимков одной машины распознавать
    ocr_interval: float = 0.5  # Сек между снимками одной машины
    ocr_good_score: float = 1.85  # Номер известного формата с уверенностью >= 85% — дальше не ищем
    hsv_lower: Tuple[int, int, int] = (0, 0, 35)  # Нижняя граница серого/сизого дыма
    hsv_upper: Tuple[int, int, int] = (180, 85, 235)  # Верхняя граница серого/сизого дыма

    yolo_weights: str = settings.YOLO_WEIGHTS
    db_path: str = settings.DB_PATH  # Общая база данных с веб-приложением
    videos_dir: str = settings.VIDEOS_DIR  # Папка с видеофайлами


@dataclass
class TrackState:
    """Хранит состояние конкретного автомобиля на видео"""
    track_id: int
    last_seen_time: float
    smoke_start_time: Optional[float] = None
    ocr_triggered: bool = False


@dataclass
class PlateReading:
    """Сбор результатов OCR по одной машине-нарушителю (одна запись в БД на машину)."""
    track_id: int
    attempts: int = 0
    pending: int = 0
    last_attempt_time: float = -1e9
    best_plate: str = ""
    best_score: float = 0.0
    finalized: bool = False


@dataclass
class PendingOcr:
    """Контекст асинхронной задачи распознавания номера"""
    future: Future
    video_name: str
    timestamp: float
    track_id: int


# ==========================================
# 2. АСИНХРОННЫЙ БАЗОВЫЙ ЛОГГЕР (SQLite)
# ==========================================

class DatabaseLogger:
    """Пишет нарушения в SQLite в отдельном потоке, чтобы не тормозить обработку видео."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        self.queue: "queue.Queue[Tuple[str, str]]" = queue.Queue()
        self.is_running = True
        db.init_db(self.db_path)  # таблица создаётся до запуска потока записи
        self.thread = threading.Thread(target=self._worker, daemon=True, name="db-logger")
        self.thread.start()

    def _worker(self):
        while self.is_running or not self.queue.empty():
            try:
                number, violation_desc = self.queue.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                db.insert_violation(number, violation_desc, db_path=self.db_path)
            except Exception:
                logger.exception("Ошибка записи в БД")
            finally:
                self.queue.task_done()

    def log(self, plate: str, violation_desc: str):
        self.queue.put((plate.strip().upper(), violation_desc))

    def flush(self):
        """Ждёт, пока все записи из очереди попадут в базу."""
        self.queue.join()

    def stop(self):
        self.is_running = False
        if self.thread.is_alive():
            self.thread.join()


# ==========================================
# 3. ПОДСИСТЕМА ДЕТЕКЦИИ ВЫХЛОПА
# ==========================================

class SmokeDetector:
    def __init__(self, config: Config):
        self.config = config
        self.bg_subtractor = None
        self.fg_mask: Optional[np.ndarray] = None
        self.reset()

    def reset(self):
        """Сбрасывает модель фона (нужно между разными видео)."""
        self.bg_subtractor = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=25, detectShadows=False
        )
        self.fg_mask = None

    def update_background(self, frame_det: np.ndarray):
        """Обновляем модель фона на уменьшенном кадре для экономии ресурсов"""
        self.fg_mask = self.bg_subtractor.apply(frame_det)

    @staticmethod
    def get_exhaust_roi(frame_shape: Tuple[int, ...], box: List[float]) -> Tuple[int, int, int, int]:
        """Возвращает расширенную зону строго позади и ниже кузова."""
        height, width = frame_shape[:2]
        x1, y1, x2, y2 = map(int, box)
        bw, bh = x2 - x1, y2 - y1

        rx1 = max(0, x1 - int(0.25 * bw))
        rx2 = min(width, x2 + int(0.25 * bw))
        ry1 = max(0, y1 + int(0.60 * bh))
        ry2 = min(height, y2 + int(0.30 * bh))

        return rx1, ry1, rx2, ry2

    def detect(self, frame_det: np.ndarray, box_det: List[float]) -> bool:
        if self.fg_mask is None:
            return False

        rx1, ry1, rx2, ry2 = self.get_exhaust_roi(frame_det.shape, box_det)

        if rx2 <= rx1 or ry2 <= ry1:
            return False

        roi_bgr = frame_det[ry1:ry2, rx1:rx2]
        roi_moving = self.fg_mask[ry1:ry2, rx1:rx2]

        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        smoke_color_mask = cv2.inRange(hsv, self.config.hsv_lower, self.config.hsv_upper)

        candidate_mask = cv2.bitwise_and(smoke_color_mask, roi_moving)

        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_OPEN, _KERNEL_OPEN)
        candidate_mask = cv2.morphologyEx(candidate_mask, cv2.MORPH_CLOSE, _KERNEL_CLOSE)

        smoke_pixels = cv2.countNonZero(candidate_mask)
        total_pixels = candidate_mask.size + 1  # +1 защищает от деления на ноль
        smoke_ratio = smoke_pixels / total_pixels

        return smoke_ratio >= self.config.smoke_area_ratio


# Ядра морфологии создаются один раз, а не на каждый кадр
_KERNEL_OPEN = np.ones((3, 3), np.uint8)
_KERNEL_CLOSE = np.ones((7, 7), np.uint8)


# ==========================================
# 4. ПОДСИСТЕМА OCR — см. plate_ocr.py (RapidOCR / Tesseract)
# ==========================================

# ==========================================
# 5. ГЛАВНЫЙ КОНТРОЛЛЕР ПАЙПЛАЙНА
# ==========================================

class EcoDriveController:
    def __init__(self, config: Config):
        self.config = config
        if not os.path.isfile(self.config.yolo_weights):
            logger.warning("Файл весов %s не найден — ultralytics попробует скачать его.",
                           self.config.yolo_weights)
        logger.info("Загрузка модели YOLOv8 (%s)...", self.config.yolo_weights)
        self.model = YOLO(self.config.yolo_weights)

        self.smoke_detector = SmokeDetector(self.config)
        self.ocr = OcrProcessor(engine=self.config.ocr_engine)
        self.logger = DatabaseLogger(self.config.db_path)

        self.active_tracks: Dict[int, TrackState] = {}
        self.pending_ocrs: List[PendingOcr] = []
        self.readings: Dict[int, PlateReading] = {}
        # Контроллер может вызываться из нескольких потоков сайта: видео обрабатываются по очереди
        self._lock = threading.Lock()

    def _cleanup_tracks(self, current_time: float):
        stale_ids = [
            tid for tid, state in self.active_tracks.items()
            if (current_time - state.last_seen_time) > self.config.track_timeout
        ]
        for tid in stale_ids:
            del self.active_tracks[tid]

    def _process_completed_ocrs(self) -> int:
        """Собирает результаты завершившихся OCR-задач и записывает готовые нарушения. Возвращает их число."""
        remaining = []
        for pending in self.pending_ocrs:
            if not pending.future.done():
                remaining.append(pending)
                continue
            reading = self.readings.get(pending.track_id)
            try:
                plate, score = pending.future.result()
            except Exception:
                logger.exception("Ошибка OCR")
                plate, score = "", 0.0
            if reading is not None:
                reading.pending -= 1
                if plate and score > reading.best_score:
                    reading.best_plate, reading.best_score = plate, score
                    logger.info("ID %s: прочитан номер %s (оценка %.2f)", pending.track_id, plate, score)
        self.pending_ocrs = remaining
        return self._finalize_readings()

    def _reading_complete(self, reading: PlateReading, force: bool) -> bool:
        if reading.pending > 0:
            return False
        return (force
                or reading.attempts >= self.config.ocr_max_attempts
                or reading.best_score >= self.config.ocr_good_score
                or reading.track_id not in self.active_tracks)

    def _finalize_readings(self, force: bool = False) -> int:
        """Записывает в БД нарушения, по которым OCR закончен. force=True — в конце видео."""
        logged = 0
        for track_id, reading in list(self.readings.items()):
            if reading.finalized or not self._reading_complete(reading, force):
                continue
            reading.finalized = True
            violation_desc = settings.VIOLATION_DESCRIPTION
            if reading.best_plate:
                self.logger.log(reading.best_plate, violation_desc)
                logger.warning("Нарушение записано в БД! ID: %s, Номер: %s", track_id, reading.best_plate)
            else:
                self.logger.log("UNKNOWN", violation_desc)
                logger.warning("Дым зафиксирован (номер нечитаем). ID: %s", track_id)
            logged += 1
        return logged

    def _wait_pending_ocrs(self) -> int:
        """Дожидается всех OCR-задач, записывает все нарушения в БД и очищает состояние."""
        logged = 0
        while self.pending_ocrs:
            logged += self._process_completed_ocrs()
            if self.pending_ocrs:
                time.sleep(0.2)
        logged += self._finalize_readings(force=True)
        self.readings.clear()
        self.logger.flush()
        return logged

    def _submit_ocr(self, reading: PlateReading, frame_orig: np.ndarray, box_orig, timestamp: float,
                    video_name: str):
        future = self.ocr.submit(frame_orig, box_orig)
        self.pending_ocrs.append(PendingOcr(future, video_name, timestamp, reading.track_id))
        reading.attempts += 1
        reading.pending += 1
        reading.last_attempt_time = timestamp

    def _reset_for_new_video(self):
        """Сбрасывает трекер, фон и треки, чтобы данные прошлого видео не влияли на новое."""
        self.active_tracks.clear()
        self.readings.clear()
        self.smoke_detector.reset()
        predictor = getattr(self.model, "predictor", None)
        for tracker in getattr(predictor, "trackers", None) or []:
            try:
                tracker.reset()
            except Exception:
                logger.debug("Не удалось сбросить трекер", exc_info=True)

    def process_video(self, video_path: str, show: bool = True,
                      progress: Optional[ProgressCallback] = None,
                      stop_event: Optional[threading.Event] = None) -> int:
        """
        Анализирует одно видео и записывает нарушения в базу.

        :param video_path: путь к видеофайлу.
        :param show: показывать окно OpenCV с разметкой (клавиша 'q' — выход).
        :param progress: колбэк (обработано_кадров, всего_кадров).
        :param stop_event: событие для досрочной остановки.
        :return: количество зафиксированных нарушений.
        :raises FileNotFoundError, ValueError: если видео нельзя открыть или прочитать.
        """
        with self._lock:
            return self._process_video(video_path, show, progress, stop_event)

    def _process_video(self, video_path: str, show: bool,
                       progress: Optional[ProgressCallback],
                       stop_event: Optional[threading.Event]) -> int:
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Видео не найдено: {video_path}")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Не удалось открыть видео: {os.path.basename(video_path)}")

        violations = 0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        video_basename = os.path.basename(video_path)
        try:
            original_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
            frame_skip_step = max(1, int(original_fps / self.config.target_fps))
            logger.info("Старт анализа файла: %s. Шаг кадров: %s.", video_basename, frame_skip_step)

            self._reset_for_new_video()
            if show:
                logger.info("Нажмите клавишу 'q' в окне видеопроигрывателя для выхода.")

            frame_idx = 0
            processed_any = False
            window_name = f"EcoDrive - {video_basename}"
            while True:
                ret, frame_orig = cap.read()
                if not ret:
                    break
                processed_any = True

                if stop_event is not None and stop_event.is_set():
                    logger.info("Анализ остановлен.")
                    break

                if frame_idx % frame_skip_step != 0:
                    frame_idx += 1
                    continue

                if progress and total_frames:
                    progress(frame_idx, total_frames)

                timestamp = frame_idx / original_fps

                scale = self.config.det_width / frame_orig.shape[1]
                det_height = int(frame_orig.shape[0] * scale)
                frame_det = cv2.resize(frame_orig, (self.config.det_width, det_height))

                self.smoke_detector.update_background(frame_det)

                results = self.model.track(
                    frame_orig,
                    persist=True,
                    tracker="bytetrack.yaml",
                    classes=self.config.target_classes,
                    conf=self.config.conf_threshold,
                    iou=self.config.iou_threshold,
                    imgsz=self.config.yolo_imgsz,
                    verbose=False
                )

                # Визуализация работы в окне OpenCV
                if show:
                    annotated_frame = results[0].plot()
                    cv2.imshow(window_name, annotated_frame)
                    if cv2.waitKey(1) & 0xFF == ord('q'):
                        logger.info("Остановлено пользователем.")
                        break

                if results[0].boxes and results[0].boxes.id is not None:
                    boxes_orig = results[0].boxes.xyxy.cpu().numpy()
                    track_ids = results[0].boxes.id.int().cpu().tolist()

                    for box_orig, track_id in zip(boxes_orig, track_ids):
                        box_det = [
                            box_orig[0] * scale, box_orig[1] * scale,
                            box_orig[2] * scale, box_orig[3] * scale
                        ]
                        self._process_single_track(track_id, box_det, box_orig, frame_det, frame_orig,
                                                   timestamp, video_basename)

                self._cleanup_tracks(timestamp)
                violations += self._process_completed_ocrs()
                frame_idx += 1

            if not processed_any:
                raise ValueError(f"Не удалось прочитать видеофайл '{video_basename}'.")
        finally:
            cap.release()
            if show:
                cv2.destroyAllWindows()
            violations += self._wait_pending_ocrs()

        if progress:
            progress(total_frames, total_frames)
        logger.info("Файл %s обработан, нарушений: %s", video_basename, violations)
        return violations

    def _process_single_track(self, track_id: int, box_det: List[float], box_orig: List[float],
                              frame_det: np.ndarray, frame_orig: np.ndarray,
                              timestamp: float, video_name: str):
        if track_id not in self.active_tracks:
            self.active_tracks[track_id] = TrackState(track_id=track_id, last_seen_time=timestamp)

        state = self.active_tracks[track_id]
        state.last_seen_time = timestamp

        is_smoking = self.smoke_detector.detect(frame_det, box_det)

        if is_smoking:
            if state.smoke_start_time is None:
                state.smoke_start_time = timestamp

            duration = timestamp - state.smoke_start_time
            if duration >= self.config.smoke_duration_threshold and not state.ocr_triggered:
                state.ocr_triggered = True
                reading = self.readings.setdefault(track_id, PlateReading(track_id))
                self._submit_ocr(reading, frame_orig, box_orig, timestamp, video_name)
                return
        else:
            state.smoke_start_time = None

        # Нарушитель уже зафиксирован: пока машина в кадре, делаем ещё снимки номера
        reading = self.readings.get(track_id)
        if (reading is not None and not reading.finalized
                and reading.attempts < self.config.ocr_max_attempts
                and reading.best_score < self.config.ocr_good_score
                and timestamp - reading.last_attempt_time >= self.config.ocr_interval):
            self._submit_ocr(reading, frame_orig, box_orig, timestamp, video_name)

    def stop(self):
        logger.info("Ожидание завершения фоновых OCR задач...")
        self._wait_pending_ocrs()
        self.ocr.shutdown()
        self.logger.stop()
        logger.info("Все результаты сохранены в базу данных: %s", self.config.db_path)


def find_videos(folder: str) -> List[str]:
    """Список видеофайлов в папке (отсортирован по имени)."""
    if not os.path.isdir(folder):
        return []
    return [
        os.path.join(folder, f) for f in sorted(os.listdir(folder))
        if f.lower().endswith(VIDEO_EXTENSIONS)
    ]


# ==========================================
# Точка входа (Entry Point)
# ==========================================
def main() -> None:
    settings.setup_logging()
    cfg = Config(
        target_fps=15,
        smoke_duration_threshold=2.0
    )

    videos_folder = cfg.videos_dir
    if not os.path.exists(videos_folder):
        os.makedirs(videos_folder)
        logger.info("Папка '%s' создана. Поместите туда видеофайлы.", videos_folder)

    video_files = find_videos(videos_folder)
    if not video_files:
        logger.warning("В папке '%s' не найдено видеофайлов!", videos_folder)
        logger.info("Перекиньте видео (например, test.mp4) в папку videos и запустите скрипт заново.")
        return

    controller = EcoDriveController(cfg)
    try:
        for video_path in video_files:
            logger.info("Обработка файла: %s", video_path)
            try:
                controller.process_video(video_path, show=True)
            except (FileNotFoundError, ValueError) as e:
                logger.error("%s", e)
    except KeyboardInterrupt:
        logger.info("Прервано пользователем (Ctrl+C)...")
    finally:
        controller.stop()
        logger.info("Работа скрипта успешно завершена.")


if __name__ == "__main__":
    main()
