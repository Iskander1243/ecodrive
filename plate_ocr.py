"""
Распознавание госномеров (OCR).

Движки:
- RapidOCR (PP-OCR, ONNX) — основной: сам находит текст на снимке автомобиля и читает его,
  намного устойчивее к реальным кадрам с регистратора, чем Tesseract;
- Tesseract — запасной (прежний алгоритм: поиск прямоугольника номера по контурам + --psm 7).

Выбор движка: переменная OCR_ENGINE в .env (auto | rapidocr | tesseract).
auto = RapidOCR, если он установлен, иначе Tesseract.

Каждый прочитанный текст проходит проверку формата номера (`plate_score`), поэтому
надписи вроде водяных знаков, рекламы на кузове и т. п. отбрасываются.
"""

import logging
import re
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import List, Optional, Sequence, Tuple

import cv2
import numpy as np
import pytesseract

import settings

logger = logging.getLogger("ecodrive.ocr")

pytesseract.pytesseract.tesseract_cmd = settings.TESSERACT_CMD

# Кириллические буквы, совпадающие по начертанию с латинскими (используются в номерах РК/РФ)
_CYR_TO_LAT = str.maketrans("АВЕКМНОРСТУХ", "ABEKMHOPCTYX")

# Известные форматы номеров (после нормализации): РК, РФ и общий запасной
_PLATE_PATTERNS = [
    re.compile(r"^\d{3}[A-Z]{2,3}\d{2}$"),        # РК: 777ABC02, 123AB01
    re.compile(r"^[A-Z]\d{3}[A-Z]{2,3}$"),        # РК старый: A123ABC
    re.compile(r"^[A-Z]\d{3}[A-Z]{2}\d{2,3}$"),   # РФ: A123BC77, A123BC777
]

PlateCandidate = Tuple[str, float]  # (номер, уверенность 0..1)


def clean_plate_text(text: str) -> str:
    """Приводит распознанный текст к виду номера: верхний регистр, кириллица -> латиница, только A-Z и 0-9."""
    return re.sub(r"[^A-Z0-9]", "", (text or "").upper().translate(_CYR_TO_LAT))


def plate_score(plate: str, confidence: float) -> float:
    """
    Оценка «насколько это похоже на правильно прочитанный номер».
    0 — точно не номер; известный формат получает бонус +1.
    """
    if not 5 <= len(plate) <= 10:
        return 0.0
    digits = sum(ch.isdigit() for ch in plate)
    letters = len(plate) - digits
    if digits < 2 or letters < 1:
        return 0.0
    bonus = 1.0 if any(p.match(plate) for p in _PLATE_PATTERNS) else 0.0
    return float(confidence) + bonus


def best_candidate(candidates: Sequence[PlateCandidate]) -> PlateCandidate:
    """Лучший номер из списка (номер, уверенность); ("", 0) если подходящих нет."""
    best: PlateCandidate = ("", 0.0)
    for text, conf in candidates:
        plate = clean_plate_text(text)
        score = plate_score(plate, conf)
        if score > best[1]:
            best = (plate, score)
    return best


def car_plate_region(frame: np.ndarray, box: Sequence[float]) -> np.ndarray:
    """Нижние 60% рамки автомобиля — там находится номер."""
    x1, y1, x2, y2 = map(int, box)
    bh = y2 - y1
    return frame[max(0, y1 + int(bh * 0.4)):min(frame.shape[0], y2),
                 max(0, x1):min(frame.shape[1], x2)]


class TesseractReader:
    """Прежний алгоритм: прямоугольники с пропорциями номера -> CLAHE -> Otsu -> Tesseract."""

    name = "tesseract"

    def __init__(self):
        self.tess_config = "--psm 7 -c tessedit_char_whitelist=ABCEHKMOPTX0123456789"
        self._clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        self._warned = False

    def read(self, car_roi: np.ndarray) -> List[PlateCandidate]:
        gray = cv2.cvtColor(car_roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        results: List[PlateCandidate] = []
        for c in contours:
            cx, cy, cw, ch = cv2.boundingRect(c)
            if ch < 15 or cw < 40 or not 2.0 <= cw / float(ch) <= 6.0:
                continue
            plate_roi = self._clahe.apply(gray[cy:cy + ch, cx:cx + cw])
            _, binary = cv2.threshold(plate_roi, 0, 255, cv2.THRESH_BINARY | cv2.THRESH_OTSU)
            try:
                text = pytesseract.image_to_string(binary, config=self.tess_config).strip()
            except pytesseract.TesseractNotFoundError:
                if not self._warned:
                    logger.error("Tesseract не найден: %s (укажите TESSERACT_CMD в .env)",
                                 pytesseract.pytesseract.tesseract_cmd)
                    self._warned = True
                break
            if len(clean_plate_text(text)) >= 5:
                results.append((text, 0.5))  # Tesseract в этом режиме не даёт уверенности
                break
        return results


class RapidOcrReader:
    """RapidOCR: детекция текста + распознавание на снимке нижней части автомобиля."""

    name = "rapidocr"
    MIN_WIDTH = 320  # мелкие снимки увеличиваем, иначе символы номера слишком малы

    def __init__(self):
        from rapidocr import RapidOCR  # импорт здесь: пакет необязательный
        self._engine = RapidOCR(params={
            # Без этих настроек снимок увеличивается до 736 px и распознаётся ~1 с вместо ~0.02 с
            "Det.limit_type": "max",
            "Det.limit_side_len": 640,
            "Global.use_cls": False,  # номер не бывает перевёрнут на 180°
            "EngineConfig.onnxruntime.intra_op_num_threads": 4,  # не отнимаем все ядра у YOLO
            "Global.log_level": "error",
        })
        self._lock = threading.Lock()  # один движок на все потоки OCR

    def read(self, car_roi: np.ndarray) -> List[PlateCandidate]:
        h, w = car_roi.shape[:2]
        if w < self.MIN_WIDTH:
            scale = self.MIN_WIDTH / float(w)
            car_roi = cv2.resize(car_roi, (self.MIN_WIDTH, max(1, int(h * scale))), interpolation=cv2.INTER_CUBIC)
        with self._lock:
            result = self._engine(car_roi)
        texts = getattr(result, "txts", None) or ()
        scores = getattr(result, "scores", None) or ()
        candidates = [(t, float(s)) for t, s in zip(texts, scores)]
        # Номер иногда распознаётся двумя кусками ("777", "ABC02") — пробуем и склейку соседних
        candidates += [(texts[i] + texts[i + 1], min(float(scores[i]), float(scores[i + 1])))
                       for i in range(len(texts) - 1)]
        return candidates


def create_reader(engine: Optional[str] = None):
    """Создаёт движок OCR по настройке (auto | rapidocr | tesseract)."""
    engine = (engine or settings.OCR_ENGINE).lower()
    if engine in ("auto", "rapidocr"):
        try:
            reader = RapidOcrReader()
            logger.info("OCR: RapidOCR")
            return reader
        except Exception as e:
            if engine == "rapidocr":
                raise
            logger.warning("RapidOCR недоступен (%s), используется Tesseract", e)
    logger.info("OCR: Tesseract")
    return TesseractReader()


class OcrProcessor:
    """Асинхронное распознавание номеров в пуле потоков."""

    def __init__(self, max_workers: int = 3, engine: Optional[str] = None):
        self.reader = create_reader(engine)
        self.executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="ocr")

    def read_plate(self, frame_orig: np.ndarray, box_orig: Sequence[float]) -> PlateCandidate:
        """Синхронно: лучший номер на снимке автомобиля и его оценка ("", 0) если не найден."""
        car_roi = car_plate_region(frame_orig, box_orig)
        if car_roi.size == 0:
            return "", 0.0
        try:
            return best_candidate(self.reader.read(car_roi))
        except Exception:
            logger.exception("Ошибка OCR")
            return "", 0.0

    def submit(self, frame_orig: np.ndarray, box_orig: Sequence[float]) -> Future:
        return self.executor.submit(self.read_plate, frame_orig.copy(), list(box_orig))

    def shutdown(self):
        self.executor.shutdown(wait=True)
