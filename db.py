"""
Работа с базой данных нарушений (SQLite).

Единый модуль, которым пользуются детектор (`script.py`), сайт (`web.py`)
и консольный отчёт (`view_db.py`). Схема таблицы `violations` не меняется:
    id INTEGER PRIMARY KEY AUTOINCREMENT, number TEXT, time TEXT, violation TEXT
Формат поля `time`: "ДД.ММ.ГГГГ | Время: ЧЧ:ММ:СС".
"""

import re
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from typing import Iterator, List, Optional, Tuple

import settings

TIME_FORMAT = "%d.%m.%Y | Время: %H:%M:%S"

_SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    number TEXT NOT NULL,
    time TEXT NOT NULL,
    violation TEXT NOT NULL
)
"""


@dataclass
class ViolationFilter:
    """Параметры поиска нарушений."""
    number: str = ""
    date: str = ""  # ДД.ММ.ГГГГ (или ГГГГ-ММ-ДД из <input type=date>)
    time: str = ""  # ЧЧ:ММ или ЧЧ

    @classmethod
    def from_args(cls, args) -> "ViolationFilter":
        """Создаёт фильтр из request.args (или любого dict-подобного объекта)."""
        return cls(
            number=(args.get("number") or "").strip().upper(),
            date=normalize_date((args.get("date") or "").strip()),
            time=(args.get("time") or "").strip(),
        )

    def as_dict(self) -> dict:
        return {"number": self.number, "date": self.date, "time": self.time}


def normalize_date(value: str) -> str:
    """Переводит дату ГГГГ-ММ-ДД в формат базы ДД.ММ.ГГГГ; остальное возвращает как есть."""
    match = re.fullmatch(r"(\d{4})-(\d{2})-(\d{2})", value)
    if match:
        year, month, day = match.groups()
        return f"{day}.{month}.{year}"
    return value


def normalize_plate(plate: str) -> str:
    """Приводит госномер к единому виду: верхний регистр, без пробелов и лишних символов."""
    return re.sub(r"[^A-ZА-ЯЁ0-9]", "", (plate or "").upper())


@contextmanager
def connect(db_path: Optional[str] = None) -> Iterator[sqlite3.Connection]:
    """Открывает соединение, коммитит при успехе и всегда закрывает его."""
    conn = sqlite3.connect(db_path or settings.DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def init_db(db_path: Optional[str] = None) -> None:
    """Создаёт таблицу нарушений, если её ещё нет (существующие данные не трогаются)."""
    with connect(db_path) as conn:
        conn.execute(_SCHEMA)


def insert_violation(number: str, violation: str, when: Optional[datetime] = None,
                     db_path: Optional[str] = None) -> int:
    """Добавляет запись о нарушении и возвращает её id."""
    time_str = (when or datetime.now()).strftime(TIME_FORMAT)
    with connect(db_path) as conn:
        conn.execute(_SCHEMA)
        cur = conn.execute(
            "INSERT INTO violations (number, time, violation) VALUES (?, ?, ?)",
            (number.strip().upper(), time_str, violation),
        )
        return int(cur.lastrowid)


def _where(flt: ViolationFilter) -> Tuple[str, list]:
    clauses, params = ["1=1"], []
    if flt.number:
        clauses.append("number LIKE ?")
        params.append(f"%{flt.number}%")
    if flt.date:
        clauses.append("time LIKE ?")
        params.append(f"{flt.date}%")
    if flt.time:
        # Совпадает и с новым форматом ("Время: 14:30"), и со старым ("Время видео: 14:30")
        clauses.append("time LIKE ?")
        params.append(f"%: {flt.time}%")
    return " AND ".join(clauses), params


def query_violations(flt: Optional[ViolationFilter] = None, limit: Optional[int] = None,
                     offset: int = 0, db_path: Optional[str] = None) -> List[dict]:
    """Возвращает нарушения по фильтру, новые сверху."""
    flt = flt or ViolationFilter()
    where, params = _where(flt)
    sql = f"SELECT id, number, time, violation FROM violations WHERE {where} ORDER BY id DESC"
    if limit is not None:
        sql += " LIMIT ? OFFSET ?"
        params += [int(limit), int(offset)]
    with connect(db_path) as conn:
        conn.execute(_SCHEMA)
        return [dict(row) for row in conn.execute(sql, params).fetchall()]


def count_violations(flt: Optional[ViolationFilter] = None, db_path: Optional[str] = None) -> int:
    """Количество нарушений по фильтру."""
    where, params = _where(flt or ViolationFilter())
    with connect(db_path) as conn:
        conn.execute(_SCHEMA)
        return int(conn.execute(f"SELECT COUNT(*) FROM violations WHERE {where}", params).fetchone()[0])


def find_latest_by_number(number: str, db_path: Optional[str] = None) -> Optional[dict]:
    """Последнее нарушение для точного госномера или None."""
    number = (number or "").strip().upper()
    if not number:
        return None
    with connect(db_path) as conn:
        conn.execute(_SCHEMA)
        row = conn.execute(
            "SELECT id, number, time, violation FROM violations WHERE number = ? ORDER BY id DESC LIMIT 1",
            (number,),
        ).fetchone()
        return dict(row) if row else None


def stats(db_path: Optional[str] = None) -> dict:
    """Сводная статистика: всего, с распознанным номером, нераспознанных, по дням."""
    with connect(db_path) as conn:
        conn.execute(_SCHEMA)
        total = conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0]
        unknown = conn.execute("SELECT COUNT(*) FROM violations WHERE number = 'UNKNOWN'").fetchone()[0]
        rows = conn.execute(
            "SELECT substr(time, 1, 10) AS day, COUNT(*) AS cnt FROM violations GROUP BY day"
        ).fetchall()

    def sort_key(item):
        try:
            return datetime.strptime(item[0], "%d.%m.%Y")
        except ValueError:
            return datetime.min

    by_day = sorted(((r["day"], r["cnt"]) for r in rows), key=sort_key)
    return {
        "total": int(total),
        "recognized": int(total - unknown),
        "unknown": int(unknown),
        "by_day": [{"day": d, "count": int(c)} for d, c in by_day],
    }
