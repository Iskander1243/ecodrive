"""
Консольный отчёт по базе нарушений.

Запуск: python view_db.py  ->  создаёт violations_report.txt
(файл удобно открыть двойным кликом в левой панели PyCharm).
"""

import os
import sys
from datetime import datetime

import db
import settings

REPORT_FILENAME = os.path.join(str(settings.BASE_DIR), 'violations_report.txt')


def build_report(rows) -> str:
    """Формирует текст отчёта по списку нарушений (новые записи внизу, как раньше)."""
    lines = [
        "=========================================================================",
        "                     ОТЧЕТ: БАЗА ДАННЫХ НАРУШЕНИЙ",
        f"                     Дата генерации: {datetime.now().strftime('%d.%m.%Y %H:%M:%S')}",
        "=========================================================================",
        "",
    ]
    if not rows:
        lines.append("В базе пока нет ни одной записи о нарушениях.")
    else:
        lines.append(f"{'ID':<5} | {'Госномер':<15} | {'Время фиксации':<28} | {'Описание нарушения'}")
        lines.append("-" * 80)
        for row in sorted(rows, key=lambda r: r['id']):
            lines.append(f"{row['id']!s:<5} | {row['number']!s:<15} | {row['time']!s:<28} | {row['violation']}")
    return "\n".join(lines) + "\n"


def main(db_path: str = settings.DB_PATH, report_path: str = REPORT_FILENAME) -> int:
    if not os.path.exists(db_path):
        print(f"[Внимание] Файл базы данных '{db_path}' еще не найден.")
        return 1
    try:
        rows = db.query_violations(db_path=db_path)
    except Exception as e:
        print(f"Ошибка при чтении базы данных: {e}")
        return 1

    with open(report_path, 'w', encoding='utf-8') as f:
        f.write(build_report(rows))

    print(f"[Успех] Отчет сохранен в файл: {report_path} (записей: {len(rows)})")
    print("Откройте этот файл в левой панели PyCharm двойным кликом.")
    return 0


if __name__ == '__main__':
    sys.exit(main())
