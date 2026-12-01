"""
Веб-приложение EcoDrive Control (Flask).

Объединяет публичный сайт (бывший app.py) и админ-панель (бывший admin_app.py):
- /                 — главная: загрузка видео, проверка авто по номеру, информация о проекте;
- /upload_video     — загрузка видео и постановка в очередь анализа;
- /api/jobs/<id>    — статус анализа (прогресс, найдено нарушений);
- /check            — проверка госномера;
- /login, /logout   — вход в админ-панель;
- /dashboard        — реестр нарушений: поиск, фильтры, пагинация, статистика;
- /export/<формат>  — выгрузка в Excel, Word, CSV;
- /get_violations, /api/stats — данные в JSON (только для администратора).

Запуск: python app.py (порт 5000) или python admin_app.py (порт 5001).
"""

import csv
import io
import logging
import math
import os
from datetime import datetime
from typing import Callable, Optional
from urllib.parse import urlparse

import openpyxl
from docx import Document
from flask import (Flask, Response, flash, jsonify, redirect, render_template, request,
                   send_file, url_for)
from flask_login import LoginManager, UserMixin, current_user, login_required, login_user, logout_user
from flask_wtf.csrf import CSRFError, CSRFProtect
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename

import db
import settings
from jobs import JobManager

logger = logging.getLogger("ecodrive.web")

PER_PAGE = 25
EXPORT_HEADERS = ["ID", "Гос. номер", "Дата и время фиксации", "Детали нарушения"]


class User(UserMixin):
    def __init__(self, user_id: str):
        self.id = user_id


def _default_analyzer_factory():
    """Создаёт ИИ-контроллер (импорт внутри, чтобы сайт стартовал без загрузки YOLO)."""
    from script import Config, EcoDriveController
    return EcoDriveController(Config())


def allowed_file(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in settings.ALLOWED_VIDEO_EXTENSIONS


def make_upload_name(filename: str) -> str:
    """Безопасное уникальное имя файла (кириллица в имени не теряет расширение)."""
    ext = filename.rsplit('.', 1)[1].lower()
    stem = secure_filename(filename.rsplit('.', 1)[0]) or "video"
    return f"{datetime.now():%Y%m%d_%H%M%S}_{stem[:60]}.{ext}"


def _is_safe_next(target: Optional[str]) -> bool:
    if not target:
        return False
    parsed = urlparse(target)
    return not parsed.netloc and not parsed.scheme and target.startswith('/')


def _wants_json() -> bool:
    return (request.path.startswith('/api/') or request.path in ('/upload_video', '/check', '/get_violations')
            or request.accept_mimetypes.best == 'application/json')


def create_app(test_config: Optional[dict] = None,
               analyzer_factory: Optional[Callable[[], object]] = None) -> Flask:
    """Фабрика приложения. test_config переопределяет настройки (используется в тестах)."""
    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=settings.SECRET_KEY,
        DB_PATH=settings.DB_PATH,
        UPLOAD_FOLDER=settings.VIDEOS_DIR,
        MAX_CONTENT_LENGTH=settings.MAX_UPLOAD_MB * 1024 * 1024,
        ADMIN_USERNAME=settings.ADMIN_USERNAME,
        ADMIN_PASSWORD_HASH=generate_password_hash(settings.ADMIN_PASSWORD),
        SHOW_VIDEO_WINDOW=settings.SHOW_VIDEO_WINDOW,
        WTF_CSRF_TIME_LIMIT=None,
        JSON_AS_ASCII=False,
    )
    if test_config:
        if "ADMIN_PASSWORD" in test_config:
            test_config = dict(test_config)
            test_config["ADMIN_PASSWORD_HASH"] = generate_password_hash(test_config.pop("ADMIN_PASSWORD"))
        app.config.update(test_config)
    app.json.ensure_ascii = False

    os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)
    db.init_db(app.config['DB_PATH'])

    CSRFProtect(app)

    login_manager = LoginManager(app)
    login_manager.login_view = 'login'
    login_manager.login_message = 'Войдите, чтобы открыть панель администратора.'
    login_manager.login_message_category = 'warning'

    @login_manager.user_loader
    def load_user(user_id):
        return User(user_id) if user_id == app.config['ADMIN_USERNAME'] else None

    @login_manager.unauthorized_handler
    def unauthorized():
        if _wants_json():
            return jsonify({'success': False, 'error': 'Требуется вход администратора'}), 401
        flash(login_manager.login_message, login_manager.login_message_category)
        return redirect(url_for('login', next=request.full_path.rstrip('?')))

    jobs = JobManager(analyzer_factory or _default_analyzer_factory,
                      show_window=app.config['SHOW_VIDEO_WINDOW'])
    app.extensions['ecodrive_jobs'] = jobs
    db_path = lambda: app.config['DB_PATH']  # noqa: E731

    @app.context_processor
    def inject_globals():
        return {'current_year': datetime.now().year}

    # ---------------- Публичная часть ----------------

    @app.route('/')
    def index():
        return render_template('index.html', allowed_ext=settings.ALLOWED_VIDEO_EXTENSIONS,
                               max_upload_mb=app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024))

    @app.route('/upload_video', methods=['POST'])
    def upload_video():
        if 'video' not in request.files:
            return jsonify({'success': False, 'error': 'Видеофайл не найден в запросе'}), 400

        file = request.files['video']
        if not file.filename:
            return jsonify({'success': False, 'error': 'Файл не выбран'}), 400
        if not allowed_file(file.filename):
            return jsonify({'success': False, 'error': 'Недопустимый формат файла. Разрешены: '
                            + ', '.join(settings.ALLOWED_VIDEO_EXTENSIONS)}), 400

        filename = make_upload_name(file.filename)
        filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(filepath)
        logger.info("Видео загружено пользователем: %s", filepath)

        job = jobs.submit(file.filename, filepath)
        return jsonify({'success': True, 'job_id': job.id,
                        'message': 'Видео загружено и поставлено в очередь на анализ.'})

    @app.route('/api/jobs/<job_id>')
    def job_status(job_id):
        job = jobs.get(job_id)
        if job is None:
            return jsonify({'success': False, 'error': 'Задача не найдена'}), 404
        return jsonify({'success': True, **job.to_dict()})

    @app.route('/check', methods=['POST'])
    def check_car():
        """Проверка авто по госномеру."""
        data = request.get_json(silent=True) or {}
        number = db.normalize_plate(str(data.get('number', '')))
        if not number or number == 'UNKNOWN':  # UNKNOWN — служебная метка нечитаемого номера
            return jsonify({'found': False})
        try:
            row = db.find_latest_by_number(number, db_path())
        except Exception:
            logger.exception("Ошибка /check")
            return jsonify({'found': False, 'error': 'Ошибка базы данных'}), 500
        if row:
            return jsonify({'found': True, 'number': number, 'time': row['time'], 'violation': row['violation']})
        return jsonify({'found': False, 'number': number})

    # ---------------- Администрирование ----------------

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if current_user.is_authenticated:
            return redirect(url_for('dashboard'))
        if request.method == 'POST':
            username = (request.form.get('username') or '').strip()
            password = request.form.get('password') or ''
            if username == app.config['ADMIN_USERNAME'] and \
                    check_password_hash(app.config['ADMIN_PASSWORD_HASH'], password):
                login_user(User(username), remember=bool(request.form.get('remember')))
                next_url = request.args.get('next')
                return redirect(next_url if _is_safe_next(next_url) else url_for('dashboard'))
            logger.warning("Неудачная попытка входа: %s", username)
            flash('Неверный логин или пароль', 'danger')
        return render_template('login.html')

    @app.route('/logout')
    @login_required
    def logout():
        logout_user()
        flash('Вы вышли из системы', 'info')
        return redirect(url_for('login'))

    @app.route('/admin')
    @app.route('/dashboard')
    @login_required
    def dashboard():
        flt = db.ViolationFilter.from_args(request.args)
        try:
            page = max(1, int(request.args.get('page', 1)))
        except ValueError:
            page = 1
        total = db.count_violations(flt, db_path())
        pages = max(1, math.ceil(total / PER_PAGE))
        page = min(page, pages)
        violations = db.query_violations(flt, limit=PER_PAGE, offset=(page - 1) * PER_PAGE, db_path=db_path())
        return render_template(
            'dashboard.html',
            violations=violations,
            stats=db.stats(db_path()),
            total=total, page=page, pages=pages,
            filters=flt.as_dict(),
            search_number=flt.number, search_date=flt.date, search_time=flt.time,
        )

    @app.route('/api/stats')
    @login_required
    def api_stats():
        return jsonify(db.stats(db_path()))

    @app.route('/get_violations')
    @login_required
    def get_violations():
        """Список всех нарушений в JSON (раньше был открыт всем — теперь только для администратора)."""
        rows = db.query_violations(db.ViolationFilter.from_args(request.args), db_path=db_path())
        return jsonify([{'number': r['number'], 'time': r['time'], 'violation': r['violation']} for r in rows])

    def _export_rows():
        return db.query_violations(db.ViolationFilter.from_args(request.args), db_path=db_path())

    @app.route('/export/excel')
    @login_required
    def export_excel():
        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "Нарушения"
        ws.append(EXPORT_HEADERS)
        for cell in ws[1]:
            cell.font = openpyxl.styles.Font(bold=True)
        for item in _export_rows():
            ws.append([item['id'], item['number'], item['time'], item['violation']])
        for col in ws.columns:
            max_len = max(len(str(cell.value or '')) for cell in col)
            ws.column_dimensions[openpyxl.utils.get_column_letter(col[0].column)].width = max(max_len + 3, 12)
        ws.freeze_panes = "A2"

        buffer = io.BytesIO()
        wb.save(buffer)
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name="ecodrive_violations.xlsx",
                         mimetype="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet")

    @app.route('/export/word')
    @login_required
    def export_word():
        rows = _export_rows()
        doc = Document()
        doc.add_heading('ОТЧЕТ: Реестр зафиксированных эко-нарушений', level=1)
        doc.add_paragraph(f"Дата формирования: {datetime.now():%d.%m.%Y %H:%M}. Записей: {len(rows)}.")

        table = doc.add_table(rows=1, cols=4)
        table.style = 'Table Grid'
        for cell, title in zip(table.rows[0].cells, ['ID', 'Гос. номер', 'Дата и время', 'Нарушение']):
            cell.text = title
        for item in rows:
            cells = table.add_row().cells
            cells[0].text = str(item['id'])
            cells[1].text = item['number']
            cells[2].text = item['time']
            cells[3].text = item['violation']

        buffer = io.BytesIO()
        doc.save(buffer)
        buffer.seek(0)
        return send_file(buffer, as_attachment=True, download_name="ecodrive_violations.docx",
                         mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document")

    @app.route('/export/csv')
    @login_required
    def export_csv():
        output = io.StringIO()
        writer = csv.writer(output, delimiter=';')
        writer.writerow(['ID', 'Госномер', 'Дата и время', 'Детали нарушения'])
        for item in _export_rows():
            writer.writerow([item['id'], item['number'], item['time'], item['violation']])
        # BOM (utf-8-sig), чтобы Excel правильно открывал кириллицу в CSV
        return Response('﻿' + output.getvalue(), mimetype="text/csv; charset=utf-8",
                        headers={"Content-Disposition": "attachment;filename=ecodrive_violations.csv"})

    # ---------------- Ошибки ----------------

    def _error(code: int, title: str, message: str):
        if _wants_json():
            return jsonify({'success': False, 'error': message}), code
        return render_template('error.html', code=code, title=title, message=message), code

    @app.errorhandler(404)
    def not_found(_e):
        return _error(404, 'Страница не найдена', 'Такой страницы нет. Проверьте адрес или вернитесь на главную.')

    @app.errorhandler(413)
    def too_large(_e):
        mb = app.config['MAX_CONTENT_LENGTH'] // (1024 * 1024)
        return _error(413, 'Файл слишком большой', f'Максимальный размер видео — {mb} МБ.')

    @app.errorhandler(CSRFError)
    def csrf_error(_e):
        return _error(400, 'Сессия устарела', 'Обновите страницу и повторите действие.')

    @app.errorhandler(500)
    def server_error(_e):
        logger.exception("Внутренняя ошибка сервера")
        return _error(500, 'Ошибка сервера', 'Что-то пошло не так. Попробуйте ещё раз позже.')

    return app


def run(port: int) -> None:
    """Запускает сервер разработки на указанном порту."""
    settings.setup_logging()
    app = create_app()
    logger.info("EcoDrive запущен: http://127.0.0.1:%s  (админка: http://127.0.0.1:%s/dashboard)", port, port)
    # use_reloader=False: иначе модель YOLO и очередь задач создавались бы в двух процессах
    app.run(host=settings.WEB_HOST, port=port, debug=settings.FLASK_DEBUG, use_reloader=False, threaded=True)
