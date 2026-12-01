"""
EcoDrive Control — сайт (главная страница, загрузка видео, проверка номера, админка).

Запуск: python app.py  ->  http://127.0.0.1:5000
Всё приложение находится в web.py; этот файл — точка входа.
"""

from web import create_app, run

if __name__ == '__main__':
    run(port=5000)
else:
    # Для WSGI-серверов (waitress, gunicorn): app:app
    app = create_app()
