"""
EcoDrive Control — админ-панель (реестр нарушений, фильтры, выгрузка).

Запуск: python admin_app.py  ->  http://127.0.0.1:5001/dashboard  (по умолчанию admin / admin123)
Это то же приложение, что и app.py (см. web.py), запущенное на порту 5001,
поэтому старый адрес админки продолжает работать.
"""

from web import create_app, run

if __name__ == '__main__':
    run(port=5001)
else:
    app = create_app()
