# MLOps Project

Курсовой проект ML/DLOps: предсказание цены аренды (Airbnb, Лондон).

## Данные
CSV читается из S3 (Yandex Object Storage) через boto3. Задача: регрессия, цель `price`.
Из обучения удалены `listing_id`, `snapshot_date` и объявления с ценой выше 99-го перцентиля.

## Настройка S3
Ключи в Git не хранятся. Создайте файл `.env` в корне:

    S3_ENDPOINT_URL=https://storage.yandexcloud.net
    S3_REGION=ru-central1
    S3_BUCKET=<bucket>
    S3_KEY=<key>
    S3_ACCESS_KEY_ID=<key id>
    S3_SECRET_ACCESS_KEY=<secret>

## Запуск
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m jupyterlab

Откройте `notebooks/01_training.ipynb` и выполните все ячейки.
