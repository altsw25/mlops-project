# MLOps Project

Предсказание цены аренды (Airbnb, Лондон). Задача: регрессия, цель `price`.

## Данные
CSV читается из S3 (Yandex Object Storage) через boto3. Из обучения удалены
`listing_id`, `snapshot_date` и объявления с ценой выше 99-го перцентиля.

## Структура
    notebooks/01_training.ipynb   обучение и метрики
    notebooks/02_pipeline.ipynb   sklearn Pipeline и model.pkl
    src/data.py                   чтение из S3
    src/train.py                  обучение (для Docker)
    api/main.py                   FastAPI, POST /predict
    Dockerfile.train, Dockerfile.api, compose.yaml

## Настройка S3
Ключи в Git не хранятся. Создайте файл `.env` в корне:

    S3_ENDPOINT_URL=https://storage.yandexcloud.net
    S3_REGION=ru-central1
    S3_BUCKET=<bucket>
    S3_KEY=<key>
    S3_ACCESS_KEY_ID=<key id>
    S3_SECRET_ACCESS_KEY=<secret>

## Запуск в Docker
    docker compose up --build

Сначала сервис `train` обучает модель и сохраняет `model.pkl` в общий volume,
затем стартует `api` на порту 8000. Документация: http://localhost:8000/docs

## Пример запроса
    curl -X POST http://localhost:8000/predict \
      -H "Content-Type: application/json" \
      -d '{"latitude": 51.5121, "longitude": -0.15483, "accommodates": 5, "bathrooms": 2.0, "bedrooms": 2.0, "beds": 2.0, "minimum_nights": 2.0, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'

Ответ: `{"predicted_price": 559.13}`

## Ноутбуки
    python3 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python -m jupyterlab

## ДЗ2

### MLflow
Ноутбук `notebooks/03_mlflow.ipynb`: три запуска RandomForest с разными
гиперпараметрами, логирование параметров, метрик (MAE, RMSE, R²) и Pipeline,
сравнение через `mlflow.search_runs()`. Эксперименты хранятся локально
(`mlflow.db`, `mlruns/`, в Git не попадают).

Результат: `rf_large` (300 деревьев) и `rf_medium` (200, глубина 20) почти равны
(MAE около 63.8, R² около 0.596), `rf_small` (50 деревьев, глубина 8) хуже
(MAE 64.3, R² 0.578).

### Тесты
    pip install -r requirements.txt pytest httpx
    pytest

Тесты не требуют S3, Docker и полного обучения: данные синтетические, S3 замокан.

### CI
`.github/workflows/tests.yml` запускает `pytest` при push и pull_request.

### Streamlit
    pip install -r requirements-app.txt
    streamlit run app.py

Загрузите CSV с колонкой `prediction` (базовая и новая выборки) или включите
примеры из `sample_data/`. Приложение показывает число объектов, статистики,
гистограмму, boxplot и сравнение выборок (тест Колмогорова-Смирнова).
