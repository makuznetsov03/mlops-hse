# mlops-hse

Учебный проект по курсу ML/DLOps: прогноз цены жилья Airbnb в Лондоне.
Данные читаются напрямую из S3, модель обучается и применяется через API.

Источник: `s3://mlops26-course-bucket/prepared/listings.csv`.
Целевая переменная - `price`. Используются характеристики жилья,
расположение, район и тип комнаты.

Предобработка и RandomForestRegressor объединены в sklearn Pipeline.
Разбиение выполняется по времени: март 2026 года - train, июнь - validation,
сентябрь - test. Одно жилье может присутствовать в разных снимках.
Предобработка и модель обучаются только на train. Основная метрика - MAE.

## Основные файлы

- `notebooks/` - обучение, проверка Pipeline и сравнение запусков в MLflow.
- `src/` - сборка модели, скрипт обучения и FastAPI.
- `docker/` - Dockerfile для обучения и API.
- `tests/` - тесты данных, Pipeline и API.
- `.github/workflows/tests.yml` - запуск тестов при push и в PR.
- `streamlit_app.py` - дашборд для сравнения прогнозов.
- `requirements/`, `requirements.txt` - зависимости.
- `compose.yaml`, `request.json`, `.env.example` - запуск, пример запроса и настройки.

## Настройка

Все команды выполняются из корня репозитория. При первом запуске:

```bash
git clone https://github.com/makuznetsov03/mlops-hse.git
cd mlops-hse
cp .env.example .env
```

Заполните в `.env` переменные `AWS_ACCESS_KEY_ID` и `AWS_SECRET_ACCESS_KEY`.
Параметры `AWS_DEFAULT_REGION`, `S3_ENDPOINT_URL`, `S3_BUCKET` и `S3_KEY`
уже указаны в шаблоне. `.env` исключен из Git и Docker-образов.

## Запуск в Docker

Нужен запущенный Docker Engine с Docker Compose, например Docker Desktop.

```bash
docker compose up --build -d --wait
```

Сервис `train` читает S3, обучает Pipeline и сохраняет `model.pkl`
и `metrics.json` в общий том `model-data`. После успешного завершения
обучения запускается `api`. Он загружает модель без повторного обучения
и подключает том только для чтения.

Проверка состояния и метрик:

```bash
docker compose ps -a
docker compose logs train
```

Ожидаемые статусы: `train` - `Exited (0)`, `api` - `healthy`.

## Запрос к API

Документация: http://localhost:8000/docs.

```bash
curl http://localhost:8000/health
curl http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  --data-binary @request.json
```

Пример ответа:

```json
{
  "predicted_price": 328.22334785373306,
  "model_version": "airbnb-rf-v1"
}
```

Остановка:

```bash
docker compose down
```

Том сохраняется после остановки. Для повторного обучения сначала
остановите сервисы, затем повторите команду запуска.

## Локальный запуск

Для локального запуска используется Python 3.12:

```bash
python3.12 -m venv "$HOME/.venvs/mlops-hse"
source "$HOME/.venvs/mlops-hse/bin/activate"
python -m pip install -r requirements.txt
python -m ipykernel install --sys-prefix --name mlops-hse --display-name "Python (mlops-hse)"
jupyter lab
```

Откройте нужный ноутбук, выберите ядро `Python (mlops-hse)`
и выполните все ячейки сверху вниз. Окружение создается вне проекта,
чтобы избежать ограничения `venv` на пути с двоеточием.

Ноутбук `notebooks/02_pipeline.ipynb` сохраняет `model.pkl` в корне проекта.
Ноутбук `notebooks/03_mlflow.ipynb` сравнивает два запуска. MLflow хранит их
метрики и модели локально в `artifacts/mlflow/`.

Отдельный запуск обучения:

```bash
python -m src.train --output-dir artifacts
```

Скрипт сохраняет `artifacts/model.pkl` и `artifacts/metrics.json`.
Данные, модели и окружения в Git не хранятся.

MAE модели на validation составляет около 86,3, на test - 79,2.
У медианного прогноза MAE на test составляет около 145,5.
Подробные результаты находятся в ноутбуках и `metrics.json`.

Запуск тестов без S3 и Docker:

```bash
python -m pytest -q
```

Запуск дашборда:

```bash
python -m streamlit run streamlit_app.py
```

Загрузите два CSV с колонкой `predicted_price` или включите демоданные.
