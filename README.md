# Airbnb MLOps

Курсовой проект ML/DLOps. Данные: Inside Airbnb (Лондон).

## Задача

Регрессия: предсказание цены за ночь (`price`) по характеристикам жилья.

## Данные

Файл `prepared/listings.csv` в бакете `mlops26-course-bucket` (Yandex Object Storage). Читается напрямую из S3 через boto3, скачивать вручную не нужно.

## Файлы

- `01_read_data.ipynb` - чтение CSV из S3
- `01_training.ipynb` - обучение модели и метрики
- `02_pipeline.ipynb` - единый sklearn Pipeline
- `train.py` - скрипт обучения
- `Dockerfile.train` - образ для обучения
- `compose.yaml` - запуск сервиса `train` с общим volume `model_data` для `model.pkl`
- `requirements.txt` - версии библиотек
- `api.py` - FastAPI-приложение
- `Dockerfile.api` - образ для API
- `requirements-api.txt` - зависимости API


## Запуск

Среда: VS Code (Jupyter Extension).

```bash
pip install boto3 pandas numpy scikit-learn
```

Ключи доступа к S3 хранятся локально в файле `secretkeys.py` (он в `.gitignore`):

```python
KEY_ID = "..."
ACCESS_KEY = "..."
```

Ноутбуки запускаются сверху вниз (Restart → Run All).

## Что сделано в `01_training.ipynb`

- разбиение на train / validation / test (60/20/20)
- предобработка: числовые признаки (медиана + StandardScaler), категориальные (OneHotEncoder)
- сравнение моделей (Ridge, KNN, дерево, случайный лес), выбор по MAE на validation
- финальная оценка на test

## Результаты (test)

Лучшая модель: случайный лес (`RandomForestRegressor`).

| MAE | RMSE | R² |
|---|---|---|
| 74.6| 266.7 | 0.524 |

Цена имеет длинный хвост (медиана 174, максимум 23686), поэтому RMSE и R² нестабильны. Основная метрика - MAE.

## Что сделано в `02_pipeline.ipynb`

- предобработка (`ColumnTransformer`) и модель объединены в один `sklearn.pipeline.Pipeline`
- `ColumnTransformer` нужен, потому что числовые и категориальные признаки обрабатываются по-разному
- все обучаемые параметры (медианы, средние, категории) настраиваются только на train
- обученный Pipeline сохраняется в `artifacts/model.pkl` через `pickle`
- загруженный Pipeline даёт предсказания на сырых данных без повторного обучения

## Docker: обучение

Переменные окружения задаются в файле `.env` (образец в `.env.example`):
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`.

```bash
copy .env.example .env
docker compose up --build train
```

Контейнер читает данные из S3, обучает Pipeline, считает метрики и сохраняет `model.pkl` в volume `model_data`, затем завершается с кодом 0.

## Docker: обучение и API

Нужны переменные окружения в файле `.env` (образец в `.env.example`):
`AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`.

```bash
copy .env.example .env
docker compose up --build
```

Сначала сервис `train` читает данные из S3, обучает Pipeline и сохраняет `model.pkl` в volume `model_data`. После успешного завершения запускается сервис `api` на порту 8000.

Пример запроса:

```bash
curl -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d '{"latitude": 51.51, "longitude": -0.12, "accommodates": 2, "bathrooms": 1.0, "bedrooms": 1.0, "beds": 1.0, "minimum_nights": 2.0, "neighbourhood_cleansed": "Westminster", "property_type": "Entire rental unit", "room_type": "Entire home/apt"}'
```

**Через браузер:** откройте http://localhost:8000/docs, выберите `POST /predict`, нажмите **Try it out**, вставьте JSON и нажмите **Execute**:

```json
{
  "latitude": 51.51,
  "longitude": -0.12,
  "accommodates": 2,
  "bathrooms": 1.0,
  "bedrooms": 1.0,
  "beds": 1.0,
  "minimum_nights": 2.0,
  "neighbourhood_cleansed": "Westminster",
  "property_type": "Entire rental unit",
  "room_type": "Entire home/apt"
}
```

Ответ: `{"predicted_price": 698.4}`

Документация API: http://localhost:8000/docs