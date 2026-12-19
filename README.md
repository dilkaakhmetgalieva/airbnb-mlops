# Airbnb MLOps

Курсовой проект ML/DLOps. Данные: Inside Airbnb (Лондон).

## Задача

Регрессия: предсказание цены за ночь (`price`) по характеристикам жилья.

## Данные

Файл `prepared/listings.csv` в бакете `mlops26-course-bucket` (Yandex Object Storage). Читается напрямую из S3 через boto3, скачивать вручную не нужно.

Датасет содержит 20151 строку и 13 столбцов. Данные представлены тремя снимками за март, июнь и сентябрь 2026 года.

## Файлы

- `01_read_data.ipynb` - чтение CSV из S3
- `01_training.ipynb` - обучение модели и метрики
- `02_pipeline.ipynb` - единый sklearn Pipeline
- `train.py` - скрипт обучения
- `Dockerfile.train` - образ для обучения
- `compose.yaml` - запуск сервисов `train` и `api` с общим volume `model_data` для `model.pkl`
- `requirements.txt` - версии библиотек
- `api.py` - FastAPI-приложение
- `Dockerfile.api` - образ для API
- `requirements-api.txt` - зависимости API
- `03_mlflow.ipynb` - логирование и сравнение экспериментов
- `requirements-mlflow.txt` - зависимости для MLflow
- `tests/` - тесты чтения данных, Pipeline и API
- `pytest.ini` - настройки pytest
- `requirements-dev.txt` - зависимости для тестирования
- `.github/workflows/tests.yml` - автоматический запуск тестов через GitHub Actions
- `make_predictions.py` - подготовка предсказаний для Streamlit
- `predictions/` - CSV-файлы с предсказаниями модели
- `app.py` — Streamlit-приложение для анализа предсказаний.
- `requirements-streamlit.txt` — зависимости для запуска приложения.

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

- хронологическое разбиение на train / validation / test по `snapshot_date`
- предобработка: числовые признаки (медиана + StandardScaler), категориальные (OneHotEncoder)
- сравнение моделей (Ridge, KNN, дерево, случайный лес), выбор по MAE на validation
- кросс-валидация и подбор гиперпараметров
- проверка значимости географических признаков
- финальная оценка на test

Разбиение данных:

| Выборка | Дата снимка | Количество строк |
|---|---|---:|
| Train | 21.03.2026 | 5997 |
| Validation | 19.06.2026 | 7193 |
| Test | 17.09.2026 | 6961 |

Модель обучается только на мартовских данных. Июньские данные используются для выбора модели, сентябрьские - для итоговой оценки.

## Результаты (test)

Лучшая модель: случайный лес (`RandomForestRegressor`) с параметрами `n_estimators=100`, `random_state=42`, `n_jobs=-1`.

Подбор гиперпараметров не улучшил качество на validation, поэтому оставили исходные параметры модели. Исключение географических признаков также увеличило ошибку.

| MAE | RMSE | R² |
|---|---|---|
| 79.7 | 312.0 | 0.570 |

Цена имеет длинный хвост (медиана 174, максимум 23686), поэтому RMSE сильно зависит от ошибок на дорогих объектах. Основная метрика - MAE.

## Что сделано в `02_pipeline.ipynb`

- предобработка (`ColumnTransformer`) и модель объединены в один `sklearn.pipeline.Pipeline`
- `ColumnTransformer` нужен, потому что числовые и категориальные признаки обрабатываются по-разному
- используется то же хронологическое разбиение, что и в `01_training.ipynb`
- все обучаемые параметры (медианы, средние, категории) настраиваются только на train
- обученный Pipeline сохраняется в `artifacts/model.pkl` через `pickle`
- загруженный Pipeline даёт предсказания на сырых данных без повторного обучения
- прогнозы до сохранения и после загрузки совпадают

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

Ожидаемый ответ: `{"predicted_price": 429.8}`

Документация API: http://localhost:8000/docs

## Что сделано в `03_mlflow.ipynb`

- используется локальный MLflow с SQLite, без запуска отдельного сервера
- переиспользуются функции из `train.py`
- проведены два эксперимента с разными гиперпараметрами Random Forest
- для каждого запуска сохранены параметры, метрики на validation и test, обученный Pipeline
- сравнение экспериментов через `mlflow.search_runs()`
- загрузка лучшей модели и проверка совпадения прогнозов

| Модель | max_depth | min_samples_leaf | Val MAE | Test MAE | Test RMSE | Test R² |
|---|---:|---:|---:|---:|---:|---:|
| random_forest | None | 1 | 78.999 | 79.683 | 312.012 | 0.570 |
| random_forest_tuned | 20 | 3 | 89.464 | 88.621 | 373.961 | 0.383 |

По MAE на validation лучшей оказалась модель с базовыми параметрами, что соответствует результатам ДЗ1.

## Запуск MLflow

```bash
pip install -r requirements-mlflow.txt
```

Для доступа к S3 используются переменные окружения из файла `.env`.

Открыть `03_mlflow.ipynb` из корня проекта и выполнить все ячейки (Restart → Run All).

База `mlflow.db` и артефакты создаются автоматически. Запуск предыдущих ноутбуков и Docker не требуется.

## Тестирование

Тесты находятся в папке `tests/`:

- `conftest.py` - общие фикстуры
- `test_data.py` - чтение данных из S3 через mock, подготовка признаков и хронологическое разбиение
- `test_pipeline.py` - предобработка, предсказания, сохранение и загрузка модели
- `test_api.py` - проверка POST `/predict` через TestClient и обработка некорректных запросов

Для тестирования используются искусственные данные и модель с небольшим количеством деревьев. Доступ к S3, запуск Docker и предварительное обучение модели не требуются.

## Запуск тестов

```bash
pip install -r requirements-dev.txt
python -m pytest -v
```

Результат локального запуска: 12 passed.

После изменения `api.py` дополнительно проверена работа Docker Compose. Метрики модели и результат запроса к API совпадают с результатами ДЗ1.

## CI (GitHub Actions)

Автоматический запуск тестов настроен в `.github/workflows/tests.yml`.

При каждом push и pull request GitHub Actions устанавливает Python 3.14 и зависимости из `requirements-dev.txt`, после чего запускает pytest.

Доступ к S3, секретные ключи и запуск Docker не требуются. Результаты тестирования доступны во вкладке Actions на GitHub.

## Подготовка предсказаний

Скрипт `make_predictions.py` использует функции из `train.py`. Модель обучается на мартовских данных, после чего формируются предсказания для двух периодов:

- `predictions/baseline.csv` - июнь 2026, 7193 предсказания;
- `predictions/new.csv` - сентябрь 2026, 6961 предсказание.

Оба файла содержат столбец `predicted_price`. Пропуски отсутствуют.

Для повторного формирования предсказаний необходимо настроить `.env` для доступа к S3 и выполнить:

```bash
pip install -r requirements-mlflow.txt
python make_predictions.py
```

Полученные файлы используются для сравнения распределений предсказаний в Streamlit.

## Streamlit

Для сравнения предсказаний на базовой (июнь) и новой
(сентябрь) выборках реализовано Streamlit-приложение.

В приложении доступны:
- загрузка CSV с предсказаниями;
- количество предсказаний, среднее и медиана;
- сравнение описательных статистик;
- гистограмма распределений;
- boxplot для сравнения разброса предсказаний.

Для наглядности диапазон графиков ограничен 99-м
перцентилем. Описательные статистики и квартили
boxplot рассчитаны по всем данным.

### Запуск приложения

```bash
pip install -r requirements-streamlit.txt
python -m streamlit run app.py
```

По умолчанию используются готовые файлы
`predictions/baseline.csv` и `predictions/new.csv`.

Также можно загрузить собственные CSV со столбцом
`predicted_price` через боковую панель.

Для запуска не требуется доступ к S3, Docker или API.