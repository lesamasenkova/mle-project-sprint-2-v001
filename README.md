# Улучшение модели оценки стоимости квартир

Цель — уменьшить среднюю абсолютную ошибку прогноза цены квартиры. На 28 597 тестовых квартирах лучший по MAE пайплайн снизил ошибку с **5 353 928 до 5 256 095 ₽** (на 1,83%). RMSE выросла до 67,36 млн ₽: перед использованием модели для дорогих объектов требуется отдельный анализ крупных ошибок.

**MLflow:** эксперимент `housing-price-sprint-2`, ID `1`; модель в реестре `housing-price`. **S3-бакет:** `mle-20261129-e4ba6337e7b8`, корень артефактов `s3://mle-20261129-e4ba6337e7b8/sprint-2/mlflow`. Для сервиса выбрана версия `models:/housing-price/4`.

| Версия и запуск MLflow | Изменение | MAE, ₽ | RMSE, ₽ |
|---|---|---:|---:|
| 1 · baseline-random-forest | Исходный случайный лес | 5 353 928 | 66 699 881 |
| 2 · feature-generation-final | Взаимодействия, диапазоны и куб площади | 5 303 056 | 67 093 182 |
| 3 · feature-selection-final | 18 признаков прямого отбора | 5 290 600 | 67 130 425 |
| 4 · hyperparameter-tuning-final | Лучшие параметры Optuna | 5 256 095 | 67 361 876 |

## Воспроизведение на учебной ВМ

Используется Python 3.10. Нужны PostgreSQL для MLflow, доступ к бакету S3 и результаты спринта 1: каталог `part2_dvc` с `models/baseline.joblib`, `data/train.csv`, `data/test.csv`, `metrics.json`, `params.yaml`, `dvc.lock` и `scripts/train.py`. Базовая модель обучена в scikit-learn 1.4.1.post1. Обеим средам необходим доступ к S3: сервер сохраняет адреса артефактов, клиенты читают и записывают файлы напрямую.

```bash
git clone https://github.com/lesamasenkova/mle-project-sprint-2-v001.git
cd mle-project-sprint-2-v001
python3 -m venv .venv-mlflow
.venv-mlflow/bin/python -m pip install -r mlflow_server/requirements.txt
python3 -m venv .venv-model
.venv-model/bin/python -m pip install -r requirements.txt
.venv-model/bin/python -m ipykernel install --user --name housing-sprint-2 --display-name "Python (housing-sprint-2)"
```

### 1. MLflow и базовая модель

Из корня репозитория в одном Bash-терминале введите параметры персональных PostgreSQL и S3 из кабинета. При скрытом вводе пароля и ключей терминал ждёт Enter.

```bash
read -rp 'Хост PostgreSQL: ' PGHOST
read -rp 'Имя базы PostgreSQL: ' PGDATABASE
read -rp 'Пользователь PostgreSQL: ' PGUSER
read -rsp 'Пароль PostgreSQL: ' PGPASSWORD; echo
read -rsp 'Access Key ID: ' AWS_ACCESS_KEY_ID; echo
read -rsp 'Secret Access Key: ' AWS_SECRET_ACCESS_KEY; echo
export PGHOST PGDATABASE PGUSER PGPASSWORD AWS_ACCESS_KEY_ID AWS_SECRET_ACCESS_KEY
export PGPORT=6432 PGSSLMODE=require AWS_DEFAULT_REGION=ru-central1
export MLFLOW_S3_ENDPOINT_URL=https://storage.yandexcloud.net
export S3_BUCKET=mle-20261129-e4ba6337e7b8
export SPRINT1_DVC_DIR="$HOME/study/sprint-1/part2_dvc"
export MLFLOW_TRACKING_URI=http://127.0.0.1:5000
nohup bash mlflow_server/start.sh > "$HOME/mlflow-sprint2.log" 2>&1 < /dev/null &
```

[Скрипт запуска сервера](mlflow_server/start.sh) использует один процесс Gunicorn и ограничивает пул соединений. Когда сервер запущен, проверьте доступ к хранилищу экспериментов и зарегистрируйте исходную модель:

```bash
curl -fsS --max-time 15 "$MLFLOW_TRACKING_URI/api/2.0/mlflow/experiments/get?experiment_id=0"
.venv-model/bin/python mlflow_server/register_baseline.py
```

[Скрипт регистрации](mlflow_server/register_baseline.py) сохраняет сигнатуру, параметры леса, тестовые метрики и артефакты первого спринта. Run ID исходного запуска: `d548161a2f8e4f90b44f1a0e4b7d4015`.

### 2. EDA и разбиение

Откройте [блокнот](model_improvement/project_template_sprint_2.ipynb) в VS Code на ВМ. Для повторного выполнения ядру нужны переменные S3 из шага 1. Например, в том же терминале выполните `.venv-model/bin/python -m pip install jupyterlab==4.0.7`, затем `.venv-model/bin/python -m jupyterlab --no-browser --ip=127.0.0.1`. Подключите VS Code к запущенному Jupyter-серверу и выберите ядро **Python (housing-sprint-2)**. Выполняйте ячейки сверху вниз. Повторное выполнение обучения создаёт новые запуски и версии в MLflow.

Сохраняется разбиение спринта 1 по домам: 112 765 строк train, 28 597 строк test. Внутри train выделено 22 319 квартир для валидации. Медиана цены на train — 11,85 млн ₽, 99-й процентиль — 150 млн ₽, корреляция Спирмена цены и площади — 0,764. Пропуски обнаружены только в площади кухни (две строки). Текст выводов и блокнот сохранены как артефакты запуска `eda-baseline-data`, Run ID `595d17d24d5b47c095f4352295341b56`. [Выводы EDA](model_improvement/eda_conclusions.md)

### 3. Генерация признаков

В sklearn Pipeline объединены медианная импутация, one-hot-кодирование, PolynomialFeatures и KBinsDiscretizer. AutoFeat на 3 000 объектах обучающей части предложил куб площади. Предобработка обучалась на fit-части. Валидационная MAE: `baseline-validation` — 5 491 495 ₽, `manual-features-validation` — 5 428 277 ₽, `manual-plus-autofeat-validation` — 5 428 145 ₽. После обучения на полном train зарегистрирована версия 2, Run ID `0c84c4ad03974c2ebf8a8431dd11ed9a`.

### 4. Отбор признаков

Сравнивались прямой и обратный отбор mlxtend. Для поиска использованы Ridge и 4 000 строк внутри fit с отдельной проверкой по домам. Случайные леса сравнивались на общей валидационной выборке. Запуски `selection-forward-validation` и `selection-backward-validation` дали MAE 5 184 687 и 6 032 464 ₽. Списки содержат по 18 признаков, общих — 7. Выбран прямой отбор. График важности признаков сохранён в MLflow в `feature_selection/importance.png` версии 3, Run ID `d4be0df1e582438fb32ea4bb557ebc6d`. [Списки признаков](model_improvement/selected_features.json)

### 5. Подбор гиперпараметров

Optuna (исследование `optuna-forward18`, логирование через MLflowCallback) и случайный поиск (запуски `random-search-forward18-1`…`5`) получили по пять попыток, включая контрольную. Лучшая валидационная MAE: 5 119 917 ₽ у Optuna и 5 184 687 ₽ у случайного поиска. Итоговая модель использует 60 деревьев, `min_samples_leaf=2`, `max_features=1.0`. После обучения на полном train пайплайн сохранён в `models/final.joblib` и зарегистрирован с сигнатурой как версия 4. Финальный Run ID: `a09cba04c337415e90ec468de930a538`. [Optuna](model_improvement/optuna_best.json) · [Случайный поиск](model_improvement/random_best.json)
