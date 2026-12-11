#!/usr/bin/env bash
set -euo pipefail

: "${PGHOST:?Укажите хост PostgreSQL}"
: "${PGPORT:?Укажите порт PostgreSQL}"
: "${PGDATABASE:?Укажите имя базы PostgreSQL}"
: "${PGUSER:?Укажите пользователя PostgreSQL}"
: "${PGPASSWORD:?Укажите пароль PostgreSQL}"
: "${AWS_ACCESS_KEY_ID:?Укажите Access Key ID для S3}"
: "${AWS_SECRET_ACCESS_KEY:?Укажите Secret Access Key для S3}"
: "${S3_BUCKET:?Укажите имя бакета}"

export PGSSLMODE="${PGSSLMODE:-require}"
export MLFLOW_S3_ENDPOINT_URL="${MLFLOW_S3_ENDPOINT_URL:-https://storage.yandexcloud.net}"

project_dir="$(cd "$(dirname "$0")/.." && pwd)"
export PATH="$project_dir/.venv-mlflow/bin:$PATH"
export MLFLOW_SQLALCHEMYSTORE_POOL_SIZE=1 MLFLOW_SQLALCHEMYSTORE_MAX_OVERFLOW=0
exec "$project_dir/.venv-mlflow/bin/mlflow" server --workers 1 \
  --backend-store-uri 'postgresql+psycopg2:///' \
  --default-artifact-root "s3://${S3_BUCKET}/sprint-2/mlflow" \
  --no-serve-artifacts \
  --host 127.0.0.1 \
  --port 5000
