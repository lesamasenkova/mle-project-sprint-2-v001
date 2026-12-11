import json
import os
from importlib.metadata import version
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature

project = Path(os.getenv("SPRINT1_DVC_DIR", "~/study/sprint-1/part2_dvc")).expanduser()
mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"))
mlflow.set_experiment("housing-price-sprint-2")

model = joblib.load(project / "models/baseline.joblib")
metrics = json.loads((project / "metrics.json").read_text())
test_sample = pd.read_csv(project / "data/test.csv", nrows=5)
example = test_sample.loc[:, model.feature_names_in_]
signature = infer_signature(example, model.predict(example))
forest = model.steps[-1][1]

with mlflow.start_run(run_name="baseline-random-forest") as run:
    mlflow.log_params({
        "model": type(forest).__name__,
        "n_estimators": forest.n_estimators,
        "min_samples_leaf": forest.min_samples_leaf,
        "random_state": forest.random_state,
        "split_group": "building_id",
    })
    mlflow.log_metrics(metrics)
    for artifact in ("metrics.json", "params.yaml", "dvc.lock", "scripts/train.py"):
        mlflow.log_artifact(str(project / artifact), artifact_path="baseline")

    info = mlflow.sklearn.log_model(
        model,
        artifact_path="model",
        signature=signature,
        input_example=example,
        pip_requirements=[
            f"{name}=={version(name)}"
            for name in ("mlflow", "scikit-learn", "numpy", "scipy",
                         "pandas", "joblib", "cloudpickle")
        ],
    )
    registered = mlflow.register_model(info.model_uri, "housing-price")
    print("Run ID:", run.info.run_id)
    print("Модель:", registered.name)
    print("Версия:", registered.version)
