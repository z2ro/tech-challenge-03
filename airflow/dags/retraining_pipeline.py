"""Airflow orchestration that reuses the project's training commands."""

from datetime import datetime, timedelta
from pathlib import Path

from airflow import DAG
from airflow.operators.bash import BashOperator
from airflow.operators.python import PythonOperator
from src.data.load import load_medical_abstracts
from src.data.preprocess import prepare_data

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_PATHS = [
    PROJECT_ROOT / "data/raw/medical_tc_train.csv",
    PROJECT_ROOT / "data/raw/medical_tc_test.csv",
]


def load_task() -> int:
    return len(load_medical_abstracts(DATA_PATHS))


def validate_task() -> None:
    data = load_medical_abstracts(DATA_PATHS)
    if data["medical_abstract"].isna().mean() > 0.01:
        raise ValueError("More than 1% missing medical abstracts")


def preprocess_task() -> int:
    return len(prepare_data(load_medical_abstracts(DATA_PATHS)))


with DAG(
    dag_id="medical_triage_retraining",
    description="Validate, train, evaluate and optimize the medical text classifier",
    start_date=datetime(2025, 1, 1),
    schedule="@monthly",
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
    tags=["mlops", "nlp"],
) as dag:
    load = PythonOperator(task_id="load_data", python_callable=load_task)
    validate = PythonOperator(task_id="validate_data", python_callable=validate_task)
    preprocess = PythonOperator(task_id="preprocess_data", python_callable=preprocess_task)
    train = BashOperator(
        task_id="train_model",
        bash_command=f"cd {PROJECT_ROOT} && python -m src.training.train",
    )
    evaluate = BashOperator(
        task_id="evaluate_model",
        bash_command=(f"cd {PROJECT_ROOT} && python -m src.training.evaluate --min-f1 0.5"),
    )
    optimize = BashOperator(
        task_id="optimize_model",
        bash_command=f"cd {PROJECT_ROOT} && python -m src.training.optimize",
    )
    load >> validate >> preprocess >> train >> evaluate >> optimize
