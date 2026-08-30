import ast
from pathlib import Path


def test_dag_declares_expected_acyclic_chain():
    path = Path("airflow/dags/retraining_pipeline.py")
    tree = ast.parse(path.read_text(encoding="utf-8"))
    source = ast.unparse(tree)
    tasks = [
        "load_data",
        "validate_data",
        "preprocess_data",
        "train_model",
        "evaluate_model",
        "optimize_model",
    ]
    assert "medical_triage_retraining" in source
    for task in tasks:
        assert task in source
    assert "load >> validate >> preprocess >> train >> evaluate >> optimize" in source
