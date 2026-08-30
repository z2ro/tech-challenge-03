from pathlib import Path

import pandas as pd
import pytest

from src.data.load import load_medical_abstracts
from src.data.preprocess import prepare_data
from src.training.evaluate import validate_metrics


def test_prepare_data_maps_all_classes():
    frame = pd.DataFrame(
        {"condition_label": [1, 2, 3, 4, 5], "medical_abstract": [f" Text {i} " for i in range(5)]}
    )
    result = prepare_data(frame)
    assert set(result["target"]) == {"normal", "atencao", "urgente"}
    assert result.iloc[0]["text"] == "text 0"


def test_loader_validates_sample_count(tmp_path: Path):
    path = tmp_path / "small.csv"
    pd.DataFrame({"condition_label": [1], "medical_abstract": ["x"]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="2,000"):
        load_medical_abstracts([path])


def test_evaluation_quality_gate(tmp_path: Path):
    path = tmp_path / "metrics.json"
    path.write_text(
        '{"accuracy": 0.7, "precision_macro": 0.6, "recall_macro": 0.6, "f1_macro": 0.6}',
        encoding="utf-8",
    )
    assert validate_metrics(path, min_f1=0.5)["f1_macro"] == 0.6
    with pytest.raises(ValueError, match="below threshold"):
        validate_metrics(path, min_f1=0.7)
