import numpy as np

from src.inference.onnx_predictor import OnnxPredictor
from src.inference.sklearn_predictor import SklearnPredictor

TEXTS = [
    "Acute myocardial infarction with chest pain.",
    "A malignant neoplasm was identified.",
    "General postoperative follow-up remained stable.",
]


def test_predictors_load_and_predict(model_root):
    for predictor in (SklearnPredictor(model_root), OnnxPredictor(model_root)):
        label, confidence = predictor.predict(TEXTS[0])
        assert label in {"normal", "atencao", "urgente"}
        assert 0 <= confidence <= 1


def test_onnx_matches_sklearn(model_root):
    baseline = SklearnPredictor(model_root)
    optimized = OnnxPredictor(model_root)
    for text in TEXTS:
        base_label, base_confidence = baseline.predict(text)
        onnx_label, onnx_confidence = optimized.predict(text)
        assert onnx_label == base_label
        assert np.isclose(onnx_confidence, base_confidence, atol=1e-5)
