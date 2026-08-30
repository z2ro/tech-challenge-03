from pathlib import Path
from typing import Protocol

from src.inference.onnx_predictor import OnnxPredictor
from src.inference.sklearn_predictor import SklearnPredictor


class Predictor(Protocol):
    backend: str

    def predict(self, text: str) -> tuple[str, float]: ...


def load_predictor(backend: str, model_path: Path) -> Predictor:
    if backend == "sklearn":
        return SklearnPredictor(model_path)
    if backend == "onnx":
        return OnnxPredictor(model_path)
    raise ValueError(f"Unsupported MODEL_BACKEND: {backend}")
