from pathlib import Path

import joblib
import numpy as np

from src.data.preprocess import normalize_text


class SklearnPredictor:
    backend = "sklearn"

    def __init__(self, model_root: Path) -> None:
        artifact = joblib.load(model_root / "baseline" / "pipeline.joblib")
        self.vectorizer = artifact["vectorizer"]
        self.classifier = artifact["classifier"]
        self.classes = list(self.classifier.classes_)

    def predict(self, text: str) -> tuple[str, float]:
        features = self.vectorizer.transform([normalize_text(text)])
        probabilities = self.classifier.predict_proba(features)[0]
        index = int(np.argmax(probabilities))
        return self.classes[index], float(probabilities[index])
