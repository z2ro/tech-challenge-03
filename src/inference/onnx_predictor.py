from pathlib import Path

import joblib
import numpy as np
import onnxruntime as ort

from src.data.preprocess import normalize_text


class OnnxPredictor:
    backend = "onnx"

    def __init__(self, model_root: Path) -> None:
        self.vectorizer = joblib.load(model_root / "optimized" / "vectorizer.joblib")
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            model_root / "optimized" / "classifier.onnx",
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        self.input_name = self.session.get_inputs()[0].name
        self.classes = list(joblib.load(model_root / "optimized" / "classes.joblib"))

    def predict(self, text: str) -> tuple[str, float]:
        features = self.vectorizer.transform([normalize_text(text)]).astype(np.float32)
        outputs = self.session.run(None, {self.input_name: features.toarray()})
        probabilities = np.asarray(outputs[1])[0]
        index = int(np.argmax(probabilities))
        return self.classes[index], float(probabilities[index])
