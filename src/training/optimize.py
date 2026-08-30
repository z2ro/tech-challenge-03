import argparse
from pathlib import Path

import joblib
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import FloatTensorType


def optimize_model(model_root: Path) -> Path:
    artifact = joblib.load(model_root / "baseline" / "pipeline.joblib")
    vectorizer = artifact["vectorizer"]
    classifier = artifact["classifier"]
    optimized = model_root / "optimized"
    optimized.mkdir(parents=True, exist_ok=True)
    options = {id(classifier): {"zipmap": False}}
    model = convert_sklearn(
        classifier,
        initial_types=[("features", FloatTensorType([None, len(vectorizer.vocabulary_)]))],
        options=options,
        target_opset=17,
    )
    output = optimized / "classifier.onnx"
    output.write_bytes(model.SerializeToString())
    joblib.dump(vectorizer, optimized / "vectorizer.joblib")
    joblib.dump(classifier.classes_, optimized / "classes.joblib")
    return output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    args = parser.parse_args()
    print(optimize_model(args.models))


if __name__ == "__main__":
    main()
