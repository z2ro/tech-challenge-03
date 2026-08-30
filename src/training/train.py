import argparse
import json
from pathlib import Path

import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split

from src.data.load import load_medical_abstracts
from src.data.preprocess import prepare_data

RANDOM_STATE = 42


def train_and_evaluate(data_paths: list[Path], model_root: Path, report_dir: Path) -> dict:
    data = prepare_data(load_medical_abstracts(data_paths))
    x_train, x_test, y_train, y_test = train_test_split(
        data["text"],
        data["target"],
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=data["target"],
    )
    vectorizer = TfidfVectorizer(
        analyzer="char_wb",
        max_features=30_000,
        ngram_range=(3, 5),
        min_df=2,
        sublinear_tf=True,
    )
    train_features = vectorizer.fit_transform(x_train)
    classifier = LogisticRegression(
        max_iter=500,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        solver="liblinear",
        C=0.5,
    )
    classifier.fit(train_features, y_train)
    predictions = classifier.predict(vectorizer.transform(x_test))
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_test, predictions, average="macro", zero_division=0
    )
    labels = list(classifier.classes_)
    metrics = {
        "dataset_samples": len(data),
        "train_samples": len(x_train),
        "test_samples": len(x_test),
        "accuracy": accuracy_score(y_test, predictions),
        "precision_macro": precision,
        "recall_macro": recall,
        "f1_macro": f1,
        "labels": labels,
        "confusion_matrix": confusion_matrix(y_test, predictions, labels=labels).tolist(),
        "classification_report": classification_report(
            y_test, predictions, labels=labels, output_dict=True, zero_division=0
        ),
    }
    baseline = model_root / "baseline"
    baseline.mkdir(parents=True, exist_ok=True)
    joblib.dump({"vectorizer": vectorizer, "classifier": classifier}, baseline / "pipeline.joblib")
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "model_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("data/raw/medical_tc_train.csv"))
    parser.add_argument("--test", type=Path, default=Path("data/raw/medical_tc_test.csv"))
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument("--reports", type=Path, default=Path("reports/metrics"))
    args = parser.parse_args()
    result = train_and_evaluate([args.train, args.test], args.models, args.reports)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
