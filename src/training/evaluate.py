import argparse
import json
from pathlib import Path

REQUIRED_METRICS = {"accuracy", "precision_macro", "recall_macro", "f1_macro"}


def validate_metrics(report_path: Path, min_f1: float = 0.5) -> dict:
    if not report_path.is_file():
        raise FileNotFoundError(f"Metrics report not found: {report_path}")
    metrics = json.loads(report_path.read_text(encoding="utf-8"))
    missing = REQUIRED_METRICS - metrics.keys()
    if missing:
        raise ValueError(f"Missing metrics: {sorted(missing)}")
    if metrics["f1_macro"] < min_f1:
        raise ValueError(f"F1 macro {metrics['f1_macro']:.4f} is below threshold {min_f1:.4f}")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report", type=Path, default=Path("reports/metrics/model_metrics.json"))
    parser.add_argument("--min-f1", type=float, default=0.5)
    args = parser.parse_args()
    metrics = validate_metrics(args.report, args.min_f1)
    print(f"Quality gate passed: f1_macro={metrics['f1_macro']:.6f}")


if __name__ == "__main__":
    main()
