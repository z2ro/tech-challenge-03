import argparse
import json
import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.inference.onnx_predictor import OnnxPredictor  # noqa: E402
from src.inference.sklearn_predictor import SklearnPredictor  # noqa: E402

SAMPLES = [
    "Patient with chest pain, dyspnea and abnormal electrocardiogram.",
    "Follow-up report describes stable postoperative findings.",
    "Neurological examination for recurrent seizures and headache.",
    "Digestive symptoms include abdominal pain and persistent nausea.",
    "Pathology review of malignant tumor and metastatic disease.",
]


def measure(predictor, warmup: int, requests: int) -> dict[str, float]:
    for index in range(warmup):
        predictor.predict(SAMPLES[index % len(SAMPLES)])
    values = []
    for index in range(requests):
        start = perf_counter_ns()
        predictor.predict(SAMPLES[index % len(SAMPLES)])
        values.append((perf_counter_ns() - start) / 1_000_000)
    total_seconds = sum(values) / 1_000
    return {
        "mean_ms": mean(values),
        "median_ms": median(values),
        "p50_ms": float(np.percentile(values, 50)),
        "p95_ms": float(np.percentile(values, 95)),
        "p99_ms": float(np.percentile(values, 99)),
        "min_ms": min(values),
        "max_ms": max(values),
        "throughput_rps": requests / total_seconds,
    }


def run(model_root: Path, output: Path, warmup: int, requests: int) -> dict:
    baseline = measure(SklearnPredictor(model_root), warmup, requests)
    optimized = measure(OnnxPredictor(model_root), warmup, requests)
    improvement = (baseline["mean_ms"] - optimized["mean_ms"]) / baseline["mean_ms"] * 100
    result = {
        "configuration": {"warmup": warmup, "requests": requests},
        "baseline": baseline,
        "optimized": optimized,
        "improvement_percent": improvement,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", type=Path, default=Path("models"))
    parser.add_argument(
        "--output", type=Path, default=Path("reports/benchmarks/latency_comparison.json")
    )
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--requests", type=int, default=1000)
    args = parser.parse_args()
    print(json.dumps(run(args.models, args.output, args.warmup, args.requests), indent=2))


if __name__ == "__main__":
    main()
