import argparse
import itertools

import httpx

TEXTS = [
    "Patient with acute chest pain and shortness of breath.",
    "Routine follow-up with stable clinical findings.",
    "Persistent abdominal pain requiring evaluation.",
    "Pathology indicates malignant neoplasm.",
    "Recurrent seizures with neurological symptoms.",
]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    parser.add_argument("--requests", type=int, default=500)
    parser.add_argument("--include-errors", action="store_true")
    args = parser.parse_args()
    successes = errors = 0
    with httpx.Client(timeout=10) as client:
        for index, text in zip(range(args.requests), itertools.cycle(TEXTS), strict=False):
            payload = {"text": "" if args.include_errors and index % 20 == 0 else text}
            response = client.post(f"{args.url}/predict", json=payload)
            if response.is_success:
                successes += 1
            else:
                errors += 1
    print(f"Completed: {successes} successful, {errors} errors")


if __name__ == "__main__":
    main()
