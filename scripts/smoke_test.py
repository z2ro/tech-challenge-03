import argparse
import sys

import httpx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8000")
    args = parser.parse_args()
    checks = [
        ("health", "GET", "/health", None),
        ("ready", "GET", "/ready", None),
        ("predict", "POST", "/predict", {"text": "Patient with acute chest pain."}),
        ("metrics", "GET", "/metrics", None),
    ]
    failed = []
    with httpx.Client(timeout=10, follow_redirects=True) as client:
        for name, method, path, payload in checks:
            response = client.request(method, f"{args.url}{path}", json=payload)
            print(f"{name}: {response.status_code}")
            if not response.is_success:
                failed.append(name)
    if failed:
        print(f"FAIL: {', '.join(failed)}")
        sys.exit(1)
    print("PASS")


if __name__ == "__main__":
    main()
