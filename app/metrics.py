from prometheus_client import Counter, Histogram

HTTP_REQUESTS = Counter(
    "http_requests_total", "Total HTTP requests", ["method", "endpoint", "status"]
)
HTTP_DURATION = Histogram(
    "http_request_duration_seconds", "HTTP request duration", ["method", "endpoint"]
)
HTTP_ERRORS = Counter(
    "http_request_errors_total", "Total HTTP errors", ["method", "endpoint", "status"]
)
MODEL_PREDICTIONS = Counter("model_predictions_total", "Total model predictions", ["prediction"])
MODEL_INFERENCE = Histogram(
    "model_inference_duration_seconds", "Model inference duration", ["backend"]
)
