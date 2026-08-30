import asyncio
import logging
from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

from app.metrics import (
    HTTP_DURATION,
    HTTP_ERRORS,
    HTTP_REQUESTS,
    MODEL_INFERENCE,
    MODEL_PREDICTIONS,
)
from app.model_service import Predictor, load_predictor
from app.schemas import PredictionRequest, PredictionResponse
from app.settings import get_settings

settings = get_settings()
logging.basicConfig(level=settings.log_level)
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        app.state.predictor = await asyncio.to_thread(
            load_predictor, settings.model_backend, settings.model_path
        )
        logger.info("Loaded %s model from %s", settings.model_backend, settings.model_path)
    except Exception:
        logger.exception("Model loading failed")
        app.state.predictor = None
    yield


app = FastAPI(title="Medical Text Triage", version=settings.model_version, lifespan=lifespan)
app.mount("/metrics", make_asgi_app())


@app.middleware("http")
async def observe_requests(request: Request, call_next):
    start = perf_counter()
    endpoint = request.url.path
    try:
        response = await call_next(request)
    except Exception:
        logger.exception("Unhandled request error")
        response = JSONResponse(status_code=500, content={"detail": "Internal server error"})
    status = str(response.status_code)
    HTTP_REQUESTS.labels(request.method, endpoint, status).inc()
    HTTP_DURATION.labels(request.method, endpoint).observe(perf_counter() - start)
    if response.status_code >= 400:
        HTTP_ERRORS.labels(request.method, endpoint, status).inc()
    return response


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/ready")
def ready(request: Request) -> JSONResponse:
    loaded = getattr(request.app.state, "predictor", None) is not None
    return JSONResponse(
        status_code=200 if loaded else 503,
        content={"status": "ready" if loaded else "not_ready"},
    )


@app.post("/predict", response_model=PredictionResponse)
def predict(payload: PredictionRequest, request: Request) -> PredictionResponse:
    predictor: Predictor | None = getattr(request.app.state, "predictor", None)
    if predictor is None:
        return JSONResponse(status_code=503, content={"detail": "Model is not ready"})
    start = perf_counter()
    prediction, confidence = predictor.predict(payload.text)
    elapsed = perf_counter() - start
    MODEL_INFERENCE.labels(predictor.backend).observe(elapsed)
    MODEL_PREDICTIONS.labels(prediction).inc()
    return PredictionResponse(
        prediction=prediction,
        confidence=confidence,
        model_version=settings.model_version,
        inference_time_ms=elapsed * 1_000,
    )
