VALID_CLASSES = {"normal", "atencao", "urgente"}


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ready(client):
    response = client.get("/ready")
    assert response.status_code == 200
    assert response.json()["status"] == "ready"


def test_predict(client):
    response = client.post("/predict", json={"text": "Patient reports acute chest pain."})
    assert response.status_code == 200
    body = response.json()
    assert body["prediction"] in VALID_CLASSES
    assert 0 <= body["confidence"] <= 1
    assert body["inference_time_ms"] >= 0


def test_blank_text_rejected(client):
    assert client.post("/predict", json={"text": "   "}).status_code == 422


def test_invalid_payload_rejected(client):
    assert client.post("/predict", json={}).status_code == 422


def test_metrics(client):
    response = client.get("/metrics")
    assert response.status_code == 200
    assert "http_requests_total" in response.text
    assert "model_inference_duration_seconds" in response.text
