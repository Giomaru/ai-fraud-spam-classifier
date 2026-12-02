import pytest

from app.llm_classifier import LLMResult, LLMUnavailable
from app.ml_classifier import MLClassifier, risk_reasons


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_requires_api_key(client):
    r = client.post("/v1/classify", json={"text": "hola"}, headers={"X-API-Key": "incorrecta"})
    assert r.status_code == 401


@pytest.mark.parametrize(
    "text,expected",
    [
        ("Tu cuenta BCP fue bloqueada, valida tu clave en bcp-seguro-pe.com", "fraude"),
        ("Promo 3x2 en hamburguesas este fin de semana, pide por delivery", "spam"),
        ("Te confirmo la reunión de mañana a las 9 am en la oficina", "legitimo"),
    ],
)
def test_classify_ml(client, text, expected):
    r = client.post("/v1/classify", json={"text": text})
    assert r.status_code == 200
    body = r.json()
    assert body["label"] == expected
    assert body["engine"] == "ml"
    assert 0 <= body["confidence"] <= 1


def test_validation_rejects_empty_and_long(client):
    assert client.post("/v1/classify", json={"text": ""}).status_code == 422
    assert client.post("/v1/classify", json={"text": "a" * 5000}).status_code == 422


def test_batch_history_and_stats(client):
    texts = ["Ganaste un premio, deposita S/ 50 de envío", "Nos vemos el domingo en el partido"]
    r = client.post("/v1/classify/batch", json={"texts": texts})
    assert r.status_code == 200 and len(r.json()) == 2

    hist = client.get("/v1/classifications?limit=10").json()
    assert len(hist) == 2 and hist[0]["text"] == texts[1]

    stats = client.get("/v1/stats").json()
    assert stats["total"] == 2
    assert sum(stats["by_label"].values()) == 2


def test_risk_reasons_explain_fraud():
    reasons = risk_reasons("URGENTE: dicta tu código OTP y paga en yape-validar.net")
    assert "Pide claves o códigos de seguridad" in reasons
    assert "Contiene un enlace o dominio" in reasons


class FakeLLM:
    def __init__(self, result=None, fail=False):
        self.result, self.fail, self.calls = result, fail, 0

    def classify(self, text):
        self.calls += 1
        if self.fail:
            raise LLMUnavailable("simulado")
        return self.result


def test_low_confidence_routes_to_llm(client):
    service = client.app.state.service
    fake = FakeLLM(LLMResult(label="fraude", confidence=0.97, reasons=["Suplanta a un banco"]))
    service.llm, threshold = fake, service.settings.ml_confidence_threshold
    service.settings.ml_confidence_threshold = 1.01  # fuerza la consulta al LLM
    try:
        body = client.post("/v1/classify", json={"text": "mensaje ambiguo"}).json()
    finally:
        service.llm, service.settings.ml_confidence_threshold = None, threshold
    assert fake.calls == 1
    assert body["engine"] == "llm" and body["label"] == "fraude"


def test_llm_failure_falls_back_to_ml(client):
    service = client.app.state.service
    service.llm, threshold = FakeLLM(fail=True), service.settings.ml_confidence_threshold
    service.settings.ml_confidence_threshold = 1.01
    try:
        body = client.post("/v1/classify", json={"text": "mensaje ambiguo"}).json()
    finally:
        service.llm, service.settings.ml_confidence_threshold = None, threshold
    assert body["engine"] == "ml-fallback"


def test_ml_model_loads_and_predicts():
    pred = MLClassifier().predict("Reniec: su DNI será anulado, envíe foto y selfie")
    assert pred.label in {"fraude", "spam", "legitimo"}


def test_home_page_and_demo_endpoints(client):
    home = client.get("/")
    assert home.status_code == 200 and "Centinela" in home.text
    assert client.get("/static/app.js").status_code == 200

    # La demo no requiere API key.
    r = client.post("/demo/classify", json={"text": "Promo 2x1 en pizzas hoy"}, headers={"X-API-Key": ""})
    assert r.status_code == 200
    assert client.get("/demo/stats", headers={"X-API-Key": ""}).json()["total"] == 1
    assert len(client.get("/demo/classifications", headers={"X-API-Key": ""}).json()) == 1
    assert client.get("/demo/classifications?limit=500").status_code == 422
