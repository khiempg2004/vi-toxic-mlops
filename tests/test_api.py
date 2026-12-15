"""Kiểm thử API với vLLM giả lập (httpx MockTransport) - chạy được trong CI không cần GPU."""

import json

import httpx
import joblib
import pytest
from fastapi.testclient import TestClient
from prometheus_client import REGISTRY

from vitoxic import baseline
from vitoxic.registry import set_production
from vitoxic.serving.app import Settings, create_app

from .conftest import synthetic_frame


def fake_vllm(answer="HATE", fail=False, loaded=None):
    loaded = loaded if loaded is not None else set()
    calls = {"chat": [], "load": []}

    def handler(request: httpx.Request):
        if fail:
            raise httpx.ConnectError("down")
        path = request.url.path
        if path == "/v1/models":
            return httpx.Response(200, json={"data": [{"id": "base"}, *({"id": n} for n in loaded)]})
        if path == "/v1/load_lora_adapter":
            body = json.loads(request.content)
            loaded.add(body["lora_name"])
            calls["load"].append(body)
            return httpx.Response(200, text="ok")
        if path == "/v1/chat/completions":
            body = json.loads(request.content)
            calls["chat"].append(body["model"])
            return httpx.Response(200, json={"choices": [{"message": {"content": answer}}]})
        if path == "/health":
            return httpx.Response(200)
        return httpx.Response(404)

    return httpx.MockTransport(handler), calls


@pytest.fixture
def make_client(tmp_path, monkeypatch):
    def _make(transport, with_baseline=False):
        settings = Settings(
            vllm_url="http://vllm", base_model="base", models_dir=tmp_path / "models",
            log_path=tmp_path / "logs" / "req.jsonl", drift_report=tmp_path / "drift.json",
        )
        if with_baseline:
            df = synthetic_frame(30)
            pipe = baseline.build_pipeline(max_iter=300, min_df=1).fit(df["text"], df["label"])
            (tmp_path / "models" / "baseline").mkdir(parents=True)
            joblib.dump(pipe, tmp_path / "models" / "baseline" / "model.joblib")
        real = httpx.AsyncClient

        monkeypatch.setattr(httpx, "AsyncClient", lambda *a, **k: real(transport=transport))
        return TestClient(create_app(settings)), settings

    return _make


def test_predict_zero_shot_and_log(make_client):
    transport, calls = fake_vllm("HATE")
    client, s = make_client(transport)
    with client:
        r = client.post("/predict", json={"text": "thằng ngu"})
        assert r.status_code == 200
        body = r.json()
        assert body["label"] == "HATE" and body["model_version"] == "base-zeroshot"
        assert calls["chat"] == ["base"]
        assert json.loads(s.log_path.read_text().splitlines()[0])["text"] == "thằng ngu"
        assert "vitoxic_predictions_total" in client.get("/metrics").text


def test_predict_uses_production_adapter(make_client):
    transport, calls = fake_vllm("CLEAN")
    client, s = make_client(transport)
    set_production(s.models_dir, "run-x")
    with client:
        r = client.post("/predict/batch", json={"texts": ["a", "b", "c"]})
        assert [p["model_version"] for p in r.json()] == ["run-x"] * 3
        assert calls["load"] == [{"lora_name": "vitoxic-run-x", "lora_path": "/models/candidates/run-x"}]
        assert set(calls["chat"]) == {"vitoxic-run-x"}


def test_fallback_when_vllm_down(make_client):
    transport, _ = fake_vllm(fail=True)
    client, _ = make_client(transport, with_baseline=True)
    labels = {"endpoint": "/predict/batch", "outcome": "fallback"}
    before = REGISTRY.get_sample_value("vitoxic_http_requests_total", labels)
    with client:
        r = client.post("/predict", json={"text": "cảm ơn bạn đã chia sẻ"})
        assert r.status_code == 200 and r.json()["source"] == "baseline-fallback"
        assert client.post("/predict/batch", json={"texts": ["được", "cảm ơn"]}).status_code == 200
        assert REGISTRY.get_sample_value("vitoxic_http_requests_total", labels) == before + 1
        assert client.get("/health").json()["status"] == "degraded"


def test_503_without_fallback(make_client):
    transport, _ = fake_vllm(fail=True)
    client, _ = make_client(transport)
    labels = {"endpoint": "/predict", "outcome": "server_error"}
    before = REGISTRY.get_sample_value("vitoxic_http_requests_total", labels)
    with client:
        assert client.post("/predict", json={"text": "x"}).status_code == 503
        assert REGISTRY.get_sample_value("vitoxic_http_requests_total", labels) == before + 1


def test_validation(make_client):
    transport, _ = fake_vllm()
    client, _ = make_client(transport)
    with client:
        assert client.post("/predict", json={"text": ""}).status_code == 422


def test_feedback_logged_and_counted(make_client):
    transport, _ = fake_vllm()
    client, s = make_client(transport)
    with client:
        ok = client.post("/feedback", json={"text": "ko bik j", "predicted": "CLEAN", "corrected": "OFFENSIVE"})
        assert ok.status_code == 200
        rec = json.loads((s.log_path.parent / "feedback.jsonl").read_text().splitlines()[0])
        assert rec["corrected"] == "OFFENSIVE" and rec["text"] == "ko bik j"
        assert 'vitoxic_feedback_total{corrected="OFFENSIVE",predicted="CLEAN"}' in client.get("/metrics").text
        bad = client.post("/feedback", json={"text": "x", "predicted": "CLEAN", "corrected": "SPAM"})
        assert bad.status_code == 422


def test_drift_endpoint(make_client):
    transport, _ = fake_vllm()
    client, s = make_client(transport)
    with client:
        assert client.get("/drift").status_code == 404
        s.drift_report.write_text(json.dumps({"drift_detected": True, "drift_share": 0.6, "features": {}}))
        assert client.get("/drift").json()["drift_share"] == 0.6


def test_admin_token_required(make_client, monkeypatch):
    transport, _ = fake_vllm()
    client, s = make_client(transport)
    s.admin_token = "secret"
    with client:
        assert client.post("/admin/drift/run").status_code == 401


def test_admin_samples_from_real_data(make_client, project):
    transport, _ = fake_vllm()
    client, _ = make_client(transport)
    with client:
        r = client.get("/admin/samples", params={"split": "test_teencode", "n": 5})
        assert r.status_code == 200 and len(r.json()["texts"]) == 5
        assert client.get("/admin/samples", params={"split": "train_base"}).status_code == 422
