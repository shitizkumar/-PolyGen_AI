import json
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from pydantic import SecretStr

from backend import main, prompt_synthesis
from native_engine.prompt import parse_prompt
from test_generation_router import completed


@pytest.mark.parametrize("prompt", [
    "a red ceramic pot on a wooden table",
    "लकड़ी की मेज़ पर लाल मिट्टी का गमला बनाओ।",
    "lakdi ki table par laal mitti ka gamla banao",
])
def test_multilingual_equivalent_plans(prompt):
    assert parse_prompt(prompt) == parse_prompt("a red ceramic pot on a wooden table")


def test_groq_fallback_cache_validation_and_budget(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "GLB_EXPORT_DIR", tmp_path)
    monkeypatch.setattr(main.settings, "groq_api_key", SecretStr("fixture"))
    monkeypatch.setattr(main.settings, "groq_model", "fixture/model")
    monkeypatch.setattr(main.settings, "groq_price_paise", 5)
    monkeypatch.setattr(main.settings, "monthly_budget_paise", 15)
    bodies = []

    class FakeGroq:
        def open(self, request, timeout):
            body = json.loads(request.data)
            bodies.append(body)
            assert body["response_format"]["type"] == "json_schema"
            assert body["max_completion_tokens"] == 512
            prompt = body["messages"][1]["content"]
            item = {"asset_id": "chair", "material": "metal"}
            content = {"objects": [] if prompt == "a dragon" else [item], "relations": []}
            if prompt == "invalid geometry":
                item["code"] = "print(42)"
            return BytesIO(json.dumps({
                "choices": [{"finish_reason": "stop", "message": {"content": json.dumps(content)}}],
                "usage": {"prompt_tokens": 1200, "completion_tokens": 32},
            }).encode())

    monkeypatch.setattr(prompt_synthesis, "build_opener", lambda *_handlers: FakeGroq())
    prompt_synthesis._cached_plan.cache_clear()
    with TestClient(main.app) as client:
        def route(prompt, seed=0):
            return completed(client, client.post("/generation/router/jobs",
                json={"text": {"prompt": prompt, "seed": seed}}))

        assert route("लाल धातु की कुर्सी")["result"]["engine"] == "native"
        assert bodies == []
        direct = client.post("/generation/text/native/jobs", json={"prompt": "form a chair out of steel"})
        assert completed(client, direct)["status"] == "succeeded"
        first = route("form a chair out of steel", seed=42)
        assert first["result"]["engine"] == "native"
        assert first["result"]["decision"] == "Groq planned a native preset"
        assert route("form a chair out of steel", seed=43)["status"] == "succeeded"
        assert len(bodies) == 1
        assert route("a dragon")["error"]["status_code"] == 422
        assert route("a dragon", seed=1)["error"]["status_code"] == 422
        assert route("invalid geometry")["error"]["status_code"] == 502
        assert route("another fallback")["error"]["status_code"] == 402
        usage = client.get("/generation/router/usage").json()
        assert len(bodies) == usage["api_calls"] == 3
        assert usage["spent_paise"] == 15
