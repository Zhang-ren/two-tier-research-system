import json
from pathlib import Path

import httpx
import pytest
from pydantic import BaseModel

from loop_research.models import Analysis, Plan
from loop_research.workers import (
    DeepSeekWorker,
    WorkerFailure,
    response_schema,
    validate_dynamic_constraints,
)


class DummyEvidenceReply(BaseModel):
    evidence_ids: list[str]
    summary: str


def test_nullable_backward_compatible_field_is_still_required_in_wire_schema():
    schema = response_schema(Plan)
    hypothesis = schema["$defs"]["Hypothesis"]
    assert "machine_target" in hypothesis["required"]
    assert hypothesis["properties"]["machine_target"]["anyOf"] == [{"type": "string"}, {"type": "null"}]
    assert "default" not in hypothesis["properties"]["machine_target"]


def test_wire_schema_only_allows_actual_evidence_and_direction_identities():
    ids = ["a" * 64, "b" * 64]
    schema = response_schema(Analysis, evidence_ids=ids)
    assert schema["properties"]["evidence_ids"]["items"]["enum"] == ids
    schema = response_schema(Plan, source_ids=ids, direction_ids=["d" * 64], machine_targets=["preprocessing"])
    hypothesis = schema["$defs"]["Hypothesis"]["properties"]
    assert hypothesis["source_ids"]["items"]["enum"] == ids
    assert hypothesis["direction_id"]["anyOf"][0]["enum"] == ["d" * 64]


def test_validate_dynamic_constraints_catches_invalid_enum():
    schema = response_schema(DummyEvidenceReply, evidence_ids=["ev-1", "ev-2"])
    assert validate_dynamic_constraints({"evidence_ids": ["ev-1"], "summary": "ok"}, schema) == []
    errs = validate_dynamic_constraints({"evidence_ids": ["ev-999"], "summary": "bad"}, schema)
    assert errs and "ev-999" in errs[0]


def test_deepseek_worker_retries_on_dynamic_enum_violation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")
    monkeypatch.setenv("DEEPSEEK_BASE_URL", "https://api.deepseek.test")
    monkeypatch.setenv("DEEPSEEK_MODEL", "deepseek-chat")

    calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        calls.append(body)
        assert request.headers["Authorization"] == "Bearer test-key"
        assert body["model"] == "deepseek-chat"
        assert body["response_format"] == {"type": "json_object"}
        if len(calls) == 1:
            content = json.dumps({"evidence_ids": ["invented-id"], "summary": "bad first try"})
        else:
            content = json.dumps({"evidence_ids": ["ev-1"], "summary": "fixed"})
        return httpx.Response(
            200,
            json={
                "id": f"chatcmpl-{len(calls)}",
                "model": "deepseek-chat",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 10, "total_tokens": 60},
            },
        )

    worker = DeepSeekWorker(tmp_path / "run", timeout=30, max_retries=3, transport=httpx.MockTransport(handler))
    result, metadata = worker.run("analyst", {"evidence_ids": ["ev-1"]}, DummyEvidenceReply)
    assert result == DummyEvidenceReply(evidence_ids=["ev-1"], summary="fixed")
    assert len(calls) == 2
    assert metadata["attempts"] == 2
    assert metadata["usage"]["total_tokens"] == 120
    assert metadata["model_actual"] == "deepseek-chat"
    assert metadata["isolation_backend"] == "deepseek-http-api"
    assert (Path(metadata["directory"]) / "result.json").is_file()


def test_deepseek_worker_reasoner_omits_json_object_and_strips_think(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("DEEPSEEK_API_KEY", "test-key")

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "deepseek-reasoner"
        assert "response_format" not in body
        content = '<think>internal reasoning</think>\n```json\n{"evidence_ids": ["ev-2"], "summary": "reasoned"}\n```'
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-r1",
                "model": "deepseek-reasoner",
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 20, "total_tokens": 50},
            },
        )

    worker = DeepSeekWorker(tmp_path / "run", model="deepseek-reasoner", timeout=30,
                            transport=httpx.MockTransport(handler))
    result, metadata = worker.run("analyst", {"evidence_ids": ["ev-2"]}, DummyEvidenceReply)
    assert result == DummyEvidenceReply(evidence_ids=["ev-2"], summary="reasoned")
    assert metadata["model_requested"] == "deepseek-reasoner"


def test_deepseek_worker_requires_api_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    worker = DeepSeekWorker(tmp_path / "run", timeout=30)
    with pytest.raises(WorkerFailure, match="DEEPSEEK_API_KEY"):
        worker.run("analyst", {"evidence_ids": ["ev-1"]}, DummyEvidenceReply)
