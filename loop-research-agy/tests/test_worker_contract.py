import json
import os
import stat
from pathlib import Path

import pytest
from pydantic import BaseModel

from loop_research.models import Analysis, Plan
from loop_research.workers import AgyWorker, WorkerFailure, _parse_agy_output, response_schema


class DummyReply(BaseModel):
    answer: str
    score: int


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


def test_parse_agy_structured_output_envelope():
    envelope = {
        "conversation_id": "conv-123",
        "status": "SUCCESS",
        "response": "ignored when structured_output exists",
        "structured_output": {"answer": "ok", "score": 7},
        "usage": {"input_tokens": 100, "output_tokens": 20, "total_tokens": 120},
    }
    text, meta = _parse_agy_output(json.dumps(envelope))
    assert json.loads(text) == {"answer": "ok", "score": 7}
    assert meta["thread_id"] == "conv-123"
    assert meta["usage"]["total_tokens"] == 120


def test_parse_agy_response_with_code_fence_and_error_status():
    fenced = json.dumps({"status": "SUCCESS", "response": "```json\n{\"answer\": \"hi\", \"score\": 3}\n```"})
    text, _ = _parse_agy_output(fenced)
    assert json.loads(text) == {"answer": "hi", "score": 3}

    failed = json.dumps({"status": "ERROR", "response": "boom"})
    text, _ = _parse_agy_output(failed)
    assert text is None


def test_agy_worker_executes_fake_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_agy = tmp_path / "fake-agy"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "args = sys.argv[1:]\n"
        "assert any(a.startswith('--print=') for a in args)\n"
        "assert '--output-format' in args and 'json' in args\n"
        "assert '--json-schema' in args\n"
        "assert '--sandbox' in args\n"
        "prompt = next(a.split('=', 1)[1] for a in args if a.startswith('--print='))\n"
        "assert 'hello-payload' in prompt\n"
        "print(json.dumps({\n"
        "    'conversation_id': 'agy-conv-1',\n"
        "    'status': 'SUCCESS',\n"
        "    'structured_output': {'answer': 'verified', 'score': 42},\n"
        "    'usage': {'input_tokens': 10, 'output_tokens': 5, 'total_tokens': 15},\n"
        "}))\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("LOOP_AGY_BINARY", str(fake_agy))

    worker = AgyWorker(tmp_path / "run", model="gemini-test", timeout=30)
    result, metadata = worker.run("planner", {"note": "hello-payload"}, DummyReply, isolated=True)
    assert result == DummyReply(answer="verified", score=42)
    assert metadata["thread_id"] == "agy-conv-1"
    assert metadata["usage"]["total_tokens"] == 15
    assert metadata["isolation_backend"] == "agy-sandbox"
    assert metadata["model_requested"] == "gemini-test"
    assert (Path(metadata["directory"]) / "result.json").is_file()


def test_agy_worker_raises_on_nonzero_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_agy = tmp_path / "fail-agy"
    fake_agy.write_text("#!/bin/sh\necho 'cli error' >&2\nexit 1\n", encoding="utf-8")
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("LOOP_AGY_BINARY", str(fake_agy))

    worker = AgyWorker(tmp_path / "run", timeout=30)
    with pytest.raises(WorkerFailure):
        worker.run("planner", {"note": "fail"}, DummyReply)
