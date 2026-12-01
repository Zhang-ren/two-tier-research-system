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


def test_agy_worker_delegates_to_codex_cli(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fake_codex = tmp_path / "fake-codex"
    fake_codex.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "assert args[0] == 'exec'\n"
        "assert '--output-schema' in args and '-o' in args and '--json' in args\n"
        "out_path = Path(args[args.index('-o') + 1])\n"
        "prompt = sys.stdin.read()\n"
        "assert 'codex-payload' in prompt\n"
        "out_path.write_text(json.dumps({'answer': 'from-codex', 'score': 99}), encoding='utf-8')\n"
        "print(json.dumps({'type': 'thread.started', 'thread_id': 'codex-thr-1'}))\n"
        "print(json.dumps({'type': 'item.completed', 'item': {'type': 'agent_message', 'text': '{\"answer\":\"from-codex\",\"score\":99}'}}))\n"
        "print(json.dumps({'type': 'turn.completed', 'usage': {'input_tokens': 120, 'cached_input_tokens': 20, 'output_tokens': 30}}))\n",
        encoding="utf-8",
    )
    fake_codex.chmod(fake_codex.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("LOOP_CODEX_BINARY", str(fake_codex))
    monkeypatch.setenv("LOOP_CODEX_ROLES", "coder,reviewer")
    monkeypatch.delenv("LOOP_DSH_ROLES", raising=False)

    worker = AgyWorker(tmp_path / "run", timeout=30)
    result, metadata = worker.run("coder", {"note": "codex-payload"}, DummyReply, isolated=True)
    assert result == DummyReply(answer="from-codex", score=99)
    assert metadata["backend"] == "codex"
    assert metadata["thread_id"] == "codex-thr-1"
    assert metadata["usage"]["total_tokens"] == 150
    assert (Path(metadata["directory"]) / "result.json").is_file()


def test_agy_worker_codex_escalates_to_agy_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    fail_codex = tmp_path / "fail-codex"
    fail_codex.write_text("#!/bin/sh\necho 'codex boom' >&2\nexit 1\n", encoding="utf-8")
    fail_codex.chmod(fail_codex.stat().st_mode | stat.S_IEXEC)

    fake_agy = tmp_path / "fake-agy"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json\n"
        "print(json.dumps({'conversation_id': 'agy-fb-1', 'status': 'SUCCESS', 'structured_output': {'answer': 'agy-rescue', 'score': 7}}))\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)

    monkeypatch.setenv("LOOP_CODEX_BINARY", str(fail_codex))
    monkeypatch.setenv("LOOP_CODEX_ROLES", "coder")
    monkeypatch.setenv("LOOP_AGY_BINARY", str(fake_agy))
    monkeypatch.delenv("LOOP_DSH_ROLES", raising=False)

    worker = AgyWorker(tmp_path / "run", timeout=30)
    result, metadata = worker.run("coder", {"note": "rescue-me"}, DummyReply, isolated=True)
    assert result == DummyReply(answer="agy-rescue", score=7)
    assert metadata["thread_id"] == "agy-fb-1"
    assert any(e.get("escalated_to") == "agy" for e in metadata["failover_history"])


def test_agy_worker_cleans_up_only_exact_uuid_after_exit(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from loop_research.workers import _cleanup_agy_conversation
    clean_log = tmp_path / "clean_calls.log"
    uuid_val = "12345678-1234-4123-8123-123456789abc"

    fake_agy = tmp_path / "fake-agy"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        f"log = open({str(clean_log)!r}, 'a')\n"
        "if len(sys.argv) >= 3 and sys.argv[1] == 'conversations' and sys.argv[2] == 'clean':\n"
        "    log.write(' '.join(sys.argv[1:]) + '\\n')\n"
        "    log.close()\n"
        "    sys.exit(0)\n"
        f"print(json.dumps({{'conversation_id': {uuid_val!r}, 'status': 'SUCCESS', 'structured_output': {{'answer': 'ok', 'score': 9}}}}))\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("LOOP_AGY_BINARY", str(fake_agy))
    monkeypatch.delenv("LOOP_KEEP_AGY_CONVERSATIONS", raising=False)
    monkeypatch.delenv("LOOP_DSH_ROLES", raising=False)
    monkeypatch.delenv("LOOP_CODEX_ROLES", raising=False)

    worker = AgyWorker(tmp_path / "run", timeout=30)
    result, metadata = worker.run("planner", {"note": "hi"}, DummyReply, isolated=True)
    assert result == DummyReply(answer="ok", score=9)
    assert metadata["thread_id"] == uuid_val
    assert clean_log.read_text(encoding="utf-8").strip() == f"conversations clean --yes {uuid_val}"

    # Rejects non-UUID values and respects LOOP_KEEP_AGY_CONVERSATIONS=1
    assert _cleanup_agy_conversation(str(fake_agy), "--older-than 1d") is False
    assert _cleanup_agy_conversation(str(fake_agy), "not-a-uuid") is False
    monkeypatch.setenv("LOOP_KEEP_AGY_CONVERSATIONS", "1")
    assert _cleanup_agy_conversation(str(fake_agy), uuid_val) is False


def test_dsh_env_file_expands_tilde_home_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    from loop_research.workers import _load_dsh_env_file
    fake_home = tmp_path / "home"
    (fake_home / ".dsh").mkdir(parents=True)
    (fake_home / ".dsh" / ".env").write_text("export DEEPSEEK_API_KEY='sk-tilde-ok'\n", encoding="utf-8")
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setenv("LOOP_DSH_ENV_FILE", "~/.dsh/.env")
    loaded = _load_dsh_env_file()
    assert loaded.get("DEEPSEEK_API_KEY") == "sk-tilde-ok"


def test_agy_worker_fails_over_on_invalid_json_and_skips_cooled_bucket(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    calls_log = tmp_path / "calls.log"
    health_file = tmp_path / "model_health.json"
    fake_agy = tmp_path / "fake-agy-failover"
    fake_agy.write_text(
        "#!/usr/bin/env python3\n"
        "import json, sys\n"
        "from pathlib import Path\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['conversations', 'clean']:\n"
        "    sys.exit(0)\n"
        "model = args[args.index('--model') + 1] if '--model' in args else 'none'\n"
        f"with open({str(calls_log)!r}, 'a', encoding='utf-8') as f: f.write(model + '\\n')\n"
        "if model == 'gemini-4-neon-medium':\n"
        "    print(json.dumps({'status': 'SUCCESS', 'response': '{truncated_json'}))\n"
        "    sys.exit(0)\n"
        "if model == 'gemini-4-hydrogen-medium':\n"
        "    sys.stderr.write('RESOURCE_EXHAUSTED (code 429): Individual quota reached. Resets in 20m.\\n')\n"
        "    sys.exit(1)\n"
        "if model == 'gemini-4-flash':\n"
        "    raise AssertionError('Should have skipped same cooled gemini_bucket model!')\n"
        "print(json.dumps({'status': 'SUCCESS', 'structured_output': {'answer': 'recovered', 'score': 77}}))\n",
        encoding="utf-8",
    )
    fake_agy.chmod(fake_agy.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("LOOP_AGY_BINARY", str(fake_agy))
    monkeypatch.setenv("LOOP_AGY_HEALTH_FILE", str(health_file))
    monkeypatch.setenv("LOOP_AGY_MODEL", "gemini-4-neon-medium")
    monkeypatch.setenv("LOOP_AGY_FALLBACK_MODELS", "gemini-4-hydrogen-medium,gemini-4-flash,claude-sonnet-5-5-medium")
    monkeypatch.delenv("LOOP_DSH_ROLES", raising=False)
    monkeypatch.delenv("LOOP_CODEX_ROLES", raising=False)

    worker = AgyWorker(tmp_path / "run", timeout=30)
    result, metadata = worker.run("planner", {"note": "failover"}, DummyReply, isolated=True)
    assert result == DummyReply(answer="recovered", score=77)
    assert metadata["model_actual"] == "claude-sonnet-5-5-medium"
    called = calls_log.read_text(encoding="utf-8").splitlines()
    assert called == ["gemini-4-neon-medium", "gemini-4-hydrogen-medium", "claude-sonnet-5-5-medium"]
    assert "gemini-4-flash" not in called
    health = json.loads(health_file.read_text(encoding="utf-8"))
    assert "gemini_bucket" in health.get("buckets", {})
