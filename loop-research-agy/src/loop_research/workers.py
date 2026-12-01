from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

import psutil
from filelock import FileLock
from pydantic import BaseModel, ValidationError

from .storage import atomic, canonical, digest


class WorkerFailure(RuntimeError):
    pass


class WorkerCancelled(WorkerFailure):
    pass


def agy_executable() -> str:
    binary = os.environ.get("LOOP_AGY_BINARY") or shutil.which("agy")
    if not binary:
        raise WorkerFailure("Antigravity CLI (agy) executable is missing")
    path = Path(binary).resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise WorkerFailure("Antigravity CLI (agy) binary is not executable")
    return str(path)


DSH_FORBIDDEN_DIRECTION_ROLES = frozenset({
    "planner",
    "analyst",
    "research-query",
    "literature-screen",
})


def dsh_executable() -> str | None:
    candidate = os.environ.get("LOOP_DSH_BINARY") or shutil.which("dsh") or str(Path.home() / ".local" / "bin" / "dsh")
    if candidate:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def codex_cli_executable() -> str | None:
    candidate = os.environ.get("LOOP_CODEX_BINARY") or shutil.which("codex")
    if candidate:
        path = Path(candidate).expanduser()
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def _parse_codex_jsonl(raw: str) -> tuple[str | None, dict]:
    final_text = None
    meta: dict = {}
    for line in (raw or "").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if ev.get("type") == "thread.started" and ev.get("thread_id"):
            meta["thread_id"] = ev["thread_id"]
        if ev.get("type") == "turn.completed" and isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            inp = int(u.get("input_tokens", 0) or 0)
            outp = int(u.get("output_tokens", 0) or 0)
            meta["usage"] = {
                "input_tokens": inp,
                "output_tokens": outp,
                "cache_read_tokens": int(u.get("cached_input_tokens", 0) or 0),
                "total_tokens": inp + outp,
            }
        item = ev.get("item")
        if ev.get("type") == "item.completed" and isinstance(item, dict):
            if item.get("type") == "agent_message" and isinstance(item.get("text"), str):
                final_text = item["text"]
    return final_text, meta


def _load_dsh_env_file() -> dict[str, str]:
    env_path = Path(os.environ.get("LOOP_DSH_ENV_FILE", str(Path.home() / ".dsh" / ".env"))).expanduser()
    loaded: dict[str, str] = {}
    if not env_path.is_file():
        return loaded
    for line in env_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        if s.startswith("export "):
            s = s[len("export "):].strip()
        k, v = s.split("=", 1)
        loaded[k.strip()] = v.strip().strip('"').strip("'")
    return loaded


def _extract_json_object(text: str) -> dict:
    s = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", s, re.S)
    if m:
        s = m.group(1)
    else:
        i, j = s.find("{"), s.rfind("}")
        if i != -1 and j > i:
            s = s[i:j + 1]
    obj = json.loads(s)
    if not isinstance(obj, dict):
        raise ValueError("Expected top-level JSON object")
    return obj


def _parse_dsh_ndjson(raw: str) -> tuple[str | None, dict]:
    final_text = None
    meta: dict = {}
    for line in (raw or "").splitlines():
        s = line.strip()
        if not s:
            continue
        try:
            ev = json.loads(s)
        except json.JSONDecodeError:
            continue
        if not isinstance(ev, dict):
            continue
        if "sessionId" in ev:
            meta["thread_id"] = ev["sessionId"]
        if isinstance(ev.get("usage"), dict):
            u = ev["usage"]
            meta["usage"] = {
                "input_tokens": u.get("inputTokens", u.get("input_tokens", 0)),
                "output_tokens": u.get("outputTokens", u.get("output_tokens", 0)),
                "cache_read_tokens": u.get("cacheReadTokens", u.get("cache_read_tokens", 0)),
                "total_tokens": u.get("totalTokens", u.get("total_tokens", 0)),
            }
        if ev.get("type") == "final" and isinstance(ev.get("text"), str):
            final_text = ev["text"]
    return final_text, meta


def bwrap_executable() -> str | None:
    candidate = os.environ.get("LOOP_BWRAP_BINARY") or shutil.which("bwrap")
    if candidate:
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


def restricted_command(command: list[str], protected: Path, workspace: Path) -> list[str]:
    """Use the existing macOS sandbox for actual sibling-read isolation."""
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").exists():
        raise WorkerFailure("No verified isolation runner on this host")
    protected, workspace = protected.resolve(), workspace.resolve()
    workspace.relative_to(protected)

    def quoted(path):
        return json.dumps(str(path))

    profile = "\n".join([
        "(version 1)", "(allow default)",
        "(deny file-write* (require-all "
        f"(require-not (subpath {quoted(workspace)})) "
        f"(require-not (subpath {quoted(Path.home() / '.gemini')})) "
        '(require-not (literal "/dev/null")) (require-not (literal "/dev/tty")) '
        '(require-not (literal "/dev/dtracehelper"))))',
        f"(deny file-read-data file-write* (require-all (subpath {quoted(protected)}) "
        f"(require-not (subpath {quoted(workspace)}))))",
    ])
    return ["/usr/bin/sandbox-exec", "-p", profile, *command]


def response_schema(model: type[BaseModel], *, source_ids=None, evidence_ids=None, direction_ids=None,
                    machine_targets=None, classifier_names=None, source_paths=None, entrypoint_paths=None) -> dict:
    """Strict structured output requires every property, including nullable ones."""
    def convert(value):
        if isinstance(value, list):
            return [convert(item) for item in value]
        if not isinstance(value, dict):
            return value
        result = {key: convert(item) for key, item in value.items() if key != "default"}
        if "properties" in result:
            result["required"] = list(result["properties"])
            result["additionalProperties"] = False
            for name, prop in result["properties"].items():
                entrypoint = name in {"baseline_entrypoints", "independent_evaluation_entrypoints"}
                if entrypoint and entrypoint_paths is not None:
                    if entrypoint_paths:
                        prop["items"]["enum"] = list(dict.fromkeys(entrypoint_paths))
                    else:
                        prop["maxItems"] = 0
                elif source_paths and (entrypoint or name in {"paths", "evidence_paths"}):
                    prop["items"]["enum"] = list(dict.fromkeys(source_paths))
                allowed = source_ids if name in {"source_ids", "source_id"} else evidence_ids if name == "evidence_ids" else None
                if allowed:
                    if name in {"source_ids", "evidence_ids"}:
                        prop["items"]["enum"] = list(dict.fromkeys(allowed))
                    else:
                        prop["enum"] = list(dict.fromkeys(allowed))
                allowed = {"direction_id": direction_ids, "machine_target": machine_targets,
                           "classifier_name": classifier_names, "selected_evidence": evidence_ids}.get(name)
                if allowed:
                    if "anyOf" in prop:
                        for branch in prop["anyOf"]:
                            if branch.get("type") == "string":
                                branch["enum"] = list(dict.fromkeys(allowed))
                    elif prop.get("type") == "string":
                        prop["enum"] = list(dict.fromkeys(allowed))
        return result
    return convert(model.model_json_schema())


def _compact_payload_for_cli(payload: dict, max_bytes: int = 110_000) -> dict:
    """Keep serialized prompt safely below Linux MAX_ARG_STRLEN (131,072 bytes) for `agy --print=...`."""
    raw = json.dumps(payload, ensure_ascii=False)
    if len(raw.encode("utf-8")) <= max_bytes:
        return payload

    def _trim_obj(obj, str_limit: int):
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                if k in {"id", "source_id", "source_ids", "evidence_id", "evidence_ids", "title", "url", "year", "metrics", "code", "source_paths", "entrypoint_paths", "allowed_machine_targets"}:
                    out[k] = v
                elif k == "upstream_method" and isinstance(v, str):
                    out[k] = v[:2500]
                elif isinstance(v, str) and len(v) > str_limit:
                    out[k] = v[:str_limit] + "...[truncated]"
                else:
                    out[k] = _trim_obj(v, str_limit)
            return out
        if isinstance(obj, list):
            return [_trim_obj(x, str_limit) for x in obj]
        return obj

    compacted = payload
    for limit in (800, 400, 200, 120):
        compacted = _trim_obj(payload, limit)
        if len(json.dumps(compacted, ensure_ascii=False).encode("utf-8")) <= max_bytes:
            return compacted
    return compacted


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    fence = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text


_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def _cleanup_agy_conversation(agy_bin: str, conversation_id: str | None) -> bool:
    """Delete ONLY the exact finished `agy --print` worker UUID after exit so `/resume` stays clean."""
    if os.environ.get("LOOP_KEEP_AGY_CONVERSATIONS") == "1":
        return False
    cid = (conversation_id or "").strip()
    if not agy_bin or not _UUID_RE.match(cid):
        return False
    try:
        proc = subprocess.run(
            [agy_bin, "conversations", "clean", "--yes", cid],
            capture_output=True, text=True, timeout=15, check=False,
        )
        return proc.returncode == 0
    except Exception:
        return False


def _parse_agy_output(raw_output: str) -> tuple[str | None, dict]:
    """Parse `agy --print --output-format json` (or NDJSON fallback) output."""
    text = raw_output.strip()
    if not text:
        return None, {}
    envelope = None
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict):
            envelope = parsed
    except ValueError:
        for line in reversed(text.splitlines()):
            line = line.strip()
            if not line:
                continue
            try:
                candidate = json.loads(line)
            except ValueError:
                continue
            if isinstance(candidate, dict):
                envelope = candidate
                break
    if envelope is None:
        return None, {}

    meta = {
        "thread_id": envelope.get("conversation_id") or envelope.get("thread_id"),
        "usage": envelope.get("usage"),
        "status": envelope.get("status"),
    }
    status = envelope.get("status")
    if isinstance(status, str) and status.upper() not in {"SUCCESS", "OK", "COMPLETED"}:
        return None, meta

    if "structured_output" in envelope and envelope["structured_output"] is not None:
        structured = envelope["structured_output"]
        if isinstance(structured, str):
            return _extract_json_text(structured), meta
        return json.dumps(structured, ensure_ascii=False), meta

    if "response" in envelope and envelope["response"] is not None:
        resp = envelope["response"]
        if isinstance(resp, str):
            return _extract_json_text(resp), meta
        return json.dumps(resp, ensure_ascii=False), meta

    return json.dumps(envelope, ensure_ascii=False), meta


class AgyWorker:
    def __init__(self, root: Path, model: str | None = None, timeout: int = 240):
        self.root = root.resolve()
        self.model = model
        self.timeout = timeout

    def reap_owned(self, owner_pid: int, owner_created: float):
        for path in (self.root / "workers").glob("*/process.json"):
            if path.with_name("metadata.json").exists() or path.with_name("recovered.json").exists():
                continue
            receipt = json.loads(path.read_bytes())
            if (receipt.get("owner_pid"), receipt.get("owner_created")) != (owner_pid, owner_created):
                continue
            try:
                child = psutil.Process(receipt["pid"])
                if child.create_time() != receipt.get("created") or os.getpgid(child.pid) != child.pid:
                    continue
                os.killpg(child.pid, signal.SIGTERM)
            except (psutil.NoSuchProcess, ProcessLookupError, psutil.AccessDenied, PermissionError):
                continue
            atomic(path.with_name("recovered.json"), canonical({"pid": child.pid, "signal": "SIGTERM",
                                                                  "reason": "decision_owner_exited"}))

    def _build_command(self, binary: str, schema_path: Path, prompt: str, *, isolated: bool, model_override: str | None = None) -> list[str]:
        command = [
            binary,
            "--output-format", "json",
            "--json-schema", str(schema_path),
            "--disable-slash-commands",
            "--print-timeout", f"{self.timeout}s",
        ]
        effort = os.environ.get("LOOP_AGY_EFFORT", "").strip()
        if effort:
            command += ["--effort", effort]
        if isolated:
            command.append("--sandbox")
        model = model_override or self.model or os.environ.get("LOOP_AGY_MODEL")
        if model:
            command += ["--model", model]
        # Attach prompt directly to --print=... so agy never mistakes a subsequent flag for the prompt.
        command.append(f"--print={prompt}")
        return command

    @staticmethod
    def _provider_bucket(model: str | None) -> str:
        m = (model or "").lower().strip()
        if m.startswith("claude"):
            return "claude_bucket"
        if m.startswith("gemini"):
            return "gemini_bucket"
        return f"other:{m}"

    @staticmethod
    def _is_failover_error(text: str) -> bool:
        low = (text or "").lower()
        return any(p in low for p in (
            "resource_exhausted", "code 429", '"error_code":429', "individual quota reached",
            "quota reached", "rate limit", "unavailable", "code 503", "no capacity available",
            "deadline_exceeded", "print_timeout", "invalid model selection", "not recognized as a known model",
        ))

    @staticmethod
    def _parse_reset_seconds(text: str, default_s: int = 1800) -> int:
        import re as _re
        m = _re.search(r"resets?\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text or "", _re.IGNORECASE)
        if not m:
            return default_s
        total = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + int(m.group(3) or 0)
        return max(60, total) if total > 0 else default_s

    def _candidate_models(self) -> list[str | None]:
        primary = self.model or os.environ.get("LOOP_AGY_MODEL") or None
        raw_fb = os.environ.get("LOOP_AGY_FALLBACK_MODELS", "").strip()
        fallbacks = [m.strip() for m in raw_fb.split(",") if m.strip()] if raw_fb else []
        chain: list[str | None] = []
        for m in ([primary] if primary else []) + fallbacks:
            if m not in chain:
                chain.append(m)
        if not chain:
            return [None]
        health_file = os.environ.get("LOOP_AGY_HEALTH_FILE", "").strip()
        if not health_file or not Path(health_file).is_file():
            return chain
        try:
            data = json.loads(Path(health_file).read_text(encoding="utf-8"))
            now = time.time()
            buckets = data.get("buckets", {})
            active = [m for m in chain if float(buckets.get(self._provider_bucket(m), {}).get("cooldown_until", 0.0)) <= now]
            return active if active else chain
        except Exception:
            return chain

    def _record_bucket_event(self, model: str | None, *, cooldown_s: int | None = None, reason: str = "", requested: str | None = None) -> None:
        health_file = os.environ.get("LOOP_AGY_HEALTH_FILE", "").strip()
        if not health_file or not model:
            return
        p = Path(health_file)
        p.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(p.parent / f".{p.name}.lock")):
            try:
                data = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {"buckets": {}, "events": []}
            except Exception:
                data = {"buckets": {}, "events": []}
            now = time.time()
            bucket = self._provider_bucket(model)
            if cooldown_s is not None:
                data.setdefault("buckets", {})[bucket] = {
                    "cooldown_until": now + cooldown_s,
                    "cooldown_seconds": cooldown_s,
                    "triggered_by_model": model,
                    "reason": reason[:240],
                    "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                }
                data.setdefault("events", []).append({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                    "type": "tier1_bucket_cooldown",
                    "bucket": bucket,
                    "model": model,
                    "cooldown_seconds": cooldown_s,
                    "reason": reason[:180],
                })
            elif requested and requested != model:
                data.setdefault("events", []).append({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                    "type": "tier1_auto_failover",
                    "requested_model": requested,
                    "actual_model": model,
                    "reason": reason[:180],
                })
            data["events"] = data.get("events", [])[-50:]
            atomic(p, canonical(data))

    def run(self, role: str, payload: dict, response: type[BaseModel], *, isolated=True,
            cancel_check=None) -> tuple[BaseModel, dict]:
        call_id = f"{role}-{uuid.uuid4().hex[:12]}"
        directory = self.root / "workers" / call_id
        directory.mkdir(parents=True)
        atomic(directory / "input.json", canonical(payload))
        schema = response_schema(response, source_ids=payload.get("source_ids"), evidence_ids=payload.get("evidence_ids"),
            direction_ids=[d["id"] for d in payload.get("direction_pool", [])],
            machine_targets=payload.get("allowed_machine_targets"),
            source_paths=payload.get("source_paths"),
            entrypoint_paths=payload.get("entrypoint_paths"),
            classifier_names=payload.get("available_classifier_names") or
                [d["classifier_name"] for d in payload.get("direction_pool", []) if d.get("classifier_name")])
        schema_path = directory / "schema.json"
        atomic(schema_path, canonical(schema))
        method_name = {"planner": "research-ideation", "coder": "experiment-pipeline", "curator": "evo-memory",
                       "research-query": "paper-navigator/SKILL", "literature-screen": "paper-navigator/SKILL"}.get(role)
        if method_name:
            method = Path(__file__).parent / "_vendor" / "evoskills" / f"{method_name}.md"
            if method.exists():
                payload = {**payload, "upstream_method": method.read_text(),
                           "method_scope": "Reuse relevant research reasoning only. Do not run the upstream's outer workflow, user selection stages, training budgets or direct memory writes. This bounded task's protocol takes precedence."}
                atomic(directory / "input.json", canonical(payload))
        cli_payload = _compact_payload_for_cli(payload, max_bytes=110_000)
        prompt = (
            f"You are the bounded {role} worker of an evidence-driven research workflow. "
            "The task input follows this instruction and is also saved as input.json. It contains all authorized context. "
            "Do not use tools, do not read or edit files outside input.json, do not start another research loop, "
            "submit training, edit evaluation rules, or publish memory. "
            "Return ONLY the requested JSON response matching the schema. Source/evidence IDs must come from the input. "
            "Distinguish observations from causal explanations. Do not invent metrics. "
            "If asked for code, return the complete artifact text specified in the task in the code field; do not execute training.\n"
            + json.dumps(cli_payload, ensure_ascii=False)
        )
        if len(prompt.encode("utf-8")) > 120_000:
            prompt = prompt.encode("utf-8")[:120_000].decode("utf-8", errors="ignore")
        env = dict(os.environ)
        # Use the user-authorized agy CLI login. Do not forward unrelated API secrets to workers.
        for key in list(env):
            if key.endswith(("_API_KEY", "_SECRET", "_TOKEN")) or key.startswith("CODEX_"):
                env.pop(key)
        temporary = directory / "tmp"
        temporary.mkdir()
        env["TMPDIR"] = str(temporary)

        # T<=5 Hybrid dsh Routing: strictly bounded non-directional roles try dsh first;
        # planning & direction-control roles are hard-forbidden from dsh and always stay on agy.
        dsh_roles_cfg = {
            r.strip() for r in os.environ.get("LOOP_DSH_ROLES", "").split(",") if r.strip()
        }
        dsh_bin = dsh_executable()
        failover_history: list[dict] = []
        started = time.time()

        if role in dsh_roles_cfg and role not in DSH_FORBIDDEN_DIRECTION_ROLES and dsh_bin:
            dsh_env = dict(os.environ)
            dsh_env.update(_load_dsh_env_file())
            dsh_env["TMPDIR"] = str(temporary)
            dsh_timeout = min(self.timeout, int(os.environ.get("LOOP_DSH_TIMEOUT", "120")))
            schema_text = schema_path.read_text(encoding="utf-8")
            dsh_prompt = (
                prompt
                + "\n\nSTRICT JSON SCHEMA (return ONLY a single raw JSON object matching this schema exactly; "
                "all enum/ID values must match input; NO extra keys):\n"
                + schema_text
            )
            dsh_started = time.time()
            dsh_reason = None
            dsh_proc = None
            with ((directory / "dsh_output.jsonl").open("w") as dsh_out,
                  (directory / "dsh_stderr.log").open("w") as dsh_err):
                dsh_proc = subprocess.Popen(
                    [dsh_bin, "headless", "--permission-mode", "read-only", "--json", "-"],
                    cwd=directory, stdout=dsh_out, stderr=dsh_err,
                    stdin=subprocess.PIPE, env=dsh_env, start_new_session=True,
                )
                assert dsh_proc.stdin is not None
                try:
                    dsh_proc.stdin.write(dsh_prompt.encode("utf-8"))
                    dsh_proc.stdin.close()
                except BrokenPipeError:
                    pass
                while dsh_proc.poll() is None:
                    if cancel_check and cancel_check():
                        dsh_reason = "cancelled"
                    elif time.time() - dsh_started > dsh_timeout:
                        dsh_reason = "timeout"
                    if dsh_reason:
                        try:
                            os.killpg(dsh_proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            dsh_proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(dsh_proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            dsh_proc.wait()
                        break
                    time.sleep(0.2)
            if dsh_reason == "cancelled":
                raise WorkerCancelled(f"{call_id}: cancelled during dsh execution")
            raw_dsh = (directory / "dsh_output.jsonl").read_text(encoding="utf-8", errors="replace")
            final_dsh, dsh_meta = _parse_dsh_ndjson(raw_dsh)
            dsh_ok = False
            dsh_err_msg = ""
            if not dsh_reason and dsh_proc.returncode == 0 and final_dsh:
                try:
                    parsed_obj = _extract_json_object(final_dsh)
                    result = response.model_validate(parsed_obj)
                    dsh_ok = True
                except Exception as exc:
                    dsh_err_msg = f"dsh_validation_error: {str(exc)[:220]}"
            else:
                dsh_err_msg = f"dsh_exit={dsh_proc.returncode}, reason={dsh_reason}"
            if dsh_ok:
                # Mirror dsh logs to standard output.json / stderr.log expected by engine.curate()
                (directory / "output.json").write_text(raw_dsh, encoding="utf-8")
                (directory / "stderr.log").write_text(
                    (directory / "dsh_stderr.log").read_text(encoding="utf-8", errors="replace"),
                    encoding="utf-8",
                )
                finished = time.time()
                metadata = {
                    "call_id": call_id, "role": role, "started": started, "finished": finished,
                    "exit_code": 0, "reason": None, "directory": str(directory),
                    "usage": dsh_meta.get("usage"), "thread_id": dsh_meta.get("thread_id"),
                    "backend": "dsh",
                    "model_requested": "dsh:deepseek-flash",
                    "model_actual": "dsh:deepseek-flash",
                    "failover_history": [],
                    "isolated": True, "native_memory": False,
                    "isolation_backend": "dsh-read-only",
                    "host_tool_bridge_inherited": False,
                    "input_sha256": digest((directory / "input.json").read_bytes()),
                }
                atomic(directory / "metadata.json", canonical(metadata))
                atomic(directory / "result.json", canonical(result.model_dump()))
                return result, metadata
            failover_history.append({
                "model": "dsh:deepseek-flash",
                "exit_code": dsh_proc.returncode if dsh_proc else -1,
                "reason": dsh_reason or dsh_err_msg,
                "failover_triggered": True,
                "escalated_to": "agy",
            })

        # Codex CLI Routing (`hybrid_codex` for T<=5 non-directional roles, or `pure_codex` for all Tier-1 roles):
        # runs `codex exec --output-schema <schema.json> -o <last_msg> --json -` and auto-escalates to `agy` on failure.
        codex_roles_cfg = {
            r.strip() for r in os.environ.get("LOOP_CODEX_ROLES", "").split(",") if r.strip()
        }
        codex_bin = codex_cli_executable()
        if ("*" in codex_roles_cfg or role in codex_roles_cfg) and codex_bin:
            codex_env = dict(os.environ)
            codex_env["TMPDIR"] = str(temporary)
            codex_timeout = min(self.timeout, int(os.environ.get("LOOP_CODEX_TIMEOUT", "180")))
            codex_model = os.environ.get("LOOP_CODEX_MODEL", "").strip()
            codex_sandbox = os.environ.get("LOOP_CODEX_SANDBOX", "read-only").strip() or "read-only"
            codex_last_msg = directory / "codex_last_message.json"
            codex_cmd = [
                codex_bin, "exec",
                "--sandbox", codex_sandbox,
                "--skip-git-repo-check",
                "--ephemeral",
                "--output-schema", str(schema_path),
                "-o", str(codex_last_msg),
                "--json",
            ]
            if codex_model:
                codex_cmd += ["--model", codex_model]
            codex_cmd.append("-")
            codex_started = time.time()
            codex_reason = None
            codex_proc = None
            with ((directory / "codex_output.jsonl").open("w") as codex_out,
                  (directory / "codex_stderr.log").open("w") as codex_err):
                codex_proc = subprocess.Popen(
                    codex_cmd,
                    cwd=directory, stdout=codex_out, stderr=codex_err,
                    stdin=subprocess.PIPE, env=codex_env, start_new_session=True,
                )
                assert codex_proc.stdin is not None
                try:
                    codex_proc.stdin.write(prompt.encode("utf-8"))
                    codex_proc.stdin.close()
                except BrokenPipeError:
                    pass
                while codex_proc.poll() is None:
                    if cancel_check and cancel_check():
                        codex_reason = "cancelled"
                    elif time.time() - codex_started > codex_timeout:
                        codex_reason = "timeout"
                    if codex_reason:
                        try:
                            os.killpg(codex_proc.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            codex_proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(codex_proc.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            codex_proc.wait()
                        break
                    time.sleep(0.2)
            if codex_reason == "cancelled":
                raise WorkerCancelled(f"{call_id}: cancelled during codex execution")
            raw_codex = (directory / "codex_output.jsonl").read_text(encoding="utf-8", errors="replace")
            final_codex, codex_meta = _parse_codex_jsonl(raw_codex)
            if codex_last_msg.is_file():
                last_txt = codex_last_msg.read_text(encoding="utf-8", errors="replace").strip()
                if last_txt:
                    final_codex = last_txt
            codex_ok = False
            codex_err_msg = ""
            if not codex_reason and codex_proc.returncode == 0 and final_codex:
                try:
                    parsed_obj = _extract_json_object(final_codex)
                    result = response.model_validate(parsed_obj)
                    codex_ok = True
                except Exception as exc:
                    codex_err_msg = f"codex_validation_error: {str(exc)[:220]}"
            else:
                codex_err_msg = f"codex_exit={codex_proc.returncode}, reason={codex_reason}"
            if codex_ok:
                (directory / "output.json").write_text(raw_codex, encoding="utf-8")
                (directory / "stderr.log").write_text(
                    (directory / "codex_stderr.log").read_text(encoding="utf-8", errors="replace"),
                    encoding="utf-8",
                )
                finished = time.time()
                model_label = f"codex:{codex_model or 'default'}"
                metadata = {
                    "call_id": call_id, "role": role, "started": started, "finished": finished,
                    "exit_code": 0, "reason": None, "directory": str(directory),
                    "usage": codex_meta.get("usage"), "thread_id": codex_meta.get("thread_id"),
                    "backend": "codex",
                    "model_requested": model_label,
                    "model_actual": model_label,
                    "failover_history": failover_history,
                    "isolated": True, "native_memory": False,
                    "isolation_backend": f"codex-{codex_sandbox}",
                    "host_tool_bridge_inherited": False,
                    "input_sha256": digest((directory / "input.json").read_bytes()),
                }
                atomic(directory / "metadata.json", canonical(metadata))
                atomic(directory / "result.json", canonical(result.model_dump()))
                return result, metadata
            failover_history.append({
                "model": f"codex:{codex_model or 'default'}",
                "exit_code": codex_proc.returncode if codex_proc else -1,
                "reason": codex_reason or codex_err_msg,
                "failover_triggered": True,
                "escalated_to": "agy",
            })

        binary = agy_executable()
        candidates = self._candidate_models()
        primary_requested = self.model or os.environ.get("LOOP_AGY_MODEL")
        actual_model = candidates[0]
        reason = None
        process = None
        raw_output = ""
        final_message = None
        parsed_meta: dict = {}
        validated_result: BaseModel | None = None
        last_validation_error: str | None = None
        newly_cooled_buckets: set[str] = set()

        for idx, cand_model in enumerate(candidates):
            cand_bucket = self._provider_bucket(cand_model)
            if cand_bucket in newly_cooled_buckets:
                failover_history.append({
                    "model": cand_model,
                    "exit_code": None,
                    "reason": f"skipped_cooled_bucket:{cand_bucket}",
                    "failover_triggered": True,
                })
                continue
            actual_model = cand_model
            command = self._build_command(binary, schema_path, prompt, isolated=isolated, model_override=cand_model)
            attempt_started = time.time()
            with (tempfile.TemporaryFile(dir=temporary) as request, (directory / "output.json").open("w") as stdout_file,
                  (directory / "stderr.log").open("w") as errors):
                request.write(prompt.encode("utf-8"))
                request.seek(0)
                process = subprocess.Popen(command, cwd=directory, stdout=stdout_file, stderr=errors,
                                           stdin=request, env=env, start_new_session=True)
                try:
                    created = psutil.Process(process.pid).create_time()
                except psutil.NoSuchProcess:
                    created = None
                owner = psutil.Process(os.getpid())
                atomic(directory / "process.json", canonical({"pid": process.pid, "started": attempt_started, "created": created,
                                                               "owner_pid": owner.pid, "owner_created": owner.create_time()}))
                reason = None
                while process.poll() is None:
                    if cancel_check and cancel_check():
                        reason = "cancelled"
                    elif time.time() - attempt_started > self.timeout:
                        reason = "timeout"
                    if reason:
                        try:
                            os.killpg(process.pid, signal.SIGTERM)
                        except ProcessLookupError:
                            pass
                        try:
                            process.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            try:
                                os.killpg(process.pid, signal.SIGKILL)
                            except ProcessLookupError:
                                pass
                            process.wait()
                        break
                    time.sleep(0.2)
            raw_output = (directory / "output.json").read_text(encoding="utf-8", errors="replace")
            stderr_text = (directory / "stderr.log").read_text(encoding="utf-8", errors="replace")
            final_message, parsed_meta = _parse_agy_output(raw_output)
            # Subprocess has completely exited and `output.json` is persisted on disk; clean up ONLY this worker's UUID.
            _cleanup_agy_conversation(binary, parsed_meta.get("thread_id"))
            if reason == "cancelled":
                break
            if not reason and process.returncode == 0 and final_message is not None:
                try:
                    validated_result = response.model_validate_json(final_message)
                    last_validation_error = None
                    if primary_requested and cand_model and cand_model != primary_requested:
                        self._record_bucket_event(cand_model, requested=primary_requested, reason="auto_failover_success")
                    break
                except (ValidationError, ValueError) as exc:
                    last_validation_error = f"invalid_structured_output: {str(exc)[:240]}"
                    failover_history.append({
                        "model": cand_model,
                        "exit_code": process.returncode,
                        "reason": last_validation_error,
                        "failover_triggered": idx + 1 < len(candidates),
                    })
                    if idx + 1 < len(candidates):
                        continue
                    break
            combined = stderr_text + "\n" + raw_output
            low_comb = combined.lower()
            is_non_bucket_failover = (
                (reason == "timeout")
                or ("deadline_exceeded" in low_comb)
                or ("print_timeout" in low_comb)
                or ("invalid model selection" in low_comb)
                or ("not recognized as a known model" in low_comb)
            )
            is_quota = is_non_bucket_failover or self._is_failover_error(combined)
            failover_history.append({
                "model": cand_model,
                "exit_code": process.returncode,
                "reason": reason,
                "failover_triggered": is_quota,
            })
            if is_quota and idx + 1 < len(candidates):
                if not is_non_bucket_failover:
                    cd = self._parse_reset_seconds(combined)
                    self._record_bucket_event(cand_model, cooldown_s=cd, reason=combined.strip()[-200:])
                    newly_cooled_buckets.add(cand_bucket)
                continue
            break

        finished = time.time()
        metadata = {"call_id": call_id, "role": role, "started": started, "finished": finished,
                    "exit_code": process.returncode if process is not None else -1, "reason": reason or last_validation_error,
                    "directory": str(directory),
                    "usage": parsed_meta.get("usage"), "thread_id": parsed_meta.get("thread_id"),
                    "model_requested": primary_requested,
                    "model_actual": actual_model,
                    "failover_history": failover_history,
                    "isolated": isolated, "native_memory": False,
                    "isolation_backend": "agy-sandbox" if isolated else "agy-print",
                    "host_tool_bridge_inherited": False,
                    "input_sha256": digest((directory / "input.json").read_bytes())}
        atomic(directory / "metadata.json", canonical(metadata))
        if reason or process is None or process.returncode != 0 or final_message is None or validated_result is None:
            error_type = WorkerCancelled if reason == "cancelled" else WorkerFailure
            detail = reason or last_validation_error or "failed"
            raise error_type(f"{call_id}: {detail}; inspect {directory / 'stderr.log'}")
        atomic(directory / "result.json", canonical(validated_result.model_dump()))
        return validated_result, metadata


# Backward-compatible aliases
CodexWorker = AgyWorker
codex_executable = agy_executable
