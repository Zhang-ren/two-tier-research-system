from __future__ import annotations

import json
import os
import re
import shutil
import time
import uuid
from pathlib import Path
from typing import Any

import httpx
from pydantic import BaseModel, ValidationError

from .storage import atomic, canonical, digest

DEFAULT_DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEFAULT_DEEPSEEK_MODEL = "deepseek-chat"
DEFAULT_MAX_RETRIES = 3


class WorkerFailure(RuntimeError):
    pass


class WorkerCancelled(WorkerFailure):
    pass


def deepseek_config(model_override: str | None = None) -> dict[str, str]:
    api_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
    if not api_key:
        raise WorkerFailure("DEEPSEEK_API_KEY environment variable is missing")
    base_url = os.environ.get("DEEPSEEK_BASE_URL", DEFAULT_DEEPSEEK_BASE_URL).strip().rstrip("/")
    model = (model_override or os.environ.get("DEEPSEEK_MODEL") or DEFAULT_DEEPSEEK_MODEL).strip()
    return {"api_key": api_key, "base_url": base_url, "model": model}


def bwrap_executable() -> str | None:
    candidate = os.environ.get("LOOP_BWRAP_BINARY") or shutil.which("bwrap")
    if candidate:
        path = Path(candidate)
        if path.is_file() and os.access(path, os.X_OK):
            return str(path)
    return None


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


def _extract_json_text(raw: str) -> str:
    text = raw.strip()
    # Strip optional reasoning blocks if a reasoning model emits them inline.
    text = re.sub(r"^<think>.*?</think>\s*", "", text, flags=re.DOTALL).strip()
    fence = re.match(r"^```(?:json)?\s*\n(.*?)\n```\s*$", text, flags=re.DOTALL)
    if fence:
        return fence.group(1).strip()
    return text


def _resolve_schema(node: dict, defs: dict) -> dict:
    if "$ref" in node:
        ref = node["$ref"]
        if ref.startswith("#/$defs/"):
            target = defs.get(ref.split("#/$defs/", 1)[1])
            if isinstance(target, dict):
                return target
    return node


def validate_dynamic_constraints(value: Any, schema: dict, *, defs: dict | None = None, path: str = "$") -> list[str]:
    """Validate dynamic enum and maxItems constraints injected by response_schema()."""
    if defs is None:
        defs = schema.get("$defs", {})
    node = _resolve_schema(schema, defs)
    errors: list[str] = []

    if "anyOf" in node:
        branch_errors = [validate_dynamic_constraints(value, branch, defs=defs, path=path) for branch in node["anyOf"]]
        if any(not errs for errs in branch_errors):
            return []
        for branch in node["anyOf"]:
            resolved = _resolve_schema(branch, defs)
            if resolved.get("type") == "null" and value is None:
                return []
            if resolved.get("type") == "string" and isinstance(value, str) and "enum" in resolved:
                if value not in resolved["enum"]:
                    return [f"{path}: value {value!r} is not in allowed enum {resolved['enum']}"]
        return branch_errors[0] if branch_errors else []

    if node.get("type") == "null":
        return [] if value is None else [f"{path}: expected null"]

    if "enum" in node and value not in node["enum"]:
        errors.append(f"{path}: value {value!r} is not in allowed enum {node['enum']}")
        return errors

    if isinstance(value, dict) and "properties" in node:
        for key, prop_schema in node["properties"].items():
            if key in value:
                errors.extend(validate_dynamic_constraints(value[key], prop_schema, defs=defs, path=f"{path}.{key}"))
    elif isinstance(value, list):
        if "maxItems" in node and len(value) > node["maxItems"]:
            errors.append(f"{path}: expected at most {node['maxItems']} items, got {len(value)}")
        item_schema = node.get("items")
        if isinstance(item_schema, dict):
            for idx, item in enumerate(value):
                errors.extend(validate_dynamic_constraints(item, item_schema, defs=defs, path=f"{path}[{idx}]"))
    return errors


class DeepSeekWorker:
    def __init__(self, root: Path, model: str | None = None, timeout: int = 240, *,
                 max_retries: int | None = None, transport: httpx.BaseTransport | None = None):
        self.root = root.resolve()
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries if max_retries is not None else int(
            os.environ.get("LOOP_DEEPSEEK_MAX_RETRIES", str(DEFAULT_MAX_RETRIES))
        )
        self._transport = transport

    def reap_owned(self, owner_pid: int, owner_created: float):
        """No-op for HTTP API workers (no detached child CLI processes)."""
        return None

    def _request_once(self, client: httpx.Client, endpoint: str, api_key: str, model: str,
                      messages: list[dict[str, str]], *, use_json_object: bool, timeout: float) -> dict:
        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "stream": False,
        }
        if use_json_object:
            body["response_format"] = {"type": "json_object"}
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        }
        resp = client.post(endpoint, headers=headers, json=body, timeout=timeout)
        if resp.status_code == 400 and use_json_object:
            # Fallback for reasoning/compatible models that reject response_format=json_object.
            body.pop("response_format", None)
            resp = client.post(endpoint, headers=headers, json=body, timeout=timeout)
        if resp.status_code >= 400:
            raise WorkerFailure(f"DeepSeek API HTTP {resp.status_code}: {resp.text[:500]}")
        return resp.json()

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
        atomic(directory / "schema.json", canonical(schema))
        method_name = {"planner": "research-ideation", "coder": "experiment-pipeline", "curator": "evo-memory",
                       "research-query": "paper-navigator/SKILL", "literature-screen": "paper-navigator/SKILL"}.get(role)
        if method_name:
            method = Path(__file__).parent / "_vendor" / "evoskills" / f"{method_name}.md"
            if method.exists():
                payload = {**payload, "upstream_method": method.read_text(),
                           "method_scope": "Reuse relevant research reasoning only. Do not run the upstream's outer workflow, user selection stages, training budgets or direct memory writes. This bounded task's protocol takes precedence."}
                atomic(directory / "input.json", canonical(payload))

        config = deepseek_config(self.model)
        endpoint = f"{config['base_url']}/chat/completions"
        model_name = config["model"]
        use_json_object = "reasoner" not in model_name.lower()

        system_prompt = (
            f"You are the bounded {role} worker of an evidence-driven research workflow. "
            "The task input contains all authorized context. "
            "Do not start another research loop, submit training, edit evaluation rules, or publish memory. "
            "Return ONLY a single valid JSON object strictly conforming to the JSON Schema below — "
            "every required property must be present (use null when nullable), no extra properties, "
            "and every enum constraint must be obeyed exactly. "
            "Source/evidence IDs must come from the input. "
            "Distinguish observations from causal explanations. Do not invent metrics. "
            "If asked for code, return the complete artifact text specified in the task in the code field; do not execute training.\n\n"
            "JSON Schema:\n"
            + json.dumps(schema, ensure_ascii=False)
        )
        messages: list[dict[str, str]] = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]

        started = time.time()
        reason = None
        last_error = None
        result_obj: BaseModel | None = None
        raw_responses: list[dict] = []
        usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        has_usage = False
        response_id = None
        actual_model = None

        attempts = max(1, self.max_retries)
        with httpx.Client(transport=self._transport) as client:
            for attempt in range(1, attempts + 1):
                if cancel_check and cancel_check():
                    reason = "cancelled"
                    break
                remaining = self.timeout - (time.time() - started)
                if remaining <= 0:
                    reason = "timeout"
                    break
                try:
                    data = self._request_once(
                        client, endpoint, config["api_key"], model_name, messages,
                        use_json_object=use_json_object, timeout=remaining,
                    )
                except httpx.TimeoutException as exc:
                    reason = "timeout"
                    last_error = str(exc)
                    break
                except (httpx.HTTPError, ValueError, WorkerFailure) as exc:
                    last_error = str(exc)
                    if attempt == attempts:
                        break
                    continue

                raw_responses.append(data)
                response_id = data.get("id") or response_id
                actual_model = data.get("model") or actual_model
                usage = data.get("usage")
                if isinstance(usage, dict):
                    has_usage = True
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        if isinstance(usage.get(key), int):
                            usage_totals[key] += usage[key]

                choices = data.get("choices") or []
                content = choices[0].get("message", {}).get("content") if choices else None
                if not isinstance(content, str) or not content.strip():
                    last_error = "Empty content in DeepSeek API response"
                    messages.append({"role": "user", "content": "Your previous reply was empty. Return a valid JSON object matching the schema."})
                    continue

                cleaned = _extract_json_text(content)
                try:
                    parsed_json = json.loads(cleaned)
                    validated = response.model_validate(parsed_json)
                    dynamic_errors = validate_dynamic_constraints(parsed_json, schema)
                    if dynamic_errors:
                        raise ValueError("; ".join(dynamic_errors))
                    result_obj = validated
                    break
                except (ValueError, ValidationError) as exc:
                    last_error = str(exc)
                    if attempt < attempts:
                        messages.append({"role": "assistant", "content": content})
                        messages.append({
                            "role": "user",
                            "content": (
                                "Your JSON response failed strict schema validation:\n"
                                f"{last_error}\n"
                                "Fix ALL errors and return ONLY the corrected valid JSON object matching the schema."
                            ),
                        })

        finished = time.time()
        atomic(directory / "responses.json", canonical(raw_responses))
        metadata = {
            "call_id": call_id,
            "role": role,
            "started": started,
            "finished": finished,
            "exit_code": 0 if result_obj is not None else 1,
            "reason": reason,
            "directory": str(directory),
            "usage": usage_totals if has_usage else None,
            "thread_id": response_id,
            "model_requested": model_name,
            "model_actual": actual_model,
            "attempts": len(raw_responses),
            "isolated": isolated,
            "native_memory": False,
            "isolation_backend": "deepseek-http-api",
            "host_tool_bridge_inherited": False,
            "input_sha256": digest((directory / "input.json").read_bytes()),
        }
        atomic(directory / "metadata.json", canonical(metadata))
        if reason or result_obj is None:
            error_type = WorkerCancelled if reason == "cancelled" else WorkerFailure
            detail = last_error or reason or "failed"
            raise error_type(f"{call_id}: {detail}")
        atomic(directory / "result.json", canonical(result_obj.model_dump()))
        return result_obj, metadata


# Backward-compatible alias
CodexWorker = DeepSeekWorker
