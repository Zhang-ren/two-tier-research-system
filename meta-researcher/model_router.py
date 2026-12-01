#!/usr/bin/env python3
"""Bucket-Aware Primary -> Fallback Model Router & Cooldown Manager for `agy` CLI.

Empirical routing chains (all models verified on local `agy` CLI):
- Stage A/B (`survey` / `revise`):
    gemini-4-hydrogen-high -> gemini-4-argon-medium -> claude-opus-5-5-medium
- Stage D1 (`build` / `repair`):
    claude-opus-5-5-medium -> gemini-4-hydrogen-high -> gemini-4-argon-medium
- Stage D2 (`tier1` / loop-research-agy):
    claude-sonnet-5-5-medium -> gemini-4-argon-medium -> gemini-4-hydrogen-medium

Bucket-level cooldown:
- `claude-*` share `claude_bucket`; `gemini-*` share `gemini_bucket`.
- If ANY model in `claude_bucket` hits 429 / RESOURCE_EXHAUSTED, the ENTIRE `claude_bucket`
  is placed on cooldown (using parsed `Resets in XmYs` or default 1800s), so subsequent calls
  immediately skip all Claude models and route directly to the Gemini fallback.
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import threading
import time
import uuid
from contextlib import nullcontext
from pathlib import Path
from typing import Callable

try:
    from filelock import FileLock
except ImportError:  # pragma: no cover
    FileLock = None

from config_loader import load_system_config

_HEALTH_THREAD_LOCK = threading.Lock()

_DEFAULT_CFG = load_system_config()

MODEL_CHAINS: dict[str, list[str]] = dict(_DEFAULT_CFG["model_chains"])

# T=5 Hybrid Routing (loaded from unified system_config.json)
DSH_DELEGATED_TIER1_ROLES: tuple[str, ...] = tuple(
    _DEFAULT_CFG["dsh_settings"]["delegated_tier1_roles"]
)

AGY_PROTECTED_ROLES: tuple[str, ...] = tuple(
    _DEFAULT_CFG["dsh_settings"]["protected_agy_only_roles"]
)

FAILOVER_PATTERNS = (
    "resource_exhausted",
    "code 429",
    "error_code\":429",
    "individual quota reached",
    "quota reached",
    "rate limit",
    "unavailable",
    "code 503",
    "no capacity available",
)

TIMEOUT_PATTERNS = (
    "deadline_exceeded",
    "print_timeout",
    "invalid model selection",
    "not recognized as a known model",
)


def provider_bucket(model: str) -> str:
    m = model.lower().strip()
    if m.startswith("claude"):
        return "claude_bucket"
    if m.startswith("gemini"):
        return "gemini_bucket"
    return f"other:{m}"


def is_failover_error(text: str) -> bool:
    low = (text or "").lower()
    return any(pat in low for pat in FAILOVER_PATTERNS)


def is_timeout_error(text: str) -> bool:
    low = (text or "").lower()
    return any(pat in low for pat in TIMEOUT_PATTERNS)


def parse_reset_seconds(text: str, default_seconds: int = 1800) -> int:
    """Parse reset hints like 'Resets in 37m44s' or 'Resets in 1h5m' from agy error messages."""
    m = re.search(r"resets?\s+in\s+(?:(\d+)h)?(?:(\d+)m)?(?:(\d+)s)?", text or "", re.IGNORECASE)
    if not m:
        return default_seconds
    h = int(m.group(1) or 0)
    mins = int(m.group(2) or 0)
    s = int(m.group(3) or 0)
    total = h * 3600 + mins * 60 + s
    return max(60, total) if total > 0 else default_seconds


class ModelHealthStore:
    """File-backed bucket cooldown & failover audit log (`model_health.json`)."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _load(self) -> dict:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                pass
        return {"buckets": {}, "events": []}

    def _lock(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        return FileLock(str(self.path) + ".lock") if FileLock is not None else nullcontext()

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.parent / f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp"
        tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(self.path)

    def is_bucket_cooling(self, model: str, now: float | None = None) -> tuple[bool, float]:
        now = time.time() if now is None else now
        bucket = provider_bucket(model)
        with _HEALTH_THREAD_LOCK, self._lock():
            data = self._load()
        until = float(data.get("buckets", {}).get(bucket, {}).get("cooldown_until", 0.0))
        return (until > now), max(0.0, until - now)

    def mark_bucket_cooldown(self, model: str, reason: str, cooldown_seconds: int, now: float | None = None) -> None:
        now = time.time() if now is None else now
        bucket = provider_bucket(model)
        with _HEALTH_THREAD_LOCK, self._lock():
            data = self._load()
            data.setdefault("buckets", {})[bucket] = {
                "cooldown_until": now + cooldown_seconds,
                "cooldown_seconds": cooldown_seconds,
                "triggered_by_model": model,
                "reason": reason[:300],
                "updated_at": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
            }
            events = data.setdefault("events", [])
            events.append({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(now)),
                "type": "bucket_cooldown",
                "bucket": bucket,
                "model": model,
                "cooldown_seconds": cooldown_seconds,
                "reason": reason[:200],
            })
            data["events"] = events[-50:]
            self._save(data)

    def record_switch(self, stage: str, requested: str, actual: str, reason: str) -> None:
        with _HEALTH_THREAD_LOCK, self._lock():
            data = self._load()
            events = data.setdefault("events", [])
            events.append({
                "ts": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime()),
                "type": "model_selected",
                "stage": stage,
                "requested_model": requested,
                "actual_model": actual,
                "reason": reason[:200],
            })
            data["events"] = events[-50:]
            self._save(data)


_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$", re.IGNORECASE)


def extract_agy_conversation_id(raw_stdout: str) -> str | None:
    """Extract the exact UUID `conversation_id` emitted by a finished `agy --output-format json` subprocess."""
    text = (raw_stdout or "").strip()
    if not text:
        return None
    for candidate in (text, *reversed(text.splitlines())):
        candidate = candidate.strip()
        if not candidate or not candidate.startswith("{"):
            continue
        try:
            obj = json.loads(candidate)
        except ValueError:
            continue
        if isinstance(obj, dict):
            cid = obj.get("conversation_id")
            if isinstance(cid, str) and _UUID_RE.match(cid.strip()):
                return cid.strip()
    return None


def cleanup_agy_conversation(agy_bin: str, conversation_id: str | None) -> bool:
    """Delete ONLY the exact finished worker UUID via `agy conversations clean --yes <uuid>`."""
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


def run_agy_with_failover(
    *,
    stage: str,
    build_cmd: Callable[[str], list[str]],
    cwd: Path,
    timeout: int,
    health_path: Path,
    chain: list[str] | None = None,
) -> tuple[subprocess.CompletedProcess[str], str, list[dict]]:
    """Run an `agy` command across the stage's model chain with bucket-level auto-failover."""
    models = list(chain or MODEL_CHAINS.get(stage, MODEL_CHAINS["survey"]))
    store = ModelHealthStore(health_path)
    primary = models[0]
    attempts: list[dict] = []
    last_proc: subprocess.CompletedProcess[str] | None = None

    # Order: non-cooling models first; if every bucket is cooling, still try the chain in order as last resort.
    active_models = [m for m in models if not store.is_bucket_cooling(m)[0]]
    ordered = active_models if active_models else models
    newly_cooled_buckets: set[str] = set()
    last_model = ordered[0]

    for model in ordered:
        bucket = provider_bucket(model)
        if bucket in newly_cooled_buckets:
            attempts.append({"model": model, "returncode": -1, "latency_s": 0.0, "status": "skipped_cooled_bucket"})
            continue
        last_model = model
        cmd = build_cmd(model)
        t0 = time.time()
        try:
            proc = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout + 30, check=False)
        except subprocess.TimeoutExpired as exc:
            dt = round(time.time() - t0, 2)
            out_s = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
            err_s = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
            proc = subprocess.CompletedProcess(cmd, 124, stdout=out_s, stderr=f"print_timeout: subprocess TimeoutExpired after {dt}s\n{err_s}")
        else:
            dt = round(time.time() - t0, 2)
        last_proc = proc
        # Clean up ONLY this finished stateless `agy --print` UUID after process exit so `/resume` stays clean.
        cid = extract_agy_conversation_id(proc.stdout or "")
        if cid and cmd:
            cleanup_agy_conversation(cmd[0], cid)
        combined_err = (proc.stderr or "") + "\n" + (proc.stdout or "")
        if proc.returncode == 0:
            reason = "primary_ok" if model == primary else f"auto_failover_from_{primary}"
            store.record_switch(stage, primary, model, reason)
            attempts.append({"model": model, "returncode": 0, "latency_s": dt, "status": "ok"})
            return proc, model, attempts

        failover = is_failover_error(combined_err)
        timed_out = is_timeout_error(combined_err)
        attempts.append({
            "model": model,
            "returncode": proc.returncode,
            "latency_s": dt,
            "status": "failover_error" if failover else ("timeout_error" if timed_out else "hard_error"),
            "error_tail": combined_err.strip()[-240:],
        })
        if failover:
            cd = parse_reset_seconds(combined_err)
            store.mark_bucket_cooldown(model, combined_err.strip()[-240:], cd)
            newly_cooled_buckets.add(bucket)
            print(
                f"[model_router] stage={stage} model={model} hit quota/capacity error -> "
                f"cooling {bucket} for {cd}s and skipping remaining {bucket} models...",
                flush=True,
            )
            continue
        if timed_out:
            print(
                f"[model_router] stage={stage} model={model} hit print/deadline timeout ({dt}s) -> "
                f"failing over without cooling {bucket}...",
                flush=True,
            )
            continue
        # Non-quota/capacity error: stop failing over so real bugs surface immediately
        break

    assert last_proc is not None
    return last_proc, last_model, attempts
