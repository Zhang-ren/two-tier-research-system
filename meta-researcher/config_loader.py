#!/usr/bin/env python3
"""Single-Source-of-Truth Configuration Loader for the Two-Tier Research System.

Reads all user-configurable parameters (backend mode `hybrid_dsh` / `hybrid_codex` / `pure_codex` /
`pure_agy`, sticky confirmation state, dsh & codex CLI role splits, model failover chains, GPU
parallel scheduling, Tier-1 V3 defaults, and tool paths) from:
  1. `<workspace>/system_config.json` (optional per-workspace override), merged onto
  2. `<meta-researcher>/system_config.json` (project default).
"""
from __future__ import annotations

import copy
import json
import os
import threading
import uuid
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "system_config.json"
VALID_BACKEND_MODES = ("hybrid_dsh", "hybrid_codex", "pure_codex", "pure_agy")


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_system_config(workspace: Path | None = None, *, config_path: Path | None = None) -> dict[str, Any]:
    src = config_path or DEFAULT_CONFIG_PATH
    base = json.loads(src.read_text(encoding="utf-8"))
    if workspace is not None:
        ws_cfg = workspace / "system_config.json"
        if ws_cfg.is_file():
            base = _deep_merge(base, json.loads(ws_cfg.read_text(encoding="utf-8")))
    mode = base.get("execution_backend_mode", "hybrid_dsh")
    if mode not in VALID_BACKEND_MODES:
        raise ValueError(f"Unsupported execution_backend_mode: {mode!r}; expected one of {VALID_BACKEND_MODES}")
    return base


def save_system_config(cfg: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.{uuid.uuid4().hex[:8]}.tmp")
    try:
        tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


def is_backend_mode_confirmed(cfg: dict[str, Any]) -> bool:
    """Return True if the user already confirmed the execution backend mode for this project/workspace."""
    return bool(cfg.get("backend_mode_confirmed", False))


def resolve_dsh_roles(cfg: dict[str, Any], mode_override: str | None = None) -> list[str]:
    """Return active Tier-1 roles delegated to dsh (non-empty ONLY in `hybrid_dsh` mode)."""
    mode = mode_override or cfg.get("execution_backend_mode", "hybrid_dsh")
    if mode not in VALID_BACKEND_MODES:
        raise ValueError(f"Unsupported execution_backend_mode: {mode!r}")
    if mode != "hybrid_dsh":
        return []
    dsh_cfg = cfg.get("dsh_settings", {})
    protected = set(dsh_cfg.get("protected_agy_only_roles", []))
    delegated = list(dsh_cfg.get("delegated_tier1_roles", []))
    return [r for r in delegated if r not in protected]


def resolve_codex_roles(cfg: dict[str, Any], mode_override: str | None = None) -> list[str]:
    """Return active Tier-1 roles delegated to `codex` CLI (`hybrid_codex` or `pure_codex`)."""
    mode = mode_override or cfg.get("execution_backend_mode", "hybrid_dsh")
    if mode not in VALID_BACKEND_MODES:
        raise ValueError(f"Unsupported execution_backend_mode: {mode!r}")
    codex_cfg = cfg.get("codex_settings", {})
    dsh_cfg = cfg.get("dsh_settings", {})
    if mode == "hybrid_codex":
        protected = set(dsh_cfg.get("protected_agy_only_roles", []))
        delegated = list(codex_cfg.get("delegated_tier1_roles") or dsh_cfg.get("delegated_tier1_roles", []))
        return [r for r in delegated if r not in protected]
    if mode == "pure_codex":
        return list(codex_cfg.get("all_tier1_roles") or [
            "planner", "analyst", "research-query", "literature-screen",
            "orthogonality-review", "memory-logic-review", "coder", "reviewer", "curator",
        ])
    return []
