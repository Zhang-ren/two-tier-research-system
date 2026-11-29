#!/usr/bin/env python3
"""Single-Source-of-Truth Configuration Loader for the Two-Tier Research System.

Reads all user-configurable parameters (backend mode `hybrid_dsh` vs `pure_agy`, dsh role split,
model failover chains, GPU parallel scheduling, Tier-1 V3 defaults, and tool paths) from:
  1. `<workspace>/system_config.json` (optional per-workspace override), merged onto
  2. `<meta-researcher>/system_config.json` (project default).
"""
from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parent / "system_config.json"
VALID_BACKEND_MODES = ("hybrid_dsh", "pure_agy")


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
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(cfg, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def resolve_dsh_roles(cfg: dict[str, Any], mode_override: str | None = None) -> list[str]:
    """Return active Tier-1 roles delegated to dsh (empty list in `pure_agy` mode)."""
    mode = mode_override or cfg.get("execution_backend_mode", "hybrid_dsh")
    if mode not in VALID_BACKEND_MODES:
        raise ValueError(f"Unsupported execution_backend_mode: {mode!r}")
    if mode == "pure_agy":
        return []
    dsh_cfg = cfg.get("dsh_settings", {})
    protected = set(dsh_cfg.get("protected_agy_only_roles", []))
    delegated = list(dsh_cfg.get("delegated_tier1_roles", []))
    return [r for r in delegated if r not in protected]
