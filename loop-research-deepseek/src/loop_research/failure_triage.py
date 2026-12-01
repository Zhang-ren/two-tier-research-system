"""5-Class Runtime Failure Triage for Budget Decoupling, AI Self-Repair & Quarantine.

Separates non-scientific technical/resource failures from genuine scientific negatives so:
- `resource_sched` (OOM / SIGKILL / BrokenPipe): bounded deterministic retry -> AI repair -> quarantine (0 `used`).
- `timeout_perf` (TimeoutExpired / deadline): NO blind retry -> AI runtime repair -> quarantine (0 `used`).
- `code_bug` (runtime Python/shape/type bugs): AI runtime repair -> quarantine (0 `used`).
- `scientific_divergence` (NaN/Inf/nonfinite metrics/degenerate output): valid negative measurement (+1 `used`).
- `hard_env_blocker`: single-branch missing weight/file/dep -> immediate quarantine (0 `used`);
  system-wide disk full / ROFS / all GPUs lost / runner lost -> `infra_circuit_breaker` (0 `used`).
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any, Literal

FailureCategory = Literal[
    "resource_sched",
    "timeout_perf",
    "code_bug",
    "scientific_divergence",
    "hard_env_blocker",
]


@dataclass(frozen=True)
class TriageDecision:
    category: FailureCategory
    system_wide: bool
    counts_budget: bool
    allow_deterministic_retry: bool
    allow_ai_repair: bool
    reason: str
    suggested_human_action: str
    stderr_tail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_SYSTEM_ENV_CATEGORIES = frozenset({
    "os_enospc",
    "os_erofs",
    "os_eio",
    "os_edquot",
    "os_emfile",
    "os_enfile",
    "os_estale",
    "runner_lost",
    "runner_never_started",
    "runner_launch_failed",
})

_SYSTEM_ENV_RE = re.compile(
    r"no space left on device|enospc|read-only file system|erofs|disk quota exceeded|"
    r"no cuda-capable device|found no nvidia driver|nvidia driver on your system is too old|"
    r"cuda driver version is insufficient|all gpus? lost|cannot initialize cuda|"
    r"runner_lost|runner_never_started|runner_launch_failed",
    re.IGNORECASE,
)

_TIMEOUT_RE = re.compile(
    r"timeoutexpired|training_deadline|exceeded \d+-second budget|timed out|deadline exceeded",
    re.IGNORECASE,
)

_RESOURCE_RE = re.compile(
    r"cuda out of memory|outofmemoryerror|cublas_status_alloc_failed|cudnn_status_alloc_failed|"
    r"hip out of memory|mps backend out of memory|memoryerror|brokenpipeerror|broken pipe|"
    r"sigkill|killed by signal 9|returned non-zero exit status 137|died with <signals\.sigkill|"
    r"cannot allocate memory|unable to allocate|resource temporarily unavailable|bus error|"
    r"nccl.*error|shared memory.*exhausted",
    re.IGNORECASE,
)

_BRANCH_ENV_BLOCKER_RE = re.compile(
    r"filenotfounderror|no such file or directory|modulenotfounderror|no module named|"
    r"importerror: cannot import name|pretrained.*not found|checkpoint.*not found|"
    r"weights?.*not found|localentrynotfounderror|cannot load.*pretrained|"
    r"connectionerror.*huggingface|offline mode.*not cached|permissionerror",
    re.IGNORECASE,
)

_SCIENTIFIC_DIVERGENCE_RE = re.compile(
    r"missing or nonfinite metrics|non-?finite metrics|loss (?:is|became|turned) nan|"
    r"gradient(?:s)? (?:are|became) nan|nan loss|inf loss|diverged to (?:nan|inf)|"
    r"constant predictions?|degenerate (?:output|predictions?|model)|"
    r"failed to converge.*nan|all predictions? are (?:zero|identical|constant)|"
    r"numerical(?:ly)? (?:unstable|diverged)",
    re.IGNORECASE,
)


def _extract_diagnostics(result: dict[str, Any], stderr_text: str = "") -> tuple[str, str, str, int | None]:
    failure_cat = str(result.get("failure_category") or "")
    error_text = str(result.get("error") or "")
    tb_text = str(result.get("traceback") or "")
    stderr = (stderr_text or str(result.get("stderr_tail") or "")).strip()
    returncode = result.get("returncode")
    if returncode is None:
        m = re.search(r"exit status (-?\d+)|Signals\.SIGKILL", error_text + "\n" + tb_text)
        if m and m.group(1):
            try:
                returncode = int(m.group(1))
            except ValueError:
                returncode = None
    combined = "\n".join(p for p in (failure_cat, error_text, stderr[-3000:], tb_text[-2000:]) if p)
    tail = (stderr or error_text or tb_text)[-1600:]
    return failure_cat, combined, tail, returncode


def triage_runtime_failure(result: dict[str, Any], stderr_text: str = "") -> TriageDecision:
    """Classify a failed training execution into 1 of 5 actionable categories."""
    failure_cat, combined, tail, returncode = _extract_diagnostics(result, stderr_text)
    status = str(result.get("status") or "")

    # 1. System-wide hard environment blocker (must circuit-break immediately)
    if failure_cat in _SYSTEM_ENV_CATEGORIES or status == "infra_failed" and (
        failure_cat in _SYSTEM_ENV_CATEGORIES or _SYSTEM_ENV_RE.search(combined)
    ) or _SYSTEM_ENV_RE.search(combined):
        return TriageDecision(
            category="hard_env_blocker",
            system_wide=True,
            counts_budget=False,
            allow_deterministic_retry=False,
            allow_ai_repair=False,
            reason=f"System-wide infrastructure blocker detected ({failure_cat or 'host/GPU/disk fault'}).",
            suggested_human_action="Check host disk space (df -h), filesystem mount permissions, NVIDIA GPU driver health (nvidia-smi), or local runner process health before resuming.",
            stderr_tail=tail,
        )

    # 2. Timeout / performance budget exceeded -> NEVER blind retry; route straight to AI runtime repair
    if failure_cat == "training_deadline" or _TIMEOUT_RE.search(combined):
        return TriageDecision(
            category="timeout_perf",
            system_wide=False,
            counts_budget=False,
            allow_deterministic_retry=False,
            allow_ai_repair=True,
            reason="Candidate exceeded runtime timeout; blind retry forbidden — requires caching or algorithmic speedup.",
            suggested_human_action="Inspect stderr/profiling logs to verify shared cache reuse (`LOOP_PARADIGM_CACHE_DIR`), reduce redundant epochs/grid size, or increase `command_experiment.timeout_seconds`.",
            stderr_tail=tail,
        )

    # 3. Resource / scheduling fault (OOM, SIGKILL 137/-9, BrokenPipe, or transient infra_failed) -> bounded deterministic retry, then AI repair
    if returncode in {-9, 137} or status == "infra_failed" or _RESOURCE_RE.search(combined):
        return TriageDecision(
            category="resource_sched",
            system_wide=False,
            counts_budget=False,
            allow_deterministic_retry=True,
            allow_ai_repair=True,
            reason=f"Resource/OOM/transient infra fault detected (status={status}, returncode={returncode}); retry deterministically then reduce memory footprint via AI repair.",
            suggested_human_action="Check GPU VRAM usage (`nvidia-smi`), verify `CUDA_VISIBLE_DEVICES` isolation, or reduce batch size / chunk sequence processing.",
            stderr_tail=tail,
        )

    # 4. Single-branch hard environment blocker (missing weight/file/dependency) -> immediate quarantine & escalate
    if _BRANCH_ENV_BLOCKER_RE.search(combined):
        return TriageDecision(
            category="hard_env_blocker",
            system_wide=False,
            counts_budget=False,
            allow_deterministic_retry=False,
            allow_ai_repair=False,
            reason="Single-branch environment blocker (missing dependency, model weight, or asset file).",
            suggested_human_action="Install the missing Python package or place the required pretrained weights/asset at the expected path (or remove this option from candidate choices).",
            stderr_tail=tail,
        )

    # 5. Genuine scientific numerical divergence (code ran cleanly but diverged to NaN/Inf/degenerate outputs) -> counts 1 budget
    if _SCIENTIFIC_DIVERGENCE_RE.search(combined):
        return TriageDecision(
            category="scientific_divergence",
            system_wide=False,
            counts_budget=True,
            allow_deterministic_retry=False,
            allow_ai_repair=False,
            reason="Valid scientific negative: candidate diverged numerically (NaN/Inf/nonfinite or degenerate output).",
            suggested_human_action="No manual intervention needed; recorded as a negative scientific measurement for Analyst.",
            stderr_tail=tail,
        )

    # 6. Escaped Python runtime code bug (KeyError, TypeError, Shape mismatch, ValueError, etc.) -> AI runtime repair
    return TriageDecision(
        category="code_bug",
        system_wide=False,
        counts_budget=False,
        allow_deterministic_retry=False,
        allow_ai_repair=True,
        reason=f"Runtime code bug escaped smoke_check ({failure_cat or 'runtime_exception'}); routing to AI runtime self-repair.",
        suggested_human_action="Inspect the traceback/stderr tail in escalations.json and fix the candidate code or tighten `smoke_check.py`.",
        stderr_tail=tail,
    )
