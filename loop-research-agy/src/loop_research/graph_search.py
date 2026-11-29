"""CyclicGraph multi-branch exploration and Pareto frontier archive."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .models import FrontierNode, Metric
from .storage import atomic, canonical


def dominates_metrics(candidate: dict[str, float], other: dict[str, float], metrics: list[Metric]) -> bool:
    """Return True if candidate is at least as good on all metrics and strictly better on at least one."""
    if not metrics:
        return False
    nonworse = all(
        candidate[m.name] >= other[m.name] if m.direction == "max" else candidate[m.name] <= other[m.name]
        for m in metrics
    )
    strict = any(
        candidate[m.name] > other[m.name] if m.direction == "max" else candidate[m.name] < other[m.name]
        for m in metrics
    )
    return nonworse and strict


def pareto_front(nodes: list[FrontierNode], metrics: list[Metric]) -> list[FrontierNode]:
    """Return all non-dominated nodes according to the declared metrics."""
    front: list[FrontierNode] = []
    for node in nodes:
        if any(
            other.id != node.id and dominates_metrics(other.metrics, node.metrics, metrics)
            for other in nodes
        ):
            continue
        front.append(node)
    return front


def update_frontier(
    existing: list[FrontierNode],
    new_nodes: list[FrontierNode],
    metrics: list[Metric],
    max_size: int,
    *,
    pareto: bool = True,
    rank_fn: Callable[[dict[str, float]], tuple[float, ...]] | None = None,
) -> list[FrontierNode]:
    """Merge new measured nodes into the active frontier using Pareto + Top-K selection."""
    by_code: dict[str, FrontierNode] = {}
    for node in [*existing, *new_nodes]:
        if node.code_artifact not in by_code or node.batch >= by_code[node.code_artifact].batch:
            by_code[node.code_artifact] = node
    pool = list(by_code.values())
    if not pool:
        return []

    def sort_key(node: FrontierNode):
        primary = rank_fn(node.metrics) if rank_fn else tuple(
            node.metrics[m.name] * (1 if m.direction == "max" else -1) for m in metrics
        )
        return (primary, -node.depth, node.batch, node.id)

    effective_limit = max(max_size, 4) if (pareto and len(metrics) > 1) else max_size
    if pareto and len(metrics) > 1:
        front = sorted(pareto_front(pool, metrics), key=sort_key, reverse=True)
        selected = front[:effective_limit]
        if len(selected) < max_size:
            selected_ids = {node.id for node in selected}
            remainder = sorted((n for n in pool if n.id not in selected_ids), key=sort_key, reverse=True)
            selected.extend(remainder[: max_size - len(selected)])
        return selected

    return sorted(pool, key=sort_key, reverse=True)[:max_size]


def load_graph(root: Path) -> dict:
    path = root / "graph.json"
    if path.is_file():
        return json.loads(path.read_bytes())
    return {"nodes": {}, "edges": [], "frontier_ids": []}


def record_graph(root: Path, new_nodes: list[FrontierNode], frontier: list[FrontierNode]) -> dict:
    """Persist the full CyclicGraph history (all nodes + edges) alongside active frontier IDs."""
    graph = load_graph(root)
    nodes = graph.setdefault("nodes", {})
    edges = graph.setdefault("edges", [])
    existing_edges = {(e["from"], e["to"], e["operation"]) for e in edges}
    for node in new_nodes:
        nodes[node.id] = node.model_dump()
        for parent_id in node.parent_ids:
            key = (parent_id, node.id, node.operation)
            if key not in existing_edges:
                edges.append({"from": parent_id, "to": node.id, "operation": node.operation, "batch": node.batch})
                existing_edges.add(key)
    graph["frontier_ids"] = [node.id for node in frontier]
    atomic(root / "graph.json", canonical(graph))
    return graph


def make_baseline_node(evidence_id: str, code_artifact: str, metrics: dict[str, float]) -> FrontierNode:
    return FrontierNode(
        id=f"n0-{evidence_id[:10]}",
        parent_ids=[],
        evidence_id=evidence_id,
        code_artifact=code_artifact,
        metrics=metrics,
        axis="baseline",
        machine_target=None,
        depth=0,
        batch=0,
        operation="baseline",
    )


def resolve_branch_context(engine, state, hypothesis) -> tuple[str, str, list[dict]]:
    """Resolve (base_code, parent_code_artifact, merge_sources) for a task from the frontier."""
    by_id = {node.id: node for node in state.frontier}
    parent_node = by_id.get(hypothesis.parent_node_id) if hypothesis.parent_node_id else None
    if parent_node is None:
        parent_code_artifact = state.best_code
    else:
        parent_code_artifact = parent_node.code_artifact
    base_code = engine.evidence.get(parent_code_artifact)["content"]["code"]

    merge_sources: list[dict] = []
    for merge_id in hypothesis.merge_node_ids:
        node = by_id.get(merge_id)
        if node is None:
            continue
        merge_sources.append({
            "node_id": node.id,
            "axis": node.axis,
            "machine_target": node.machine_target,
            "metrics": node.metrics,
            "code": engine.evidence.get(node.code_artifact)["content"]["code"],
        })
    return base_code, parent_code_artifact, merge_sources
