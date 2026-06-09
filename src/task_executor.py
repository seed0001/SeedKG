"""
Task Executor — runs the step sequence defined in a procedure card.

Each step has an `action` field that dispatches to a handler below.
Steps share a mutable context dict; each step reads named inputs from it
and writes its declared outputs back into it.

Adding a new action type:
  1. Add a case in _dispatch()
  2. Implement an async (or sync) handler that returns dict[str, Any]
"""
from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any, Optional

from .models import KnowledgeNode, StepResult, ExecutionTrace


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def execute_procedure(
    node: KnowledgeNode,
    trigger_input: str,
    resolved_inputs: dict[str, Any],
    graph=None,
    prediction_engine=None,
    vault_path: Optional[str] = None,
) -> ExecutionTrace:
    """
    Run a procedure card and return a full ExecutionTrace.

    Args:
        node:              The procedure KnowledgeNode.
        trigger_input:     The original user message that triggered this card.
        resolved_inputs:   Pre-resolved input variables (from input resolver or user).
        graph:             The live KnowledgeGraph (for graph_query steps).
        prediction_engine: The active PredictionEngine (for llm_compose steps).
        vault_path:        Root of the Obsidian vault (for file_read/file_write steps).
    """
    t0 = time.perf_counter()
    steps_def: list[dict] = node.metadata.get("steps") or []

    # Execution context: starts with resolved inputs, accumulates step outputs
    ctx: dict[str, Any] = dict(resolved_inputs)
    ctx["trigger_input"] = trigger_input

    step_results: list[StepResult] = []
    trace_status = "ok"
    trace_error: Optional[str] = None

    for step_def in steps_def:
        step_id = step_def.get("id", f"step_{len(step_results) + 1}")
        action = step_def.get("action", "unknown")
        step_t0 = time.perf_counter()

        try:
            outputs = _dispatch(
                action=action,
                step_def=step_def,
                ctx=ctx,
                graph=graph,
                prediction_engine=prediction_engine,
                vault_path=vault_path,
            )
            # Merge step outputs into shared context
            ctx.update(outputs)
            step_results.append(StepResult(
                step_id=step_id,
                action=action,
                status="ok",
                outputs=outputs,
                duration_ms=round((time.perf_counter() - step_t0) * 1000, 1),
            ))

        except Exception as exc:
            err_msg = str(exc)
            step_results.append(StepResult(
                step_id=step_id,
                action=action,
                status="failed",
                error=err_msg,
                duration_ms=round((time.perf_counter() - step_t0) * 1000, 1),
            ))
            trace_status = "failed"
            trace_error = f"Step '{step_id}' ({action}) failed: {err_msg}"

            # Check for on_failure pointer — if present, stop here (caller handles it)
            on_failure = step_def.get("on_failure") or node.metadata.get("on_failure")
            if on_failure:
                trace_error = f"{trace_error} → on_failure: {on_failure}"
            break

    # Final outputs = everything accumulated in ctx minus the seed inputs
    final_outputs = {k: v for k, v in ctx.items() if k not in ("trigger_input",)}

    return ExecutionTrace(
        procedure_name=node.name,
        procedure_id=node.id,
        trigger_input=trigger_input,
        resolved_inputs=resolved_inputs,
        steps=step_results,
        status=trace_status,
        final_outputs=final_outputs,
        error=trace_error,
        duration_ms=round((time.perf_counter() - t0) * 1000, 1),
    )


# ---------------------------------------------------------------------------
# Action dispatcher
# ---------------------------------------------------------------------------

def _dispatch(
    action: str,
    step_def: dict,
    ctx: dict[str, Any],
    graph=None,
    prediction_engine=None,
    vault_path: Optional[str] = None,
) -> dict[str, Any]:
    """Route a step to the appropriate handler. Returns the step's output dict."""
    handlers = {
        "graph_query":  _action_graph_query,
        "llm_compose":  _action_llm_compose,
        "file_write":   _action_file_write,
        "file_read":    _action_file_read,
        "notify":       _action_notify,
        "set":          _action_set,
    }
    handler = handlers.get(action)
    if handler is None:
        raise ValueError(f"Unknown action type '{action}'. Available: {list(handlers)}")

    return handler(step_def=step_def, ctx=ctx, graph=graph,
                   prediction_engine=prediction_engine, vault_path=vault_path)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _interpolate(template: str, ctx: dict[str, Any]) -> str:
    """Replace {variable} tokens in a string with values from ctx."""
    def _sub(m: re.Match) -> str:
        key = m.group(1)
        val = ctx.get(key)
        return str(val) if val is not None else m.group(0)
    return re.sub(r'\{(\w+)\}', _sub, template)


def _output_key(step_def: dict, default: str) -> str:
    return step_def.get("output", default)


# ---------------------------------------------------------------------------
# Action handlers
# ---------------------------------------------------------------------------

def _action_graph_query(step_def, ctx, graph, prediction_engine, vault_path) -> dict:
    """
    Query the knowledge graph for nodes matching a query string.
    Returns: { <output_key>: formatted_result_string }
    """
    if graph is None:
        raise RuntimeError("graph_query requires a live graph")

    query_template = step_def.get("query", "")
    query = _interpolate(query_template, ctx)
    out_key = _output_key(step_def, "query_result")

    # Use the retrieval engine attached to the graph if available, else name search
    all_nodes = graph.get_all_nodes()
    query_lower = query.lower()
    hits = [n for n in all_nodes if query_lower in n.name.lower() or query_lower in (n.content or "").lower()]

    if not hits:
        return {out_key: f"No graph nodes found for query: {query}"}

    lines = []
    for node in hits[:10]:
        lines.append(f"- [{node.node_type.value}] {node.name}: {(node.content or '').strip()[:120]}")
    return {out_key: "\n".join(lines)}


def _action_llm_compose(step_def, ctx, graph, prediction_engine, vault_path) -> dict:
    """
    Generate text via the prediction engine using a prompt template.
    Returns: { <output_key>: generated_text }
    """
    if prediction_engine is None:
        raise RuntimeError("llm_compose requires a prediction engine")

    prompt_template = step_def.get("prompt", "")
    prompt = _interpolate(prompt_template, ctx)
    out_key = _output_key(step_def, "composed_text")

    # Build a minimal evidence packet so the prediction engine has something to work with
    from .models import EvidencePacket
    evidence = EvidencePacket(
        query=prompt,
        query_concepts=[],
        seed_nodes=[],
        retrieved_notes=[],
        traversal_steps=[],
        inference_chain=[],
        confidence_scores={},
        supporting_context=prompt,
        confidence_mode="high_confidence",
        evidence_confidence=1.0,
    )
    result = prediction_engine.generate(evidence)
    return {out_key: result}


def _action_file_write(step_def, ctx, graph, prediction_engine, vault_path) -> dict:
    """
    Write content to a file path (relative to vault_path if path is relative).
    Returns: { "write_status": "ok", "write_path": resolved_path }
    """
    path_template = step_def.get("path", "")
    content_template = step_def.get("content", "")
    path_str = _interpolate(path_template, ctx)
    content = _interpolate(content_template, ctx)

    target = Path(path_str)
    if not target.is_absolute() and vault_path:
        target = Path(vault_path) / target

    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    return {"write_status": "ok", "write_path": str(target)}


def _action_file_read(step_def, ctx, graph, prediction_engine, vault_path) -> dict:
    """
    Read a file and return its contents.
    Returns: { <output_key>: file_contents }
    """
    path_template = step_def.get("path", "")
    path_str = _interpolate(path_template, ctx)
    out_key = _output_key(step_def, "file_content")

    target = Path(path_str)
    if not target.is_absolute() and vault_path:
        target = Path(vault_path) / target

    if not target.exists():
        raise FileNotFoundError(f"File not found: {target}")

    return {out_key: target.read_text(encoding="utf-8")}


def _action_notify(step_def, ctx, graph, prediction_engine, vault_path) -> dict:
    """
    Emit a notification message (currently logs to stdout; extend for webhooks).
    Returns: { "notification": message }
    """
    message_template = step_def.get("message", "Procedure step completed.")
    message = _interpolate(message_template, ctx)
    # In a full implementation this would push to a websocket / webhook
    print(f"[NOTIFY] {message}")
    return {"notification": message}


def _action_set(step_def, ctx, graph, prediction_engine, vault_path) -> dict:
    """
    Set one or more context variables to literal or interpolated values.
    step_def example: { action: set, values: { key: "literal or {template}" } }
    Returns the resolved key-value pairs.
    """
    values: dict = step_def.get("values", {})
    return {k: _interpolate(str(v), ctx) for k, v in values.items()}
