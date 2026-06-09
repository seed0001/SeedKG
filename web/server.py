"""
FastAPI backend for the Cognitive Architecture web UI.
Binds to 0.0.0.0 so it's accessible on the local network.
"""
from __future__ import annotations
import sys
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse, StreamingResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import uvicorn

sys.path.insert(0, str(Path(__file__).parent.parent))

# Load .env before anything that reads environment variables
from dotenv import load_dotenv
load_dotenv(Path(__file__).parent.parent / ".env")

from src.orchestrator import Orchestrator
from src.prediction_engine import (
    AnthropicPredictionEngine,
    OpenRouterPredictionEngine,
    OllamaPredictionEngine,
    TemplatePredictionEngine,
    OPENROUTER_MODELS,
    CORE_RULES,
    _MODE_INSTRUCTIONS,
)

VAULT_PATH = str(Path(__file__).parent.parent / "vault")
STATIC_PATH = Path(__file__).parent / "static"
GAMIFICATION_PATH = Path(__file__).parent.parent / "vault" / "meta" / "gamification.json"

# Thread pool for CPU/IO-bound work that must not block the async event loop.
# The orchestrator (graph ops, LLM HTTP calls) runs here so the UI stays
# responsive while a request is in flight.
_executor = ThreadPoolExecutor(max_workers=4, thread_name_prefix="cog-worker")

app = FastAPI(title="Cognitive Architecture", version="1.0")

# ------------------------------------------------------------------
# Gamification helpers
# ------------------------------------------------------------------

LEVELS = [
    (0,    "Novice",    "⚪"),
    (50,   "Apprentice","🔵"),
    (150,  "Scholar",   "🟣"),
    (400,  "Sage",      "🟡"),
    (900,  "Oracle",    "🔴"),
    (2000, "Architect", "⭐"),
]

def _get_level(pts: int) -> dict:
    label, icon = LEVELS[0][1], LEVELS[0][2]
    next_pts = LEVELS[1][0]
    for i, (threshold, lbl, ic) in enumerate(LEVELS):
        if pts >= threshold:
            label, icon = lbl, ic
            next_pts = LEVELS[i + 1][0] if i + 1 < len(LEVELS) else None
    return {"label": label, "icon": icon, "next_threshold": next_pts}

def _load_gamification() -> dict:
    if GAMIFICATION_PATH.exists():
        try:
            return json.loads(GAMIFICATION_PATH.read_text())
        except Exception:
            pass
    return {"points": 0, "concepts_taught": 0, "queries_made": 0, "corrections_made": 0, "total_interactions": 0}

def _save_gamification(data: dict):
    GAMIFICATION_PATH.parent.mkdir(parents=True, exist_ok=True)
    GAMIFICATION_PATH.write_text(json.dumps(data, indent=2))

def _award_points(gam: dict, trace) -> int:
    earned = 0
    if trace.learning_result:
        lr = trace.learning_result
        nodes_created = len(lr.get("nodes_created") or [])
        edges_created = len(lr.get("edges_created") or [])
        is_correction = lr.get("is_correction", False)
        earned += nodes_created * 10
        earned += edges_created * 5
        if is_correction:
            earned += 15
            gam["corrections_made"] = gam.get("corrections_made", 0) + 1
        gam["concepts_taught"] = gam.get("concepts_taught", 0) + nodes_created
    else:
        earned += 2
        hops = len((trace.evidence_packet.traversal_steps or []))
        earned += min(hops, 5)
        gam["queries_made"] = gam.get("queries_made", 0) + 1
    gam["total_interactions"] = gam.get("total_interactions", 0) + 1
    gam["points"] = gam.get("points", 0) + earned
    return earned

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

_orchestrator: Optional[Orchestrator] = None


def orch() -> Orchestrator:
    if _orchestrator is None:
        raise HTTPException(503, "Orchestrator not ready")
    return _orchestrator


# ------------------------------------------------------------------
# Startup
# ------------------------------------------------------------------

@app.on_event("startup")
async def startup():
    global _orchestrator
    # Default to TemplatePredictionEngine so the system works without an API key.
    # Use POST /api/engine {"engine":"claude"} or click the badge to switch to Claude.
    _orchestrator = Orchestrator(VAULT_PATH, prediction_engine=TemplatePredictionEngine())
    print(f"[startup] Vault loaded: {_orchestrator.get_graph_stats()}")


# ------------------------------------------------------------------
# Request / response models
# ------------------------------------------------------------------

class ProcessRequest(BaseModel):
    text: str

class EngineRequest(BaseModel):
    engine: str                # "template" | "claude" | "openrouter" | "ollama"
    model: str | None = None   # model override (openrouter / ollama)
    api_key: str | None = None # key passed directly from the UI (openrouter only)


# ------------------------------------------------------------------
# Serialization helpers
# ------------------------------------------------------------------

def _serialize_trace(trace) -> dict:
    ev = trace.evidence_packet

    # Serialize execution trace when present (task_execution route)
    exec_trace = None
    if trace.execution_trace is not None:
        et = trace.execution_trace
        exec_trace = {
            "procedure_name": et.procedure_name,
            "procedure_id": et.procedure_id,
            "trigger_input": et.trigger_input,
            "resolved_inputs": et.resolved_inputs,
            "status": et.status,
            "error": et.error,
            "duration_ms": et.duration_ms,
            "final_outputs": {
                k: (str(v)[:500] if isinstance(v, str) else v)
                for k, v in et.final_outputs.items()
            },
            "steps": [
                {
                    "step_id": s.step_id,
                    "action": s.action,
                    "status": s.status,
                    "error": s.error,
                    "duration_ms": s.duration_ms,
                    "outputs": {
                        k: (str(v)[:500] if isinstance(v, str) else v)
                        for k, v in s.outputs.items()
                    },
                }
                for s in et.steps
            ],
        }

    return {
        "query": trace.query,
        "response": trace.response,
        "processing_time_ms": trace.processing_time_ms,
        "engine_name": trace.engine_name,
        "query_route": trace.query_route,
        "is_learning": trace.learning_result is not None,
        "is_task_execution": trace.query_route == "task_execution",
        "learning_result": trace.learning_result,
        "execution_trace": exec_trace,
        "parsed_concepts": trace.parsed_concepts,
        "seed_note_names": trace.seed_note_names,
        "expanded_note_names": trace.expanded_note_names,
        "created_at": trace.created_at,
        "evidence": {
            "query_concepts": ev.query_concepts,
            "seed_nodes": ev.seed_nodes,
            "retrieved_notes": [
                {
                    "name": r.node.name,
                    "type": r.node.node_type.value,
                    "score": round(r.score, 4),
                    "confidence": r.node.confidence,
                    "method": r.retrieval_method,
                    "hops": r.distance_from_seed,
                    "reason": r.retrieval_reason,
                    "tags": r.node.tags,
                    "content_preview": r.node.content.strip()[:300],
                    "source": r.node.source,
                }
                for r in ev.retrieved_notes
            ],
            "traversal_steps": [
                {
                    "from": s.from_node_name,
                    "to": s.to_node_name,
                    "relation": s.relation_type,
                    "direction": s.direction,
                    "confidence": round(s.confidence, 4),
                }
                for s in ev.traversal_steps
            ],
            "inference_chain": ev.inference_chain,
            "confidence_scores": {
                k: round(v, 4) for k, v in ev.confidence_scores.items()
            },
            "supporting_context": ev.supporting_context,
        },
    }


# ------------------------------------------------------------------
# API endpoints
# ------------------------------------------------------------------

@app.post("/api/process")
async def process(req: ProcessRequest):
    try:
        loop = asyncio.get_event_loop()
        trace = await loop.run_in_executor(_executor, orch().process, req.text)
        result = _serialize_trace(trace)
        # Gamification
        gam = _load_gamification()
        earned = _award_points(gam, trace)
        _save_gamification(gam)
        lv = _get_level(gam["points"])
        result["gamification"] = {
            "points": gam["points"],
            "earned": earned,
            "level": lv["label"],
            "level_icon": lv["icon"],
            "next_threshold": lv["next_threshold"],
            "concepts_taught": gam["concepts_taught"],
            "queries_made": gam["queries_made"],
            "corrections_made": gam["corrections_made"],
        }
        return result
    except Exception as exc:
        import traceback
        raise HTTPException(500, detail={"error": str(exc), "traceback": traceback.format_exc()})


@app.get("/api/gamification")
async def get_gamification():
    gam = _load_gamification()
    lv = _get_level(gam["points"])
    return {**gam, "level": lv["label"], "level_icon": lv["icon"], "next_threshold": lv["next_threshold"]}


class TTSRequest(BaseModel):
    text: str
    voice: str = "en-US-AndrewNeural"

@app.post("/api/tts")
async def tts(req: TTSRequest):
    try:
        import edge_tts
        import io
        communicate = edge_tts.Communicate(req.text, req.voice)
        audio_buf = io.BytesIO()
        async for chunk in communicate.stream():
            if chunk["type"] == "audio":
                audio_buf.write(chunk["data"])
        audio_buf.seek(0)
        return StreamingResponse(audio_buf, media_type="audio/mpeg")
    except Exception as exc:
        raise HTTPException(500, str(exc))


@app.get("/api/tts/voices")
async def tts_voices():
    try:
        import edge_tts
        voices = await edge_tts.list_voices()
        en_voices = [v for v in voices if v["Locale"].startswith("en-")]
        return {"voices": [{"name": v["ShortName"], "label": v["FriendlyName"]} for v in en_voices]}
    except Exception as exc:
        return {"voices": [{"name": "en-US-AriaNeural", "label": "Aria (US)"}]}


@app.get("/api/stats")
async def stats():
    o = orch()
    s = o.get_graph_stats()
    return {**s, "engine": o.prediction_engine.name(), "vault_path": VAULT_PATH}


@app.get("/api/graph")
async def graph_data():
    o = orch()
    g = o.graph
    nodes = [
        {
            "data": {
                "id": n.id,
                "name": n.name,
                "type": n.node_type.value,
                "confidence": n.confidence,
                "tags": n.tags,
                "source": n.source,
            }
        }
        for n in g.get_all_nodes()
    ]
    edges = [
        {
            "data": {
                "id": f"{u}__{v}",
                "source": u,
                "target": v,
                "relation": d.get("relation_type", "related_to"),
                "confidence": round(d.get("confidence", 1.0), 4),
            }
        }
        for u, v, d in g.graph.edges(data=True)
    ]
    return {"nodes": nodes, "edges": edges}


@app.get("/api/nodes")
async def list_nodes():
    o = orch()
    return [
        {
            "id": n.id,
            "name": n.name,
            "type": n.node_type.value,
            "confidence": n.confidence,
            "tags": n.tags,
            "source": n.source,
            "created_at": n.created_at,
            "modified_at": n.modified_at,
        }
        for n in sorted(o.graph.get_all_nodes(), key=lambda x: x.name)
    ]


@app.get("/api/procedures")
async def list_procedures():
    """Return all procedure cards (NodeType.PROCEDURE) with their step definitions."""
    from src.models import NodeType
    o = orch()
    procs = [n for n in o.graph.get_all_nodes() if n.node_type == NodeType.PROCEDURE]
    return [
        {
            "id": p.id,
            "name": p.name,
            "confidence": p.confidence,
            "tags": p.tags,
            "triggers": p.metadata.get("triggers") or [],
            "inputs": p.metadata.get("inputs") or [],
            "steps": p.metadata.get("steps") or [],
            "next": p.metadata.get("next"),
            "on_failure": p.metadata.get("on_failure"),
            "source": p.source,
            "created_at": p.created_at,
            "modified_at": p.modified_at,
        }
        for p in sorted(procs, key=lambda x: x.name)
    ]


@app.get("/api/node/{name}")
async def get_node(name: str):
    o = orch()
    nodes = o.graph.get_node_by_name(name)
    if not nodes:
        nodes = [n for n in o.graph.get_all_nodes() if name.lower() in n.name.lower()]
    if not nodes:
        raise HTTPException(404, f"Node '{name}' not found")
    node = nodes[0]

    def edge_row(nid, edata):
        n = o.graph.get_node(nid)
        return {
            "node_id": nid,
            "node_name": n.name if n else nid,
            "relation": edata.get("relation_type", "?"),
            "confidence": round(edata.get("confidence", 1.0), 4),
            "source": edata.get("source", "?"),
        }

    return {
        "id": node.id,
        "name": node.name,
        "type": node.node_type.value,
        "confidence": node.confidence,
        "tags": node.tags,
        "source": node.source,
        "created_at": node.created_at,
        "modified_at": node.modified_at,
        "file_path": node.file_path,
        "content": node.content,
        "history": node.history,
        "outbound_edges": [edge_row(tid, ed) for tid, ed in o.graph.get_outbound_edges(node.id)],
        "inbound_edges": [edge_row(sid, ed) for sid, ed in o.graph.get_inbound_edges(node.id)],
        "inferences": [
            {"relation": rel, "parent": parent, "confidence": round(conf, 4)}
            for rel, parent, conf in o.graph.infer_properties(node.id)
        ],
    }


@app.post("/api/consolidate")
async def consolidate():
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, orch().consolidate)


@app.post("/api/reload")
async def reload():
    def _reload():
        o = orch()
        o.reload_graph()
        o.retrieval_engine.rebuild_index()
        return {"status": "reloaded", "stats": o.get_graph_stats()}
    loop = asyncio.get_event_loop()
    return await loop.run_in_executor(_executor, _reload)


@app.get("/api/user")
async def get_user():
    """Return the current user model snapshot (name, preferences, etc.)."""
    return orch().get_user_snapshot()


@app.get("/api/self")
async def get_self():
    """Return the assistant's self-model snapshot."""
    return orch().get_self_snapshot()


@app.get("/api/persona")
async def get_persona():
    """Return the current persona snapshot."""
    o = orch()
    return o.get_persona_snapshot()


class PersonaUpdateRequest(BaseModel):
    trait: str
    value: float

@app.post("/api/persona")
async def update_persona(req: PersonaUpdateRequest):
    """Manually set a persona trait (0.05–0.95)."""
    try:
        orch().update_persona_trait(req.trait, req.value)
        return orch().get_persona_snapshot()
    except ValueError as exc:
        raise HTTPException(400, str(exc))


class PersonaTextRequest(BaseModel):
    persona_text: str = ""

@app.post("/api/persona/text")
async def set_persona_text(req: PersonaTextRequest):
    """Set the free-form persona description sent with every LLM call."""
    o = orch()
    o.evolver.profile.character_description = req.persona_text.strip()
    o.evolver.profile.character_name = ""
    o.evolver.profile.voice_style = ""
    o.evolver.profile.background = ""
    o.evolver.save()
    o.prediction_engine.persona = o.evolver.profile
    return {"persona_text": o.evolver.profile.character_description}


# ── System Prompt override ────────────────────────────────────────────────────

@app.get("/api/system-prompt")
async def get_system_prompt():
    """
    Return the full system prompt sent to the LLM.
    Shows CORE_RULES + the high_confidence mode block so the user sees
    everything that actually goes to the model.
    If the user has saved a custom prompt it is returned instead.
    """
    o = orch()
    custom = getattr(o.prediction_engine, "custom_system_prompt", "").strip()
    if custom:
        return {"system_prompt": custom, "is_custom": True}
    # Build the default: CORE_RULES + a representative mode block
    default_prompt = CORE_RULES + "\n\n" + _MODE_INSTRUCTIONS.get("high_confidence", "")
    return {"system_prompt": default_prompt, "is_custom": False}


class SystemPromptRequest(BaseModel):
    system_prompt: str = ""

@app.post("/api/system-prompt")
async def set_system_prompt(req: SystemPromptRequest):
    """
    Replace the system prompt sent to the LLM on every call.
    Pass an empty string to revert to the hardcoded default.
    """
    o = orch()
    o.prediction_engine.custom_system_prompt = req.system_prompt.strip()
    return {"system_prompt": o.prediction_engine.custom_system_prompt, "is_custom": bool(req.system_prompt.strip())}


@app.post("/api/reset")
async def reset_vault():
    """
    Full system reset — wipes ALL persistent state:
      • Moves every .md note to vault/meta/trash/  (recoverable)
      • Deletes vault/meta/self_model.json          (self-identity wiped)
      • Deletes vault/meta/persona.json             (persona traits wiped)
      • Rebuilds the in-memory graph from scratch   (empty)
      • Reinitialises self-model and persona to defaults in the live orchestrator

    Non-destructive for graph notes: all .md files go to trash and can be
    manually restored. self_model.json and persona.json are deleted (not trashed)
    because they are small and regenerated from bootstrap defaults on next load.
    """
    import shutil
    o = orch()
    vault_path = Path(VAULT_PATH)
    trash_dir  = vault_path / "meta" / "trash"
    trash_dir.mkdir(parents=True, exist_ok=True)

    # ── 1. Archive all graph node .md files ──
    moved = 0
    for md_file in vault_path.rglob("*.md"):
        if "trash" in md_file.parts:
            continue
        dest = trash_dir / md_file.name
        if dest.exists():
            dest = trash_dir / f"{md_file.stem}_{md_file.stat().st_mtime_ns}{md_file.suffix}"
        shutil.move(str(md_file), str(dest))
        moved += 1

    # ── 2. Delete meta files so they regenerate from bootstrap defaults ──
    meta_dir = vault_path / "meta"
    for meta_file in ("self_model.json", "persona.json", "user_model.json", "gamification.json"):
        p = meta_dir / meta_file
        if p.exists():
            p.unlink()

    # ── 3. Wipe in-memory graph ──
    o.graph.load([], [])
    o.retrieval_engine.rebuild_index()

    # ── 4. Reinitialise self-model to bootstrap defaults in the live orchestrator ──
    from src.self_model import SelfModel, IdentityResolver
    o.self_model = SelfModel(meta_dir / "self_model.json")
    o.identity_resolver = IdentityResolver(o.self_model)

    # ── 5. Reinitialise persona to defaults in the live orchestrator ──
    from src.persona import PersonaEvolver
    o.evolver = PersonaEvolver.load(meta_dir / "persona.json")
    o.prediction_engine.persona = o.evolver.profile

    # ── 6. Reinitialise user model + conversation state ──
    from src.social_model import UserModel, ConversationState, SocialResponder
    o.user_model = UserModel(meta_dir / "user_model.json")
    o.conversation_state = ConversationState()
    o.social_responder = SocialResponder(o.self_model, o.user_model, o.conversation_state)

    return {
        "status": "reset",
        "notes_archived": moved,
        "self_model_cleared": True,
        "persona_cleared": True,
        "user_model_cleared": True,
        "gamification_cleared": True,
        "stats": o.get_graph_stats(),
    }



@app.post("/api/engine")
async def set_engine(req: EngineRequest):
    o = orch()
    if req.engine == "template":
        o.prediction_engine = TemplatePredictionEngine()
    elif req.engine == "claude":
        o.prediction_engine = AnthropicPredictionEngine()
    elif req.engine == "openrouter":
        try:
            clean_key = (req.api_key or "").strip() or None
            o.prediction_engine = OpenRouterPredictionEngine(
                model=(req.model or "").strip() or None,
                api_key=clean_key,
            )
        except ValueError as exc:
            raise HTTPException(400, str(exc))
    elif req.engine == "ollama":
        o.prediction_engine = OllamaPredictionEngine(
            model=(req.model or "").strip() or None,
        )
    else:
        raise HTTPException(400, f"Unknown engine: {req.engine}")
    return {"engine": o.prediction_engine.name()}


@app.get("/api/models")
async def get_models():
    """Return the curated list of OpenRouter models for the UI picker."""
    return {"models": OPENROUTER_MODELS}


@app.get("/api/ollama-models")
async def get_ollama_models():
    """Return models available in the local Ollama instance."""
    import urllib.request, json as _json, os as _os
    base = _os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434/v1").rstrip("/")
    # Ollama's native tags endpoint lives one level up from the OpenAI-compat path
    tags_url = base.replace("/v1", "") + "/api/tags"
    try:
        with urllib.request.urlopen(tags_url, timeout=3) as resp:
            data = _json.loads(resp.read())
        models = [m["name"] for m in data.get("models", [])]
        return {"models": models, "available": True}
    except Exception as exc:
        return {"models": [], "available": False, "error": str(exc)}


class VerifyKeyRequest(BaseModel):
    api_key: str

@app.post("/api/verify-key")
async def verify_key(req: VerifyKeyRequest):
    """
    Test an OpenRouter key by fetching /api/v1/auth/key — a lightweight
    endpoint that returns account info if the key is valid, or a 401 error
    if it isn't. Never stores the key; purely diagnostic.
    """
    import httpx
    key = req.api_key.strip()
    if not key:
        return {"valid": False, "error": "No key provided"}
    try:
        async with httpx.AsyncClient(timeout=10) as client:
            r = await client.get(
                "https://openrouter.ai/api/v1/auth/key",
                headers={"Authorization": f"Bearer {key}"},
            )
        if r.status_code == 200:
            data = r.json().get("data", {})
            return {
                "valid": True,
                "label": data.get("label", ""),
                "usage": data.get("usage", 0),
                "limit": data.get("limit"),
                "is_free_tier": data.get("is_free_tier", False),
            }
        else:
            return {"valid": False, "status": r.status_code,
                    "error": r.json().get("error", {}).get("message", r.text[:200])}
    except Exception as exc:
        return {"valid": False, "error": str(exc)}


class SetEnvRequest(BaseModel):
    name: str
    value: str

@app.post("/api/setenv")
async def set_env(req: SetEnvRequest):
    """
    Set an environment variable in the server process so the next engine
    instantiation can pick it up. Only OPENROUTER_API_KEY and ANTHROPIC_API_KEY
    are accepted.
    """
    import os
    allowed = {"OPENROUTER_API_KEY", "ANTHROPIC_API_KEY"}
    if req.name not in allowed:
        raise HTTPException(400, f"Only {allowed} may be set via this endpoint")
    if req.value:
        os.environ[req.name] = req.value
    return {"status": "ok", "name": req.name}


# ------------------------------------------------------------------
# Static files + SPA fallback
# ------------------------------------------------------------------

app.mount("/static", StaticFiles(directory=str(STATIC_PATH)), name="static")


@app.get("/")
async def index():
    return FileResponse(str(STATIC_PATH / "index.html"))


# ------------------------------------------------------------------
# Entry point
# ------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    print(f"\n  Cognitive Architecture Web UI")
    print(f"  Local:   http://localhost:{args.port}")
    print(f"  Network: http://0.0.0.0:{args.port}\n")
    uvicorn.run(app, host=args.host, port=args.port)
