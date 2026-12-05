"""Local-only API. No uploaded files, arbitrary paths or public deployment by default."""
import os
from collections import OrderedDict
from threading import Lock
from uuid import uuid4

from fastapi import FastAPI, HTTPException
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from typing import Literal

from inspection_agent import ROOT, InspectionTools, retrieve, run_agent, api_chat

app = FastAPI(title="EgoHand Inspector", version="0.2.0")
_reports = OrderedDict()
_lock = Lock()


class Search(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    mode: Literal["lexical", "hybrid"] = "lexical"


class Chat(BaseModel):
    question: str = Field(min_length=1, max_length=4000)
    mode: Literal["lexical", "hybrid"] = "lexical"
    engine: Literal["native", "langgraph"] = "langgraph"


def store(result):
    key = uuid4().hex
    with _lock:
        _reports[key] = result
        while len(_reports) > 100:
            _reports.popitem(last=False)
    return {"report_id": key, **result}


@app.get("/health")
def health():
    return {"status": "ok", "llm_configured": bool(os.getenv("OPENAI_API_KEY") and os.getenv("EGOHAND_MODEL")),
            "note": "configuration only; no live API probe"}


@app.get("/experiments")
def experiments():
    return {"source": "EXPERIMENTS.md", "experiments": [
        {"id": "egodex_add_remove_lid_v1", "frames": 288},
        {"id": "unseen_video_v12", "frames": 158}],
        "ground_truth_used": False, "metric_scale_verified": False}


@app.post("/retrieve")
def search(req: Search):
    try:
        if req.mode == "hybrid":
            from advanced_rag import hybrid_retrieve
            hits = hybrid_retrieve(req.query)
        else:
            hits = retrieve(req.query)
        return {"hits": hits, "mode": req.mode}
    except (ImportError, ValueError, OSError, RuntimeError):
        raise HTTPException(503, "Retrieval unavailable; check dependencies and model cache") from None


@app.post("/inspect")
def inspect():
    decoded = os.getenv("EGOHAND_LOCAL_DECODED")
    if not decoded:
        raise HTTPException(403, "Operator has not configured a local decoded clip")
    try:
        return store(InspectionTools(decoded).execute("inspect_local_clip", {}))
    except (ValueError, OSError, ImportError):
        raise HTTPException(422, "Configured clip cannot be analyzed") from None


@app.post("/agent/chat")
def chat(req: Chat):
    try:
        # API Agent does not access local private clips.
        if req.mode == "hybrid":
            from advanced_rag import HybridTools
            registry = HybridTools()
        else:
            registry = InspectionTools()
        if req.engine == "langgraph":
            from graph_agent import run_graph
            result = run_graph(req.question, registry=registry)
        else:
            result = run_agent(req.question, api_chat, registry)
        return store(result)
    except (ImportError, ValueError, OSError, RuntimeError, KeyError):
        raise HTTPException(503, "Agent unavailable; check model and dependencies") from None


@app.get("/reports/{report_id}")
def report(report_id: str):
    with _lock:
        result = _reports.get(report_id)
    if result is None:
        raise HTTPException(404, "Report not found or expired")
    return {"report_id": report_id, **result}


app.mount('/review', StaticFiles(directory=ROOT / 'web', html=True), name='evidence-browser')
