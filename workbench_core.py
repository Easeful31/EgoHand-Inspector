"""Local workbench helpers. Private data stays opt-in and read-only."""
import os
from pathlib import Path

from inspection_agent import ROOT, InspectionTools, retrieve
from multimodal_agent import EXPERIMENTS


def private_enabled():
    return os.getenv("EGOHAND_ENABLE_PRIVATE_WORKBENCH") == "1"


def clip_artifact(experiment, relative, root=ROOT):
    if not private_enabled():
        raise ValueError("private workbench disabled")
    if experiment not in EXPERIMENTS:
        raise ValueError("unknown experiment")
    root = Path(root).resolve()
    private = (root / "private_data").resolve()
    clip = (private / EXPERIMENTS[experiment]).resolve()
    if not private.is_relative_to(root) or not clip.is_relative_to(private):
        raise ValueError("invalid private directory")
    allowed = {
        "decoded_16joints.npz",
        "case_study/rgb_pose_comparison.mp4",
        "case_study/pose_comparison.mp4",
        "comparison/joint_disagreement.png",
        "offset_diagnostics/offset_diagnostics.png",
    }
    if relative not in allowed:
        raise ValueError("unknown artifact")
    path = (clip / relative).resolve()
    if not path.is_relative_to(clip) or not path.is_file():
        raise ValueError("artifact unavailable")
    return path


def local_analysis(experiment, root=ROOT):
    import numpy as np
    from scripts.build_case_study import load_decoded
    decoded = clip_artifact(experiment, "decoded_16joints.npz", root)
    stats = InspectionTools(decoded).execute("inspect_local_clip", {})
    data = load_decoded(decoded)
    wrist = np.linalg.norm(data["pred"][:, :, 0] - data["proposal"][:, :, 0], axis=-1)
    wrist[~data["valid"]] = np.nan
    return stats, wrist


def analyze_question(question, mode, experiment=None, consent=False, hybrid=False):
    if not isinstance(question, str) or not question.strip() or len(question) > 1800:
        raise ValueError("invalid question")
    if mode == "offline":
        if hybrid:
            from advanced_rag import hybrid_retrieve
            hits = hybrid_retrieve(question[:500])
        else:
            hits = retrieve(question[:500])
        return {"mode": mode, "evidence": hits, "tool_trace": [],
                "evidence_status": "retrieved" if hits else "no_successful_evidence"}
    from graph_agent import run_graph
    if mode == "text":
        if hybrid:
            from advanced_rag import HybridTools
            registry = HybridTools()
        else:
            registry = InspectionTools()
        return {"mode": mode, **run_graph(question, registry=registry)}
    if mode == "vision":
        if not private_enabled() or not consent or experiment not in EXPERIMENTS:
            raise ValueError("explicit private experiment authorization required")
        from multimodal_agent import MultimodalTools, VISION_TOOLS, VISION_SYSTEM
        # Validate the workbench's local-only scope before constructing the registry.
        clip_artifact(experiment, "decoded_16joints.npz")
        clip_artifact(experiment, "case_study/rgb_pose_comparison.mp4")
        registry = MultimodalTools(experiment, question, consent=True, hybrid=hybrid)
        return {"mode": mode, "experiment": experiment,
                **run_graph(question, registry=registry, tool_defs=VISION_TOOLS, system=VISION_SYSTEM)}
    raise ValueError("unknown mode")
