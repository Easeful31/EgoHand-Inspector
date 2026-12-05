"""LangGraph version of the original bounded agent, with injectable chat transport."""
import json
from typing import TypedDict

from inspection_agent import SYSTEM, TOOLS, api_chat, InspectionTools, add_evidence


class State(TypedDict):
    messages: list
    trace: list
    evidence: list
    rounds: int
    answer: str


def run_graph(question, chat=api_chat, registry=None, max_rounds=6, tool_defs=None, system=SYSTEM):
    from langgraph.graph import StateGraph, START, END
    if not isinstance(question, str) or not question.strip() or len(question) > 4000:
        raise ValueError("invalid question")
    if not 1 <= max_rounds <= 10:
        raise ValueError("invalid round limit")
    registry = registry if registry is not None else InspectionTools()
    tool_defs = TOOLS if tool_defs is None else tool_defs

    def model(state):
        if state["rounds"] >= max_rounds:
            raise RuntimeError("agent reached its round limit")
        reply = chat(state["messages"], tool_defs)
        calls = reply.get("tool_calls") or []
        if len(calls) > 8:
            raise RuntimeError("too many tool calls")
        content = reply.get("content")
        if not calls and (not isinstance(content, str) or not content.strip()):
            raise RuntimeError("model returned no answer")
        return {"messages": state["messages"] + [
            {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}],
            "rounds": state["rounds"] + 1, "answer": "" if calls else content}

    def tools(state):
        messages, trace, evidence = list(state["messages"]), list(state["trace"]), list(state["evidence"])
        for call in messages[-1]["tool_calls"]:
            name = call["function"]["name"]
            try:
                raw = call["function"].get("arguments", "{}")
                if not isinstance(raw, str) or len(raw) > 2000:
                    raise ValueError("invalid arguments")
                result = registry.execute(name, json.loads(raw))
            except (ValueError, TypeError, KeyError, OSError, ImportError, RuntimeError):
                result = {"error": "Tool execution failed"}
            trace.append({"tool": name, "ok": "error" not in result})
            if "error" not in result:
                if name == "search_experiment_docs":
                    for hit in result["hits"]:
                        add_evidence(evidence, hit)
                elif "source" in result:
                    add_evidence(evidence, result)
            messages.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False, allow_nan=False)})
        return {"messages": messages, "trace": trace, "evidence": evidence}

    graph = StateGraph(State)
    graph.add_node("model", model)
    graph.add_node("tools", tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", lambda s: "finish" if s["answer"] else "tools",
                                {"finish": END, "tools": "tools"})
    graph.add_edge("tools", "model")
    result = graph.compile().invoke({"messages": [{"role": "system", "content": system},
        {"role": "user", "content": question}], "trace": [], "evidence": [], "rounds": 0, "answer": ""},
        config={"recursion_limit": max_rounds * 2 + 3})
    return {"answer": result["answer"], "tool_trace": result["trace"],
            "evidence": result["evidence"], "rounds": result["rounds"],
            "evidence_status": "retrieved" if result["evidence"] else "no_successful_evidence"}


if __name__ == "__main__":
    import argparse
    from advanced_rag import HybridTools
    p = argparse.ArgumentParser()
    p.add_argument("question")
    p.add_argument("--hybrid", action="store_true")
    args = p.parse_args()
    print(json.dumps(run_graph(args.question, registry=HybridTools() if args.hybrid else InspectionTools()),
                     ensure_ascii=False, indent=2))
