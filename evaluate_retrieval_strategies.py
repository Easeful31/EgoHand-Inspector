"""Small public-document retrieval benchmark, not LLM answer accuracy."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from inspection_agent import ROOT, document_chunks, retrieve

# Each gold group is a manually specified document and required text anchors.
# Matching all anchors in a single chunk counts as one relevant evidence group.
# Multiple overlapping chunks containing the same group are equivalent.
CASES = [
    ("q01", "开盖和Lego分别处理了多少帧？", [("EXPERIMENTS.md", ["egodex_add_remove_lid_v1", "288", "unseen_video_v12", "158"])]),
    ("q02", "两段操作的共同有效手部观测总共有多少？", [("README.md", ["446", "878"])]),
    ("q03", "为什么不能将这些关节差异解释为毫米级重建误差？", [("EXPERIMENTS.md", ["metric_scale_verified=false", "gt_used=false", "MPJPE"])]),
    ("q04", "两种操作的双手整体位置差异具体是多少？", [("EXPERIMENTS.md", ["0.429586", "0.392855", "0.431961", "0.406158"])]),
    ("q05", "消除手腕整体位移后，剩余关节差异的数值是多少？", [("EXPERIMENTS.md", ["0.093486", "0.086620", "0.036651", "0.034673"])]),
    ("q06", "哪段动作的手腕位置偏移更接近恒定值？", [("EXPERIMENTS.md", ["残差尤其小", "随时间的变化更明显"])]),
    ("q07", "未见视频究竟对应哪一个积木操作实验？", [("EXPERIMENTS.md", ["未见视频", "part1_assemble_disassemble_legos_0.mp4"])]),
    ("q08", "开盖片段哪些时间索引值得人工检查？", [("EXPERIMENTS.md", ["164", "235–243", "77–82"])]),
    ("q09", "旧版保存的手部关节点重新解码后是否数值一致？", [("EXPERIMENTS.md", ["egodex_add_remove_lid_v1", "unseen_video_v12", "0.0"])]),
    ("q10", "系统如何把真实视频和空间关节点一起展示？", [("EXPERIMENTS.md", ["rgb_pose_comparison.mp4", "拼接预览"])]),
    ("q11", "画面与三维轨迹的逐帧时间对应是否已独立确认？", [("EXPERIMENTS.md", ["逐帧对应仍需人工核实"])]),
    ("q12", "自动筛出的待检查位置能否直接标注为模型失败？", [("EXPERIMENTS.md", ["任何候选都不直接标为模型失败"])]),
    ("q13", "比较两段实验的平均偏移残差与对应视频场景", [("EXPERIMENTS.md", ["0.137624", "0.127593", "0.026246", "0.045383"]), ("EXPERIMENTS.md", ["part1_add_remove_lid_0.mp4", "part1_assemble_disassemble_legos_0.mp4"])]),
    ("q14", "三维手部预测差异能否证明时序模型比原始输入更准确？", [("EXPERIMENTS.md", ["尚不能证明 StableHand 比输入", "更准确或者更差"])]),
    ("q15", "一帧108维双手状态最终解码成什么形式？", [("README.md", ["108", "16 个三维关节"])]),
]


def gold_sets(chunks, groups):
    sets = []
    for doc, anchors in groups:
        relevant = {c["source"] for c in chunks if c["source"].startswith(doc + ":")
                    and all(anchor in c["text"] for anchor in anchors)}
        if not relevant:
            raise ValueError(f"gold group unmatched: {doc} {anchors}")
        sets.append(relevant)
    return sets


def score_ranking(sources, groups, k):
    sources = list(dict.fromkeys(sources))[:k]
    relevant = set().union(*groups)
    first = next((i for i, source in enumerate(sources, 1) if source in relevant), None)
    found = set(sources)
    return {
        "hit": int(first is not None),
        "recall": len(found & relevant) / len(relevant),
        "reciprocal_rank": 1 / first if first is not None else 0.0,
        "evidence_group_recall": mean(int(bool(found & group)) for group in groups),
    }


def evaluate(k=4, lexical_only=False):
    if not 1 <= k <= 20:
        raise ValueError("k must be 1–20")
    chunks = list(document_chunks())
    gold = [(ident, q, gold_sets(chunks, groups)) for ident, q, groups in CASES]
    methods = {"lexical": lambda q: retrieve(q, limit=k)}
    if not lexical_only:
        from advanced_rag import get_index
        index = get_index()
        methods.update({"dense": lambda q: index.dense_search(q, k),
                        "hybrid": lambda q: index.search(q, k)})
    results = {}
    for name, search in methods.items():
        cases = []
        for ident, question, groups in gold:
            sources = [r["source"] for r in search(question)]
            cases.append({"id": ident, "query": question, "sources": sources,
                          "gold_groups": [sorted(g) for g in groups],
                          **score_ranking(sources, groups, k)})
        results[name] = {
            f"hit@{k}": mean(c["hit"] for c in cases),
            f"recall@{k}": mean(c["recall"] for c in cases),
            f"mrr@{k}": mean(c["reciprocal_rank"] for c in cases),
            f"evidence_group_recall@{k}": mean(c["evidence_group_recall"] for c in cases),
            "cases": cases,
        }
    fingerprint = hashlib.sha256(json.dumps(chunks, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    return {"benchmark": "15 hand-authored in-domain public-document queries",
            "k": k, "query_count": len(gold), "chunk_count": len(chunks),
            "corpus_sha256": fingerprint, "embedding_model": None if lexical_only else os.getenv("EGOHAND_EMBEDDING_MODEL", "BAAI/bge-m3"),
            "results": results}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--lexical-only", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    report = evaluate(a.k, a.lexical_only)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "results": {name: {k: v for k, v in r.items() if k != "cases"}
                     for name, r in report["results"].items()}}, ensure_ascii=False, indent=2))
