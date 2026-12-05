"""Offline retrieval regression: fixed public-document queries, not LLM accuracy."""
import json
from inspection_agent import retrieve

CASES = [
    ("446 帧 878", "878"),
    ("Lego 手腕偏移 残差", "0.0262"),
    ("MPJPE GT 原始坐标", "MPJPE"),
    ("候选复核位置 235", "235"),
    ("MANO 重新解码 16 关节", "16"),
]

def evaluate():
    rows = []
    for query, expected in CASES:
        hits = retrieve(query)
        rows.append({"query": query, "expected_text": expected,
                     "hit": any(expected in h["text"] for h in hits),
                     "sources": [h["source"] for h in hits]})
    return {"evaluation": "offline lexical retrieval hit@4 on fixed public-document queries",
            "hits": sum(r["hit"] for r in rows), "total": len(rows), "cases": rows}

if __name__ == "__main__":
    report = evaluate()
    print(json.dumps(report, ensure_ascii=False, indent=2))
