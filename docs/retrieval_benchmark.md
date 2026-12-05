# 检索策略对照评估

使用相同的公开文档、表格完整性切分与15道固定领域问题，比较关键词匹配、BGE-M3/Qdrant 纯向量相似度检索及 RRF 混合检索。每个问题预先指定一组或多组证据锚点，由文档名称和必须同时出现的文本构成；启动时检查全部标注能在当前语料中匹配。重叠切分中包含相同锚点的片段均视为相关。

- Hit@K：前K条是否包含至少一个相关片段，按问题平均。
- Recall@K：前K条召回的相关片段占全部标注相关片段的比例，按问题平均。
- MRR@K：首个相关片段的排名倒数，未命中记0，按问题平均。
- Evidence group recall@K：前K条覆盖的不同证据组比例，避免把重复文本当成多项独立事实。

```bash
python evaluate_retrieval_strategies.py --k 4 --out private_data/retrieval_benchmark_k4.json
python evaluate_retrieval_strategies.py --k 4 --lexical-only
```

真实模型需已安装 requirements-embedding.txt，并在当前命令设置个人模型缓存目录（如需）。完整报告包含逐问题来源、标注、指标、语料 SHA-256；不调用文本或视觉 API，不上传私有数据。现有原生检索评估脚本保持不变。该小型领域测试集为手工构建，非独立随机抽样，不代表泛化检索质量；不得将检索命中率表述为 LLM 答案准确率。真实三种方法的结果待服务器实测，不预设混合检索优于单一方法。
