# 实验分析 Agent

在原有质检工具之外，新增一个只读实验助手入口 `inspection_agent.py`。不改变原模型和数据，也不重新运行 StableHand。

## 运行

在仓库根目录执行。离线检索不需要模型或密钥：

```bash
python inspection_agent.py "Lego 手腕偏移" --retrieve-only
```

使用支持 Chat Completions 工具调用的兼容服务：

```bash
export OPENAI_API_KEY='your-key'
export EGOHAND_MODEL='your-tool-capable-model'
# 如使用其他兼容服务，设置 OPENAI_BASE_URL（含 /v1）
python inspection_agent.py "比较开盖和 Lego 的手腕偏移，说明哪些结论不能得出"
```

API 密钥只从环境变量读取，请勿提交密钥。真实 API 调用需要自备服务和额度。默认仅检索公开仓库中的实验文档。离线模式仅执行检索，不冒充 LLM 推理。

可选：使用自己有权处理的本地已解码 NPZ 进行诊断，复用现有分析和候选帧筛选代码。**这会将派生统计和候选帧信息发送给配置的模型服务**，仅在数据许可允许时启用：

```bash
python inspection_agent.py "统计左右手差异并列出复核候选" --decoded /path/to/decoded.npz --allow-send-local-stats
```

模型不能指定任意文件路径，工具不能执行 shell、修改文件或发起训练。

## 实现

- 通过 Chat Completions 的 JSON Schema 工具定义实现 Function Calling。模型返回 tool_calls，Python 校验参数、执行白名单工具，并以 tool 消息回传结果。
- Agent Loop 最多六轮，每轮至多八个调用，达到上限时报错；返回调用记录便于调试。
- 文档检索使用英文词和中文二字词的重叠评分，返回原文和行号。这是轻量检索增强生成基线，不是向量检索或 LangChain 实现。
- 本地诊断复用 `scripts/diagnose_real_offsets.py` 和 `scripts/build_case_study.py`，统计由确定性代码计算，而不是 LLM 生成。
- 系统提示要求说明 GT、尺度及候选帧限制；提示不是绝对防幻觉保证，回答仍需复核。

## 测试

```bash
python -m unittest discover -s tests -p test_inspection_agent.py -v
```

测试使用模拟模型响应和合成 NPZ，覆盖检索、工具调用、未知工具、文件路径限制、轮次上限及本地诊断。不代表真实模型的任务成功率或真实数据精度。真实 API 和数据的端到端效果需要另行验证。

## 独立交互界面

```bash
python -m pip install -r requirements-dashboard.txt
streamlit run agent_dashboard.py
```

页面保留开盖和 Lego 的真实三维关节对比 GIF、原始实验报告；实验助手标签页支持离线检索或已配置 API 的 LLM 模式、证据展示、调用记录和 JSON 导出。界面默认不接收本地私有 NPZ；本地统计的显式授权入口仍为 CLI。当前模型不直接读取视频像素，不能称为视频 VLM。

## 离线检索回归评估

```bash
python evaluate_agent_retrieval.py
```

固定问题集检查公开实验文档中预期证据是否出现在前4条结果中（hit@4）。这只是小规模检索回归检查，不代表真实大模型回答准确率、Agent 任务成功率或泛化效果。模型回答和工具返回的证据分别保留，若未取得证据，界面明确标记未验证。