# RAG 回归实测记录（2026-12-05）

## 测试背景

在第一视角双手三维轨迹质检系统中，使用服务器上的 BGE-M3、Qdrant 本地内存索引、RRF 混合检索、LangGraph 及 DeepSeek API，通过 FastAPI 的 `POST /agent/chat` 对公开实验文档执行问答。本记录来自优化前后两次真实终端返回的 JSON，而非模拟 LLM 或合成数据测试。

- 优化前代码：[2df65f1](https://github.com/Easeful31/EgoHand-Inspector/commit/2df65f10d9a7db7c4e129c808a3fa89c7e4bd64f)（进阶模块合并后的基线）。
- 优化后代码：[c62ae9b](https://github.com/Easeful31/EgoHand-Inspector/commit/c62ae9b068620a8c51df7ed245472f002b991f7f)，随后通过 [PR #3](https://github.com/Easeful31/EgoHand-Inspector/pull/3) 合入主分支 [1f21bef](https://github.com/Easeful31/EgoHand-Inspector/commit/1f21bef561aef50aa8949ae6c9e2ba378d9a231c)。
- 测试请求：`{"question":"比较开盖和Lego实验的手腕偏移","mode":"hybrid","engine":"langgraph"}`。

## 问题定位与修复

| 现象 | 原因 | 修复 |
| --- | --- | --- |
| Lego 数值未正确识别 | 固定行数窗口截断数据表；“未见视频”与 Lego 的对应关系不在检索上下文内 | 扩展与 Markdown 表格相交的窗口至完整表格；在实验文档中明确别名 |
| 同一证据多次返回 | 原逻辑按整个字典比较，RRF 分数不同即被视作不同证据 | 以文件名及行范围构成的 source 为键去重，保留最高 RRF 分数 |
| 反复检索 | 上下文不完整，模型尝试多次补充证据 | 关键词与向量索引使用统一切分逻辑，提高证据完整性 |

修复未改变 StableHand、proposal、MANO、原始视频或实验数值；新增表格完整性与证据去重回归测试。

## 实测对比

| 指标 | 优化前 | 优化后 | 相对变化 |
| --- | ---: | ---: | ---: |
| 模型调用轮次（rounds） | 4 | 2 | -50% |
| 工具调用次数（tool_trace 长度） | 5 | 2 | -60% |
| 工具调用成功数 | 5/5 | 2/2 | 均成功 |
| 证据条目数（evidence 长度） | 17 | 4 | -76.47% |
| 不同 source 数 | 6 | 4 | - |
| 相同 source 的重复条目数 | 11 | 0 | -100% |
| evidence_status | retrieved | retrieved | - |
| 数据对比任务 | 失败 | 通过 | - |

优化前回答摘录：“无法给出 Lego 的手腕偏移数值，现有记录中缺少该数据”。该结论错误：Lego 对应实验 `unseen_video_v12`，其数值已经存在于实验记录中。

优化后回答正确关联两个实验名称，并返回完整的四行数据：

| 片段 | 手 | 手腕差异均值 | 去手腕平移后的16关节差异均值 | 扣除平均偏移后的手腕残差 |
| --- | --- | ---: | ---: | ---: |
| EgoDex 开盖 | 左 | 0.429586 | 0.093486 | 0.137624 |
| EgoDex 开盖 | 右 | 0.392855 | 0.086620 | 0.127593 |
| Lego | 左 | 0.431961 | 0.036651 | 0.026246 |
| Lego | 右 | 0.406158 | 0.034673 | 0.045383 |

优化后实际返回的证据来源（对应修复版本的行号）：

- `EXPERIMENTS.md:L18-L26`：完整差异数据表。
- `EXPERIMENTS.md:L25-L34`：偏移解释及重新解码一致性。
- `README.md:L43-L52`：完整手腕偏移汇总表。
- `EXPERIMENTS.md:L37-L45`：候选复核位置。

数值为两组预测之间的原始坐标差异，不是 GT 误差，未验证米制尺度；候选帧不等于已确认错误。模型关于快速运动或旋转的解释仍需人工复核。

## 复现

分别在对应代码版本、已配置文本模型 API、已安装 BGE-M3 依赖的环境中启动 FastAPI，发送同一请求：

```bash
uvicorn service_api:app --host 127.0.0.1 --port 8000
```

```bash
curl -s http://127.0.0.1:8000/agent/chat \
  -H 'Content-Type: application/json' \
  -d '{"question":"比较开盖和Lego实验的手腕偏移","mode":"hybrid","engine":"langgraph"}' \
  | python -m json.tool --no-ensure-ascii
```

比较 `rounds`、`tool_trace`、`evidence`、不同 `source` 的数量，并人工检查回答是否完整、数值及引用是否正确。历史行号对应历史提交，后续文档编辑可能改变行号或检索排序。

## 结论与限制

本记录只证明一次同题前后实测中的调用次数、证据冗余及回答完整性的改善。LLM 输出存在随机性，未测量实际 Token、延迟、费用，未完成全知识库 Hit@K、Recall@K、MRR 或多次重复试验。不能据此声称系统整体提速 50% 或成本下降 76.5%。

公开记录保留请求、统计、关键回答摘录、数值及引用，不包含 API 密钥、服务器地址、私有视频或完整原始日志。
