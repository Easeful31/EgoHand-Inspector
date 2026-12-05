# EgoHand Inspector

第一视角双手三维轨迹质检工具。

[![Tests](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/tests.yml) [![Advanced checks](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/advanced.yml/badge.svg?branch=main)](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/advanced.yml)

项目起源于 StableHand RGB 复现过程中对输出轨迹的检查。StableHand 与输入 proposal 有时存在明显的位置差异，仅靠三维视频很难判断是整体偏移还是局部关节变化。因此将轨迹统计、候选帧筛选和可视化单独做成工具，并加入实验文档检索及多模态复核功能。

## Demo

| 开盖操作 | Lego 组装与拆卸 |
| --- | --- |
| ![Lid operation](docs/demo/lid.gif) | ![Lego operation](docs/demo/lego.gif) |

上图来自真实模型输出。两段实验共 446 帧、878 个共同有效手-帧，自动筛选出 6 个待人工复核的位置。

## 快速启动

公开演示不需要 API 密钥、模型权重或私有实验数据。Python 3.11 环境下运行：

```bash
python -m pip install -r requirements-advanced.txt
streamlit run inspection_workbench.py --server.address 127.0.0.1 --server.port 8502
```

另一个终端可以启动独立 API：

```bash
uvicorn service_api:app --host 127.0.0.1 --port 8000
```

工作台入口为 `http://127.0.0.1:8502`，API 文档为 `http://127.0.0.1:8000/docs`。新增的 HTML/CSS/JavaScript 证据浏览器入口为 `http://127.0.0.1:8000/review/`，可以直接调用检索 API、筛选证据、读取及导出 JSON 报告。本地报告在浏览器内解析，不上传文件。新页面尚需实际浏览器联调。

使用 Docker Compose 部署公开工作台和 API：

```bash
OPENAI_API_KEY= EGOHAND_MODEL= INSTALL_EMBEDDING=0 docker compose -p egohand-inspector-demo up --build -d
```

默认宿主机端口为 18080（API）和 18502（工作台），均绑定本机。共享服务器先检查端口和资源许可，必要时通过 `EGOHAND_API_PORT` 和 `EGOHAND_WORKBENCH_PORT` 修改。部署后可用 `bash scripts/smoke_deployment.sh` 检查接口；结束时执行 `docker compose -p egohand-inspector-demo down`。

完整模型配置及授权实验运行方法见 [ADVANCED.md](ADVANCED.md) 和 [工作台说明](docs/workbench.md)。

## 轨迹检查

每帧 108 维双手状态使用原 MANO 前向运动学接口解码为左右手各 16 个三维关节。只在两组预测共同有效的帧上计算差异，保留缺失帧信息。

| 片段 | 帧数 | 左手有效帧 | 右手有效帧 |
| --- | ---: | ---: | ---: |
| 开盖操作 | 288 | 279 | 283 |
| Lego 组装与拆卸 | 158 | 158 | 158 |

| 片段 | 手 | 平均手腕差异 | 去均值偏移残差 |
| --- | --- | ---: | ---: |
| 开盖 | 左 | 0.4296 | 0.1376 |
| 开盖 | 右 | 0.3929 | 0.1276 |
| Lego | 左 | 0.4320 | 0.0262 |
| Lego | 右 | 0.4062 | 0.0454 |

Lego 片段的残差较小，说明两组预测更接近固定平移；开盖片段的相对偏移变化更明显。重新解码的关节与原工程保存结果在共同有效帧上数值一致。

这些差异使用原始坐标单位，不是 GT 误差或 MPJPE。尚未独立验证绝对尺度及 RGB 与三维数据的逐帧对应。详细计算见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 实验助手

文档检索使用关键词匹配与 BGE-M3 向量编码，Qdrant 保存进程内向量索引，RRF 融合两路排名。LangGraph 通过 Function Calling 调用统计、文档检索、候选筛选和视觉复核工具，限制调用轮次及复核次数。

两次真实多模态任务的工具调用全部成功（11/11），筛选 6 个候选位置，其中 4 处调用 VLM 复核。VLM 的观察和原因假设需要人工确认，不能作为已确认的模型故障。相关记录见 [多模态联调](docs/multimodal_regression_2026-12-05.md)。

### 检索策略对照评估

15 道手工标注领域问题，56 个文档片段，BGE-M3 模型，Top-4：

| 指标 | 关键词 | 纯向量 | 混合 |
| --- | ---: | ---: | ---: |
| Hit@4 | 66.67% | 80.00% | 80.00% |
| Recall@4 | 55.56% | 66.67% | 68.89% |
| MRR@4 | 0.4389 | 0.5167 | 0.6111 |
| 证据组召回率 | 63.33% | 80.00% | 76.67% |

混合检索的 MRR@4 相较关键词提升 39.24%，但证据组召回率略低于纯向量检索。一次真实 API 回归中，修复 Markdown 表格切分和证据重复问题后，模型调用轮次从 4 降至 2，检索调用从 5 次降至 2 次，证据条目从 17 条降至 4 条。以上结果仅对应记录中的测试版本和语料，不代表通用检索效果。

[检索评估与复现](docs/retrieval_benchmark.md) · [RAG 回归记录](docs/rag_regression_2026-12-05.md)

## 代码结构

```text
scripts/                    MANO 解码、轨迹统计、候选筛选、部署检查
inspector.py                通用 21 关节评测
inspection_agent.py         基础工具调用与关键词检索
advanced_rag.py             BGE-M3 / Qdrant / RRF
graph_agent.py              LangGraph 文本 Agent
multimodal_agent.py         多模态工具调度
vision_review.py            VLM 复核
inspection_workbench.py     Streamlit 工作台
service_api.py              FastAPI 服务
web/                        HTML / CSS / JavaScript 证据浏览器
tests/                      Python 单元测试
compose.yaml                容器运行配置
```

## 实验与使用说明

- [视觉实验及数据定义](EXPERIMENTS.md)
- [系统架构](docs/architecture.md)
- [原有 StableHand 数据处理](SERVER_WORKFLOW_中文.md)
- [模型、API 和 Docker 配置](ADVANCED.md)
- [Docker 实测记录](docs/docker_validation_2026-12-05.md)
- [工作台使用](docs/workbench.md)

原有视觉质检、三种 Agent 模式在宿主机完成了联调；轻量 Docker 已验证双容器、健康检查、公开页面和关键词检索，未在容器内验证完整 Embedding/LLM/VLM。新证据浏览器和 Shell 检查脚本属于后续新增功能。原始视频、模型权重、密钥和私有实验文件不进入公开仓库。
