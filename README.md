# EgoHand Inspector

**第一视角双手三维轨迹质检与多模态分析工作台**  
Egocentric 3D Hand Trajectory Inspection

[![Unit tests](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/tests.yml) [![Advanced checks](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/advanced.yml/badge.svg?branch=main)](https://github.com/Easeful31/EgoHand-Inspector/actions/workflows/advanced.yml)

面向机器人操作数据的质量检查，EgoHand Inspector 读取 StableHand RGB 已保存的双手预测及其输入 proposal，通过 MANO 解码、轨迹差异统计和候选帧筛选定位需要人工复核的片段。结合混合 RAG、LangGraph 与视觉语言模型，支持基于实验记录、RGB 画面及三维关节图的自然语言分析和证据追溯。

[演示与实验](#demo) · [快速启动](#快速启动) · [系统架构](docs/architecture.md) · [量化评估](#检索策略对照评估) · [部署实测](docs/docker_validation_2026-12-05.md)

## 实测概览

| 模块 | 结果 |
| --- | --- |
| 真实视觉实验 | 2个操作场景，446 帧，878 个共同有效手-帧 |
| 多模态任务 | 2次真实联调，11/11次工具调用成功，4处候选完成 VLM 复核 |
| 混合检索 | 15道领域问题，Hit@4 80%，MRR@4 0.6111 |
| 工程优化 | 单问题回归检索调用由5次降至2次，证据条目由17条降至4条 |
| 部署 | Streamlit 工作台、FastAPI、Docker Compose 基础部署及浏览器验收 |

以上均为已记录的实际实验，测试范围与限制见各模块说明。

## Demo

开盖操作

![Lid operation](docs/demo/lid.gif)

Lego 组装与拆卸

![Lego operation](docs/demo/lego.gif)

以上为真实模型输出的三维关节对比。

## 主要功能

- **手部参数解码**：通过原 MANO 前向运动学接口，将每帧 108 维双手状态转换为左右手各 16 个三维关节。
- **轨迹检查**：检查时间戳、有效帧及非有限数值，在共同有效帧上比较两组输出，保留缺失帧信息。
- **手腕偏移分析**：分别统计手腕位置差异、去除手腕平移后的关节差异，以及扣除平均偏移后的轨迹残差，用于区分近似固定的偏移与随时间变化的差异。
- **片段筛选与可视化**：按关节差异和偏移变化选出复核位置，生成三维对比图、轨迹视频及满足配对条件的 RGB 拼接预览。
- **批量处理**：自动发现兼容的推理输出，调用原模型环境完成解码，统一导出 CSV、JSON、图表和 Markdown 报告。

技术栈：Python · NumPy · MANO · Matplotlib · FFmpeg · BGE-M3 · Qdrant · RRF · LangGraph · OpenAI 兼容 LLM/VLM API · FastAPI · Streamlit · Docker Compose · GitHub Actions

## 真实数据实验

在两段第一视角操作视频的 StableHand 已保存预测上完成测试，共 446 帧、878 个共同有效手-帧。两段均生成三维对比视频及 RGB 拼接预览，并筛出 6 个待复核位置。

| 操作场景 | 帧数 | 左手共同有效帧 | 右手共同有效帧 |
| --- | ---: | ---: | ---: |
| 开盖操作 | 288 | 279 | 283 |
| Lego 组装与拆卸 | 158 | 158 | 158 |

使用同一 MANO 解码接口重新解码 StableHand 预测，与原工程保存的 `hands_world.npz` 进行比较。两个片段在共同有效帧上的关节数值差异均为 0。

### 手腕偏移分析

两段视频的输出差异主要体现在手腕位置，但偏移随时间变化的程度并不相同。

| 片段 | 手 | 平均手腕差异 | 去除平均偏移后的手腕残差 |
| --- | --- | ---: | ---: |
| 开盖 | 左 | 0.4296 | 0.1376 |
| 开盖 | 右 | 0.3929 | 0.1276 |
| Lego | 左 | 0.4320 | 0.0262 |
| Lego | 右 | 0.4062 | 0.0454 |

Lego 片段中，两组轨迹之间的偏移更接近固定平移；开盖片段中，偏移的时间变化更明显。因此，直接根据两组关节位置的差异判定模型失效并不合适，需要进一步结合坐标定义和原始画面判断。

上述数值使用原始坐标单位，表示 StableHand 与输入 proposal 的差异，并非 GT 误差。详细统计见 [EXPERIMENTS.md](EXPERIMENTS.md)。

## 实验分析 Agent

在原有计算机视觉质检流程上增加自然语言交互：用户可以查询实验记录，调用已有的轨迹统计及候选帧分析工具，并查看引用证据和工具执行记录。

- **视觉层**：保留第一视角 RGB 配对预览、MANO 三维关节解码、双手时序轨迹与模型差异分析。
- **应用层**：通过 LLM API、Function Calling 和有限轮次 Agent Loop 调度只读分析工具。
- **证据层**：检索公开实验文档、返回来源行号，记录实际工具结果；未获得证据时明确提示。
- **交互层**：独立 Streamlit 页面同时展示原有真实视觉 Demo 和实验助手，支持离线检索和分析记录导出。

视觉质检由既有计算机视觉代码完成；基础文本 Agent 使用文档和结构化统计，多模态 Agent 可另行调用 VLM 复核 RGB 与三维关节图。原有实验结果不等同于 Agent 的实测效果。

```bash
python -m pip install -r requirements-dashboard.txt
streamlit run agent_dashboard.py
```

详见 [Agent 使用与测试说明](AGENT.md)。

## AI 分析与工程实现

BGE-M3 与 Qdrant 构建向量索引，结合关键词匹配和 RRF 融合检索结果；LangGraph 负责有限轮次的工具调度。独立 FastAPI 服务提供检索与文本 Agent 接口，Streamlit 工作台直接复用 Python 分析模块。真实模型与多模态验证需使用授权数据和自备 API。详见 [架构说明](docs/architecture.md) 与 [模块运行说明](ADVANCED.md)。

### 多模态实测与工具调度

已通过独立 VLM 入口完成开盖实验第164帧的真实 API 联调：联合输入 RGB、三维关节对比及 NPZ 派生统计，返回可见观测、候选帧依据和未验证原因。左腕偏移变化率峰值为 14.4118 原始坐标单位/秒，中位数为 0.3151；候选窗口为160–168帧。该结果不是 GT 误差、物理速度或已确认故障；RGB 与三维内容逐帧对应仍待核实。

多模态 LangGraph Agent 在开盖与 Lego 两个真实场景中完成自动化联调，按任务授权调用轨迹分析、候选筛选、视频抽帧和 VLM 复核工具。Lego 任务同时实际调用混合 RAG。

| 实测指标 | 开盖 | Lego | 合计 |
| --- | ---: | ---: | ---: |
| 分析帧数 | 288 | 158 | 446 |
| 成功工具调用 | 5/5 | 6/6 | 11/11 |
| 自动筛选候选 | 3 | 3 | 6 |
| VLM 复核候选 | 2 | 2 | 4 |
| 返回证据 | 5 | 9 | 14 |

以上为各场景一次真实任务的运行记录，不代表视觉诊断准确率或总体任务成功率。详见 [自动化多模态联调记录](docs/multimodal_regression_2026-12-05.md) 和 [ADVANCED.md](ADVANCED.md)。

### RAG 工程优化实测

在真实 FastAPI + LangGraph + DeepSeek 调用中，发现固定行数切分截断 Markdown 表格、实验别名不统一，以及同一来源因检索分数变化被重复记录的问题。通过表格完整性切分、实验别名统一和按来源去重进行修复。

| 指标 | 优化前 | 优化后 | 变化 |
| --- | ---: | ---: | ---: |
| 模型调用轮次 | 4 | 2 | 减少 50% |
| 检索工具调用次数 | 5 | 2 | 减少 60% |
| 返回证据条目数 | 17 | 4 | 减少 76.5% |
| 实验数据对比 | 错误判定数据缺失 | 完整返回两段实验数据 | 回归通过 |

以上为同一问题在真实 API 中各执行一次的前后对比，不代表全知识库平均性能，也不等同于 Token 消耗或延迟降幅。详细记录、代码版本及复现方式见 [RAG 回归实测记录](docs/rag_regression_2026-12-05.md)。

### 检索策略对照评估

在15道领域问题、56个文档片段上完成 BGE-M3 真实检索测试（Top-4）。

| 指标 | 关键词 | 纯向量 | 混合检索 |
| --- | ---: | ---: | ---: |
| Hit@4 | 66.67% | 80.00% | 80.00% |
| Recall@4 | 55.56% | 66.67% | 68.89% |
| MRR@4 | 0.4389 | 0.5167 | 0.6111 |
| 证据组召回率 | 63.33% | 80.00% | 76.67% |

混合检索相较关键词检索的 Hit@4、Recall@4、MRR@4 分别相对提升20%、24%、39.24%；相较纯向量检索的 MRR@4 提升18.28%，但证据组召回率略低。详见 [检索策略对照评估](docs/retrieval_benchmark.md)。以上为特定历史语料上的小规模测试，不代表通用检索性能。

### 统一质检工作台

新增 `inspection_workbench.py`，集成公开 Demo、授权本地视频与候选帧复核、轨迹曲线、离线检索、文本及多模态 Agent、证据与报告导出。默认不读取私有数据；仅允许在本机或可信 SSH 隧道中使用。已由操作者在服务器验证场景切换、视频播放、轨迹曲线、候选帧抽取及三种 Agent 分析模式；报告下载仍需单独确认。

```bash
streamlit run inspection_workbench.py --server.address 127.0.0.1 --server.port 8502
```

详见 [工作台说明](docs/workbench.md)。Docker Compose 默认部署公开工作台及独立 API，已在真实服务器通过镜像构建、双容器启动、双服务健康检查和关键词检索接口验证。操作者同时确认了容器 API 文档、工作台页面与离线检索的浏览器交互验收。详见 [容器实测记录](docs/docker_validation_2026-12-05.md)。完整模型功能在宿主机 Conda 环境验证，未在轻量容器内重复部署。

## 快速启动

### Docker 公开演示

无需模型 API 或私有数据，默认运行轻量公开工作台和独立 FastAPI：

```bash
OPENAI_API_KEY= EGOHAND_MODEL= INSTALL_EMBEDDING=0 docker compose -p egohand-inspector-demo up --build -d
```

工作台默认地址为 `http://127.0.0.1:18502`，API 文档为 `http://127.0.0.1:18080/docs`。共享服务器须先确认资源许可与端口可用性；可通过 `EGOHAND_API_PORT` 和 `EGOHAND_WORKBENCH_PORT` 修改宿主机端口。结束后执行 `docker compose -p egohand-inspector-demo down`。完整模型功能在宿主机 Conda 环境验证，轻量容器不含 Embedding 模型和私有数据。

### Python 环境安装

建议使用 Python 3.11。按需安装依赖：`requirements.txt` 为视觉分析基础依赖，`requirements-advanced.txt` 包含工作台与 API，`requirements-embedding.txt` 额外提供向量模型依赖。

```bash
python -m pip install -r requirements-advanced.txt
streamlit run inspection_workbench.py --server.address 127.0.0.1 --server.port 8502
```

公开模式无需 API 密钥。完整本地实验、混合检索及 VLM 配置见 [工作台说明](docs/workbench.md) 和 [进阶运行说明](ADVANCED.md)。

### 运行已有 StableHand 结果

将本仓库放在 StableHand RGB 部署目录旁，执行：

```bash
python scripts/complete_project.py
```

处理结果保存在 `private_data/`，其中 `PROJECT_SUMMARY/INDEX.md` 汇总各片段的运行状态。原模型、权重和推理环境不需要重新安装或修改。

已有的实验结果可直接导出为本地演示网页：

```bash
python scripts/export_demo_bundle.py
```

解压 `private_data/egohand_demo.zip` 后打开 `index.html`，即可查看三维对比视频、诊断曲线和候选帧。在数据许可允许且画面同步经过确认后，可使用 `--include-rgb` 加入原视频拼接预览。

### 独立运行示例

未部署 StableHand 时，可使用合成数据验证通用评测入口：

```bash
python scripts/make_demo_data.py
python inspector.py --pred demo_data/pred.npz --baseline demo_data/baseline.npz --gt demo_data/gt.npz --out analysis
python -m unittest discover -s tests -v
```

合成数据仅用于功能测试。实际部署与输入要求见 [服务器运行说明](SERVER_WORKFLOW_中文.md)。

## 代码结构

```text
inspector.py                       通用 21 关节评测
dashboard.py                       评测结果查看
agent_dashboard.py                 视觉 Demo 与实验助手交互界面
inspection_workbench.py            统一质检工作台
workbench_core.py                   工作台本地数据与 Agent 调度
multimodal_agent.py                 多模态工具调度
advanced_rag.py                     向量与混合检索
evaluate_retrieval_strategies.py    检索策略对照评估
inspection_agent.py                只读 Agent 与工具调用
evaluate_agent_retrieval.py         离线检索回归评估
scripts/
  complete_project.py              批量运行和汇总
  run_server_pipeline.py           单片段处理
  decode_saved_states.py           MANO 解码
  analyze_decoded_states.py        关节差异统计
  diagnose_real_offsets.py         手腕偏移诊断
  build_case_study.py              候选帧与视频预览
  export_demo_bundle.py            离线演示导出
tests/                             自动化测试
```

## 实验记录与文档

| 文档 | 内容 |
| --- | --- |
| [系统架构](docs/architecture.md) | 模块职责、数据流与部署边界 |
| [视觉实验](EXPERIMENTS.md) | 真实预测差异、MANO 解码一致性与候选位置 |
| [多模态联调](docs/multimodal_regression_2026-12-05.md) | 两种场景的工具调用与视觉复核记录 |
| [RAG 回归](docs/rag_regression_2026-12-05.md) | 表格切分、证据去重与单问题优化 |
| [检索评估](docs/retrieval_benchmark.md) | 三种检索策略实测、语料版本与评价定义 |
| [Docker 部署](docs/docker_validation_2026-12-05.md) | 镜像构建、接口与浏览器验证 |

## 说明

项目负责已有模型输出的分析和质量检查，StableHand、WiLoR 和 MANO 为上游模型及工具。通用评测入口支持统一米制世界坐标下的 21 关节 GT 评测；当前两段真实实验使用 16 关节输出，尚未验证绝对尺度，RGB 拼接的逐帧同步与候选帧原因仍待人工复核。

原始视频、模型权重和本地实验输出不包含在仓库中。
