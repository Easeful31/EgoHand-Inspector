# 进阶应用模块

原有 StableHand、MANO、RGB/三维轨迹质检、真实实验和原生 Agent 均保持独立，不改变任何模型预测。

## 1. 安装与向量检索

```bash
python -m pip install -r requirements-embedding.txt
python -c 'from advanced_rag import hybrid_retrieve; import json; print(json.dumps(hybrid_retrieve("双手整体位置变化"), ensure_ascii=False, indent=2))'
```

第一次运行会从模型仓库下载 BAAI/bge-m3（需要网络、磁盘、内存），默认 CPU，可用 EGOHAND_EMBEDDING_MODEL 和 EGOHAND_EMBEDDING_DEVICE 配置。文档采用保留完整 Markdown 表格的行范围切分，统一实验别名并按来源去重，使用 LangChain Document 表示、SentenceTransformer 编码、Qdrant 内存索引，结合原关键词检索进行 RRF 排名融合。进程重启重建索引；模型权重由 Hugging Face 缓存。未实现持久化服务或外部向量库集群。不要用私有数据做未经许可的索引或上传。

## 2. LangGraph

沿用原有 OPENAI_API_KEY、OPENAI_BASE_URL、EGOHAND_MODEL：

```bash
python graph_agent.py "比较开盖和 Lego 的手腕偏移"
python graph_agent.py "双手整体位置差异有什么证据" --hybrid
```

StateGraph 显式包含 model、tools 节点和条件边，原生 Agent 保留。工具白名单、六轮上限及证据记录继续适用。LangGraph 版本复用原始 Chat Completions transport，不声称实现 LangChain 高层 agent API。

## 3. 多模态复核（手工核对图片对应关系）

配置支持 OpenAI 兼容 image_url 输入的视觉模型。与文本 Agent 可以使用不同服务：

```bash
export EGOHAND_VLM_BASE_URL="你的视觉模型兼容接口地址"
export EGOHAND_VLM_MODEL="支持图片输入的模型名"
# 可选单独设置 EGOHAND_VLM_API_KEY；否则沿用 OPENAI_API_KEY
python vision_review.py "检查候选帧中可能的遮挡" --rgb /path/rgb.png --trajectory /path/joints.png --allow-send-images-and-stats
```

使用操作者确认对应的真实 RGB 关键帧和三维关节截图；可选 --decoded 传入已解码 NPZ，把派生统计也纳入证据。明确授权后才会发送图片与派生统计至配置的外部 API。原始数据集授权必须允许该用途。独立 VLM 复核入口仍可使用；未独立验证图像时间对齐，不会输出已确认的故障原因。

### 多模态 LangGraph Agent

`multimodal_agent.py` 将候选筛选、固定实验目录读取、拼接视频抽帧、VLM 调用接入 LangGraph。仅可访问 CLI 显式选择的 lid 或 lego 实验，模型不能指定文件路径；最多尝试两个不同候选，重复成功结果复用。默认不开放私有数据 HTTP 接口。操作者必须确认数据许可允许将候选图像、派生统计与视觉分析结果发送给配置的视觉及文本 API。

```bash
python multimodal_agent.py "检查开盖实验差异较大的候选帧并分析可能原因" --experiment lid --hybrid --allow-send-images-and-stats
```

抽帧使用现有 1600×450 RGB/三维拼接视频的零基帧索引，临时图像在调用后删除。即使同一拼接帧，RGB 与三维数据内容仍未独立验证逐帧对齐。开盖实验的自动调度链路已在服务器通过一次真实联调，详见 [实测记录](docs/multimodal_regression_2026-12-05.md)。离线测试仅使用合成数据和模拟模型。

## 4. API 服务

不需要 Embedding 时只安装 requirements-advanced.txt。

```bash
python -m pip install -r requirements-advanced.txt
uvicorn service_api:app --host 127.0.0.1 --port 8000
```

访问 http://127.0.0.1:8000/docs。GET /health、GET /experiments、POST /retrieve、POST /agent/chat、POST /inspect、GET /reports/{report_id}。默认关键词检索，mode=hybrid 需安装 Embedding 依赖。engine 可选择 native 或 langgraph。/inspect 只读取操作者通过 EGOHAND_LOCAL_DECODED 明确配置的本地 NPZ，不接受请求路径；API Agent 不读取私有 NPZ。报告仅存在内存中，最多100份，重启丢失。此 API 无用户鉴权，限定本机/SSH 隧道使用，不要暴露到公网。

```bash
curl -s http://127.0.0.1:8000/health
curl -s http://127.0.0.1:8000/retrieve -H 'Content-Type: application/json' -d '{"query":"手腕偏移"}'
```

## 5. Docker

需事先安装 Docker 和 Compose；使用 shell 中已有的 API 环境变量，不要把密钥写进仓库。

```bash
docker compose up --build
# 若需要容器内真实 BGE-M3，先构建带 CPU Torch 的 API 镜像：
INSTALL_EMBEDDING=1 docker compose up --build
```

API 和原有 Streamlit 页面端口仅绑定宿主机 127.0.0.1。现有 dashboard 仍直接运行原生 Agent，而非 FastAPI 客户端；高级 API 通过 Swagger 或 curl 使用。默认镜像不含 Embedding 权重或 PyTorch；启用后首次向量检索下载权重到命名卷。StableHand GPU 环境和私有数据继续在宿主机独立保留。

## 6. 验证边界

```bash
python -m unittest discover -s tests -p test_advanced_agent.py -v
```

测试使用确定性假 Embedding、模拟 LLM、合成图像；真实 Qdrant 查询、LangGraph 执行、API 路由和图片构造可被离线检查。它们不等于真实 BGE-M3 检索质量、真实视觉模型准确率或真实模型任务成功率。真实 API、图像对齐、语义检索指标及容器端到端运行需在服务器分别验证。
