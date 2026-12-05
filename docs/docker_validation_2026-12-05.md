# Docker 基础部署实测（2026-12-05）

测试版本：[c5305fe](https://github.com/Easeful31/EgoHand-Inspector/commit/c5305fecd9ae714a0966992003bb669530d4edd0)。Docker 29.6.0、Docker Compose v5.1.4。使用独立项目名 `egohand-inspector-demo`，镜像 `egohand-inspector-local:latest`。轻量构建（INSTALL_EMBEDDING=0），不挂载私有实验数据，不传入模型 API 密钥。

| 验证项目 | 结果 |
| --- | --- |
| 镜像构建 | 成功，约70秒 |
| FastAPI 容器 | Up，127.0.0.1:18082 映射至8000 |
| Streamlit 容器 | Up，127.0.0.1:18502 映射至8502 |
| GET /health | status=ok；llm_configured=false（预期） |
| GET /_stcore/health | ok |
| POST /retrieve | lexical 模式返回4条证据 |
| 浏览器交互 | 操作者确认 API 文档、公开工作台及离线检索正常 |

构建后发现宿主机 API 端口冲突，保留其他服务，改用空闲端口18082，以 `--no-build` 复用已构建镜像，成功启动两个服务。

```bash
# 示例端口须先检查是否可用
EGOHAND_API_PORT=18082 EGOHAND_WORKBENCH_PORT=18502 OPENAI_API_KEY= EGOHAND_MODEL= INSTALL_EMBEDDING=0 docker compose -p egohand-inspector-demo up -d --no-build
curl -fsS http://127.0.0.1:18082/health
curl -fsS http://127.0.0.1:18502/_stcore/health
curl -fsS http://127.0.0.1:18082/retrieve -H 'Content-Type: application/json' -d '{"query":"开盖 Lego 手腕偏移"}'
```

检索来源：EXPERIMENTS.md:L18-L26、L25-L34、L37-L45，README.md:L36-L44。返回包含两段实验完整数值表格，验证当前容器内关键词检索与表格切分功能。该次实测覆盖基础部署、检索 API 与公开工作台浏览器交互，不代表容器内真实 BGE-M3、LLM、VLM 已验证。完整 AI 功能此前在宿主机 Conda 环境联调。构建耗时为一次实测，不代表普遍部署性能。
