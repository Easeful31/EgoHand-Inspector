# 统一质检工作台

默认公开模式：保留原有 GIF、离线检索、基于公开文档的文本 Agent 和历史检索指标。无需 API 即可查看公开演示和关键词检索。

```bash
python -m pip install -r requirements-advanced.txt
streamlit run inspection_workbench.py --server.address 127.0.0.1 --server.port 8502
```

本地授权模式由启动者明确开启（该模式可向浏览器展示私有实验文件，仅允许可信操作者访问，不是带认证的多人服务）：

```bash
EGOHAND_ENABLE_PRIVATE_WORKBENCH=1 streamlit run inspection_workbench.py --server.address 127.0.0.1 --server.port 8502
```

通过 SSH 转发服务器 8502 到本地，并访问 http://127.0.0.1:8502。避免使用 0.0.0.0 或公开部署；不修改服务器全局配置。共享服务器上的其他本地用户仍可能接触本机端口，若该风险不可接受不要启用私有模式。

本地模式仅读取两段固定实验的既有 NPZ、拼接视频和诊断图，支持候选帧抽取、曲线查看。每次多模态任务须在表单明确授权数据发送至已配置文本与视觉 API；不允许任意路径，最多复核2个候选。选中混合检索需安装 requirements-embedding.txt 并使用已配置模型缓存。原始数据不被修改。工作台直接复用 Python/LangGraph 模块，不经 FastAPI 转发私有数据；原有独立 FastAPI 和 dashboard 保留。

测试覆盖公开离线检索、私有开关、路径白名单与授权拒绝；操作者已确认公开与本地视觉功能、离线检索、文本及多模态 Agent 交互正常。报告导出未取得单独的验收记录。轻量容器启动、健康检查、API 文档与公开工作台浏览器访问及离线检索均已通过操作者验收。

容器部署默认禁用私有模式、不挂载实验文件，使用独立的宿主机端口 18502。参见 [Docker 运行说明](../ADVANCED.md#5-docker)。
