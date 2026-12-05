"""Optional Streamlit interface: original CV demos + read-only experiment agent."""
import json
from pathlib import Path

import streamlit as st
from inspection_agent import ROOT, InspectionTools, api_chat, retrieve, run_agent

st.set_page_config(page_title="EgoHand Inspector Agent", layout="wide")
st.title("EgoHand Inspector | 视觉质检与实验助手")
st.caption("第一视角 RGB / 三维手部轨迹 / 文档检索与工具调用")
visual, assistant = st.tabs(["计算机视觉实验", "实验分析 Agent"])
with visual:
    st.markdown("### 真实模型输出对比")
    left, right = st.columns(2)
    for col, label, file in [(left, "开盖操作", "lid.gif"), (right, "Lego 组装与拆卸", "lego.gif")]:
        with col:
            st.subheader(label)
            st.image(str(ROOT / "docs" / "demo" / file), use_container_width=True)
    st.markdown("446 帧、878 个共同有效手-帧、6 处待人工复核位置。\n\n"
                "以上为保存的预测与 proposal 的对比，不使用 GT，尺度未独立验证。")
    st.markdown((ROOT / "EXPERIMENTS.md").read_text(encoding="utf-8"))
with assistant:
    st.info("默认只检索公开文档。LLM 不直接读取视频像素；视觉分析由现有算法与实验记录提供。")
    mode = st.radio("运行模式", ["离线文档检索", "LLM Agent（需要已配置 API）"])
    question = st.text_area("输入实验问题", "比较开盖和 Lego 的手腕偏移，说明评估限制", max_chars=4000)
    if st.button("执行分析"):
        if not question.strip():
            st.warning("请输入问题。")
        elif mode == "离线文档检索":
            try:
                st.session_state["inspection_result"] = {"mode": "offline", "evidence": retrieve(question)}
            except (ValueError, OSError):
                st.error("检索失败，请使用不超过500字的关键词并检查文档。")
                st.session_state.pop("inspection_result", None)
        else:
            try:
                with st.spinner("执行工具调用与分析…"):
                    result = run_agent(question, api_chat, InspectionTools())
                st.session_state["inspection_result"] = {"mode": "agent", **result}
            except (RuntimeError, OSError, ValueError, KeyError, TypeError):
                st.error("Agent 执行失败，请检查 API 配置、网络与工具调用支持。")
                st.session_state.pop("inspection_result", None)
    result = st.session_state.get("inspection_result")
    if result:
        if result["mode"] == "agent":
            if result["evidence_status"] != "retrieved":
                st.warning("没有成功获取证据，以下模型回答未经工具验证。")
            st.markdown(result["answer"])
            st.subheader("工具执行记录")
            st.json(result["tool_trace"])
        st.subheader("证据")
        if not result["evidence"]:
            st.info("没有命中文档或可用证据。")
        for hit in result["evidence"]:
            st.markdown("**" + hit["source"] + "**")
            st.code(hit.get("text", json.dumps(hit, ensure_ascii=False, indent=2)), language=None)
        st.download_button("导出本次分析记录", json.dumps(result, ensure_ascii=False, indent=2),
                           file_name="inspection_result.json", mime="application/json")
