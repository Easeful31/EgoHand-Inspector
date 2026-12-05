"""Unified local Streamlit workbench; original dashboards remain independent."""
import json
import tempfile
from pathlib import Path

import streamlit as st
from inspection_agent import ROOT
from workbench_core import private_enabled, clip_artifact, local_analysis, analyze_question

# Public summaries from EXPERIMENTS.md and the recorded multimodal runs.
# These are saved experimental observations, not live analyses or GT errors.
PUBLIC_SUMMARIES = {
    "lid": {"name": "开盖操作", "frames": 288, "valid": [279, 283],
            "wrist": [0.429586, 0.392855], "residual": [0.137624, 0.127593],
            "cases": [("C01", "左", 164, "手腕偏移变化"),
                      ("C02", "左", 239, "手腕偏移残差"),
                      ("C03", "右", 79, "关节预测差异")]},
    "lego": {"name": "Lego 组装与拆卸", "frames": 158, "valid": [158, 158],
             "wrist": [0.431961, 0.406158], "residual": [0.026246, 0.045383],
             "cases": [("C01", "右", 100, "手腕偏移变化"),
                       ("C02", "右", 155, "手腕偏移残差"),
                       ("C03", "左", 72, "关节预测差异")]},
}

st.set_page_config(page_title="EgoHand Inspector | 质检工作台", page_icon="🔎", layout="wide")
st.title("EgoHand Inspector")
st.caption("第一视角双手三维轨迹 · 数据质检工作台")
private = private_enabled()
with st.sidebar:
    st.header("实验选择")
    experiment = st.radio("操作场景", ["lid", "lego"],
                          format_func=lambda x: {"lid": "开盖操作", "lego": "Lego 组装与拆卸"}[x])
    st.caption("仅公开演示" if not private else "本地私有实验已由启动者启用")
    st.info("原始坐标单位；不使用 GT。候选位置不等于已确认故障。")
    st.markdown("**运行边界**：本机或 SSH 隧道使用，不开放公网。")

cols = st.columns(4)
for c, label, value in zip(cols, ["真实场景", "处理帧数", "共同有效手-帧", "待复核候选"],
                            [2, 446, 878, 6]):
    c.metric(label, value)
overview, assistant, benchmark = st.tabs(["视觉质检", "实验分析 Agent", "检索评估"])
with overview:
    selected_summary = PUBLIC_SUMMARIES[experiment]
    st.subheader(selected_summary["name"] + " · 轨迹质检")
    a, b, c = st.columns(3)
    a.metric("当前片段帧数", selected_summary["frames"])
    b.metric("共同有效手-帧", sum(selected_summary["valid"]))
    c.metric("待人工复核位置", len(selected_summary["cases"]))
    if not private:
        preview_col, detail_col = st.columns([3, 2], gap="large")
        with preview_col:
            st.markdown("#### 三维关节对比")
            st.image(str(ROOT / "docs" / "demo" / f"{experiment}.gif"), use_container_width=True)
            st.caption("橙色：Proposal；蓝色：StableHand。公开 GIF 来自真实保存预测。")
        with detail_col:
            st.markdown("#### 手腕偏移统计")
            st.dataframe([{"手": hand, "平均差异": round(selected_summary["wrist"][i], 4),
                           "去均值残差": round(selected_summary["residual"][i], 4),
                           "有效帧": selected_summary["valid"][i]}
                          for i, hand in enumerate(["左手", "右手"])],
                         use_container_width=True, hide_index=True)
            st.caption("原始坐标单位，非 GT 误差。统计来自已保存的真实实验。")
            st.markdown("#### 候选复核位置")
            st.dataframe([{"候选": cid, "手": hand, "帧": frame, "规则": rule}
                          for cid, hand, frame, rule in selected_summary["cases"]],
                         use_container_width=True, hide_index=True)
            st.caption("零基帧索引。全部待人工复核；不同规则的分数不可直接比较。")
        st.info("公开演示模式不加载私有视频、NPZ 或截图。可在实验分析 Agent 中使用公开文档检索。")
    else:
        try:
            stats, wrist = local_analysis(experiment)
            summary = stats["summary"]
            st.write(f"本片段 {summary['frames']} 帧")
            video_type = st.radio("预览方式", ["RGB + 三维", "仅三维"], horizontal=True)
            artifact = "case_study/rgb_pose_comparison.mp4" if video_type == "RGB + 三维" else "case_study/pose_comparison.mp4"
            st.video(str(clip_artifact(experiment, artifact)))
            st.caption("RGB 与三维预览的逐帧内容对应未经独立验证。")
            st.markdown("#### 逐帧手腕预测差异")
            import pandas as pd
            st.line_chart(pd.DataFrame(wrist, columns=["左手", "右手"]))
            st.caption("横轴：零基帧索引；纵轴：原始坐标差异范数；缺失有效帧留空。")
            st.markdown("#### 候选复核位置")
            candidates = stats["review_candidates"]
            st.dataframe([{"候选": c["case_id"], "手": c["hand"], "帧": c["frame"],
                           "时间(s)": round(c["time_sec"], 3), "规则": c["selection_rule"],
                           "分数": c["score_raw"], "状态": c["review_status"]} for c in candidates],
                         use_container_width=True)
            st.caption("不同候选规则的分数不能直接比较。")
            if candidates:
                selected = st.selectbox("查看候选帧", candidates,
                                        format_func=lambda c: f"{c['case_id']} · frame {c['frame']} · {c['hand']}")
                if st.button("提取并查看配对图像"):
                    from multimodal_agent import extract_pair
                    with tempfile.TemporaryDirectory(prefix="egohand-ui-") as tmp:
                        rgb, pose = extract_pair(clip_artifact(experiment, "case_study/rgb_pose_comparison.mp4"),
                                                 selected["frame"], Path(tmp))
                        st.session_state["workbench_preview"] = (experiment, selected["case_id"],
                                                                rgb.read_bytes(), pose.read_bytes())
                preview = st.session_state.get("workbench_preview")
                if preview and preview[:2] == (experiment, selected["case_id"]):
                    left, right = st.columns(2)
                    left.image(preview[2], caption="RGB 预览", use_container_width=True)
                    right.image(preview[3], caption="三维关节对比", use_container_width=True)
            with st.expander("原有诊断图与统计"):
                for artifact in ["comparison/joint_disagreement.png", "offset_diagnostics/offset_diagnostics.png"]:
                    try:
                        st.image(str(clip_artifact(experiment, artifact)), use_container_width=True)
                    except ValueError:
                        st.caption("诊断图暂不可用。")
                st.json(summary)
        except (ValueError, OSError, RuntimeError, ImportError, KeyError):
            st.warning("本地实验文件或分析依赖不可用，请检查授权目录。")
            st.image(str(ROOT / "docs" / "demo" / f"{experiment}.gif"), use_container_width=True)

with assistant:
    st.subheader("自然语言质检")
    modes = {"offline": "离线检索（不调用 LLM）", "text": "文本 Agent（公开文档）"}
    if private:
        modes["vision"] = "多模态 Agent（授权实验）"
    mode = st.radio("分析模式", list(modes), format_func=modes.get, horizontal=True)
    st.caption("文本及多模态模式使用已配置的 API；不在网页中输入或显示密钥。")
    with st.form("analysis_request", clear_on_submit=True):
        question = st.text_area("输入问题", max_chars=1800,
                                placeholder="例如：结合RGB与三维关节图分析该实验候选帧")
        hybrid = st.checkbox("启用 BGE-M3 + Qdrant 混合检索", value=False)
        consent = False
        if mode == "vision":
            consent = st.checkbox("我确认本次所选实验的数据许可允许向已配置的视觉及文本 API 发送候选图像、派生统计与分析结果")
        submitted = st.form_submit_button("执行分析")
    if submitted:
        st.session_state.pop("workbench_result", None)
        if mode == "vision" and not consent:
            st.warning("多模态分析需要本次明确授权。")
        else:
            try:
                with st.spinner("正在执行所选分析…"):
                    result = analyze_question(question, mode, experiment, consent, hybrid)
                st.session_state["workbench_result"] = (experiment, mode, question, result)
            except (ValueError, OSError, RuntimeError, ImportError, KeyError, TypeError):
                st.error("分析未完成，请检查问题、模型配置、网络及依赖。")
    saved = st.session_state.get("workbench_result")
    if saved and saved[:2] == (experiment, mode):
        _, _, question, result = saved
        st.markdown("#### 分析结果")
        st.write(question)
        if result.get("answer"):
            st.markdown(result["answer"])
        if result.get("evidence_status") != "retrieved":
            st.warning("未取得工具证据。")
        evidence = result.get("evidence", [])
        trace = result.get("tool_trace", [])
        a, b, c = st.columns(3)
        a.metric("模型轮次", result.get("rounds", 0))
        b.metric("工具成功数", f"{sum(bool(x.get('ok')) for x in trace)}/{len(trace)}")
        c.metric("证据条目", len(evidence))
        if trace:
            with st.expander("工具执行记录", expanded=True):
                st.dataframe(trace, use_container_width=True)
        for hit in evidence:
            with st.expander(hit.get("source", "工具证据")):
                if "text" in hit:
                    st.code(hit["text"], language=None)
                else:
                    st.json(hit)
        st.download_button("导出分析报告 JSON", json.dumps({"question": question, **result}, ensure_ascii=False, indent=2),
                           file_name="egohand_report.json", mime="application/json")
        if result.get("answer"):
            st.download_button("导出诊断报告 Markdown", result["answer"],
                               file_name="egohand_report.md", mime="text/markdown")

with benchmark:
    st.subheader("真实检索策略对照")
    st.markdown("15道领域问题、56个文档片段、Top-4；以下为2026-12-05历史实测，不是实时性能。")
    import pandas as pd
    scores = pd.DataFrame({"关键词": [0.6666667, 0.5555556, 0.4388889, 0.6333333],
                           "纯向量": [0.8, 0.6666667, 0.5166667, 0.8],
                           "混合检索": [0.8, 0.6888889, 0.6111111, 0.7666667]},
                          index=["Hit@4", "Recall@4", "MRR@4", "证据组召回"])
    st.dataframe(scores.style.format("{:.2%}"), use_container_width=True)
    st.bar_chart(scores)
    st.caption("混合检索的 MRR 与片段召回更高，但证据组召回低于纯向量。测试集小，不代表答案准确率。")
    st.markdown((ROOT / "docs/retrieval_benchmark.md").read_text(encoding="utf-8"))
