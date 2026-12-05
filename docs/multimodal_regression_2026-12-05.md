# 多模态 Agent 自动化联调（2026-12-05）

## 环境与任务

测试版本 [3274836](https://github.com/Easeful31/EgoHand-Inspector/commit/3274836c21c393f21701aeafc4462d7b4af3e2f9)，通过 [PR #4](https://github.com/Easeful31/EgoHand-Inspector/pull/4) 合入主分支。基于真实开盖实验保存的 288 帧 NPZ 与 RGB/三维拼接视频，调用 DeepSeek 文本及视觉 API，未重新运行 StableHand。

```bash
python multimodal_agent.py "检查开盖实验中手部轨迹差异较大的候选帧，结合RGB和三维关节图分析可能原因" --experiment lid --hybrid --allow-send-images-and-stats
```

需配置模型 API、缓存路径并获得数据外发许可。原始图片、视频、私有 NPZ、密钥和完整日志不公开。

## 运行指标

| 项目 | 实测 |
| --- | --- |
| 服务器进阶单元测试 | 6/6 通过（0.529 s，仅测试耗时） |
| 模型调用轮次 | 4 |
| 工具调用 | 5/5 成功 |
| 自动筛选候选 | 3 |
| 自动抽帧及 VLM 复核 | 2/2（本轮预算上限） |
| 返回证据 | 5 条 |

工具执行序列：list_experiments → select_candidate_frames → inspect_trajectory → analyze_multimodal → analyze_multimodal。虽启用 hybrid 模式，本轮未调用 search_experiment_docs，不计作该任务的真实 RAG 检索调用。

| 候选 | 手 | 零基帧 | 时间(s) | 窗口 | 规则 | 原始分数 | VLM复核 |
| --- | --- | ---: | ---: | --- | --- | ---: | --- |
| C01 | 左 | 164 | 5.4667 | 160–168 | 手腕偏移变化 | 14.4117976 | 已返回 |
| C02 | 左 | 239 | 7.9667 | 235–243 | 手腕偏移残差 | 0.3114777 | 已返回 |
| C03 | 右 | 79 | 2.6333 | 75–83 | 关节预测差异 | 0.5598521 | 本轮未复核 |

C01 的变化率约为同手全片段中位数 0.3151095 的 45.74 倍，单位为未验证原始坐标单位/秒。不同规则的分数不可直接比较，C03 未复核不代表风险较低。候选全部保持待人工复核，未确认真实故障。

## 证据和局限

五条来源：operator-authorized experiment、lid:review_candidates、lid:decoded_16joints、lid:C01:frame_164:vlm、lid:C02:frame_239:vlm。VLM 对两处图像均返回观测、数值解释、待验证原因及复核建议。逐帧同步未独立验证，视觉描述未人工标注验证。RGB/三维预览同步不确定影响图像解释，但不改变由两组 NPZ 直接计算的预测差异与变化率。原始回答中将预览错位与数值增大相联系，以及按跨规则分数评价未复核候选，属于不充分推断，后续提示词加以约束，仍需真实回归验证。

此记录仅证明一次真实任务的工具链运行成功，不代表视觉诊断准确率、全部候选覆盖率或总体任务成功率；不包含 GT 误差、物理速度、耗时或成本优化结论。
