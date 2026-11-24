# 服务器运行说明

这个仓库只处理已保存的手部预测。StableHand 的推理环境、MANO 模型和原始视频仍在原工程中，不需要复制到这里。

## 目录与环境

建议把两个工程放在同一个目录：

```text
workdir/
├── stablehand-rgb-deployment/
└── EgoHand-Inspector/
```

EgoHand Inspector 使用独立的 Python 3.11 环境运行统计、绘图和测试。解码时会另行查找能够导入原 `official_mano` 的 Python 环境，不会修改它。

```bash
cd workdir/EgoHand-Inspector
conda activate egohand-inspector
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

## 分析现有 StableHand 输出

当前已验证的输入是 `stablehand-rgb-deployment/outputs/unseen_video_v12/`：

- `stablehand_experimental.npz`：`pred_world`、`proposal`、`proposal_conf`；
- `wilor_frontend.npz`：`betas`、`timestamps_ms`；
- `hands_world.npz`：原项目已保存的 16 关节结果；
- `run_manifest.json`：运行记录、GT 使用情况和尺度状态。

批量处理所有结构兼容的本地片段（默认单次最多 20 个）：

```bash
python scripts/complete_project.py
cat private_data/PROJECT_SUMMARY/INDEX.md
```

仅处理指定片段时：

```bash
python scripts/run_server_pipeline.py --clip unseen_video_v12
```

如果不是并列目录，可显式指定工程所在的父目录：

```bash
python scripts/complete_project.py --server-root /path/to/workdir
```

流程分为几步：先运行测试，再检查 108 维状态与已保存的 16 关节，随后用原 MANO 解码器对 `pred_world` 和 `proposal` 分别做前向运动学，最后输出逐帧差异、手腕偏移、候选帧图和视频分析。整个过程不调用训练，也不需要 GT。

结果保存在 `private_data/unseen_video_v12_full_pipeline/`：

```text
state/                    # 108 维状态的平移通道差异
saved_joints16/           # 已保存 16 关节的轨迹检查
decoded_16joints.npz      # 重新解码的两组 16 关节
comparison/               # 逐帧关节差异、图表、报告
offset_diagnostics/       # 手腕偏移诊断及保存结果一致性
case_study/               # 三维视频、RGB候选拼接、复核帧和案例表
RUN_STATUS.md             # 流程完成情况与依赖检查记录
```

如果没有找到兼容的 MANO 环境，会在 `RUN_STATUS.md` 中写明原因。已经完成的初步分析仍然保留。

`private_data/PROJECT_SUMMARY/INDEX.md` 汇总所有片段的处理状态及跳过原因。自动生成的案例均标记为待人工复核。原视频只有在帧率、时间戳、取样范围符合条件时才自动拼接，并在报告中注明仍需检查同步。默认编码 MP4，依赖通过 `requirements.txt` 安装的 imageio-ffmpeg；不符合条件时仍生成独立的三维图和记录。

## 结果怎么理解

当前的 `proposal` 是时序模型的输入，不是 GT。比较两组输出能够说明模型修改了什么，却不能直接说明改得好不好。

该视频的 `metric_scale_verified=false`，所以差异只能使用**原始坐标单位**。不能把它换算成毫米、当作 MPJPE，或把速度变化直接判断成追踪失败。

通用的 `inspector.py` 接受 21 关节世界坐标（米）和严格对应的时间戳；目前真实输出为 16 关节，还没有建立可验证的 21 关节协议。两种入口不要混用。

## 上传代码前

`private_data/`、`analysis/` 和模型权重已加入 `.gitignore`。提交前仍然建议检查：

```bash
git status --short
git diff --stat
```

不要提交原始 RGB、数据集、私有标注、密钥和 MANO 权重。对外展示真实视频或结果前，先确认相应数据许可。
