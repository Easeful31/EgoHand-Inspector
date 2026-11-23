# EgoHand Inspector

第一视角双手三维重建的轨迹评测与异常分析工具。

## 一条命令运行服务器真实输出分析

如果你的 StableHand 已经部署在 `/home/qian/chenyuwen/stablehand-rgb-deployment`，
并且已有 `unseen_video_v12` 的预测文件，可以直接在 **egohand-inspector** 环境里执行：

```bash
cd /home/qian/chenyuwen/EgoHand-Inspector
git pull --ff-only
conda activate egohand-inspector
python scripts/run_server_pipeline.py
```

这一条 Python 命令会依次执行：单元测试 → 原始 108 维状态对比 → 已保存的 16 关节轨迹检查 →
使用原 `stablehand-core` 环境和 `rgb_system._paths()` 加载 `official_mano.fk_frame`，
按原 `export_motion` 的调用方式解码 `pred_world` 与 `proposal` →
导出两组预测的 16 关节逐帧差异、图表和 Markdown 报告。

结果保存在 `private_data/unseen_video_v12_full_pipeline/comparison/`，包含
`REPORT.md`、`summary.json`、`per_frame.csv`、`joint_disagreement.png`。
其他原始统计在旁边的 `state/` 和 `saved_joints16/` 文件夹。
全部结果被 `.gitignore` 排除，不会自动提交。

**限制：** 本次 `metric_scale_verified=false`，因此输出全部保留原始坐标单位。
它比较的是 StableHand 输出与输入 proposal 的差异，**不是 GT 精度对比或 MPJPE**。
不会凭空把 16 关节补成 21 关节，也不会重新训练、使用 GT 拟合尺度或猜相机焦距。
若原环境中 `official_mano` 的动态路径或依赖和现有服务器不同，解码阶段会停止并提示报错，
前面的只读诊断结果仍会保留。

## 项目简介

我在复现 StableHand 的过程中，需要反复对比 WiLoR 的逐帧结果和时序模型的预测结果。单看整体误差很难知道问题具体出在哪一段视频、哪只手或哪几帧，所以把常用的评测和可视化流程整理成了这个独立项目。

目前支持读取统一格式的双手世界坐标关节，统计检测覆盖率、关节和手腕误差，并标记可能存在轨迹突变的帧。还可以比较两个模型在**共同有效帧**上的表现，避免因为检测帧数不同而产生不公平的对比。

**当前进度：** 基础评测程序、可视化脚本和自动化测试已完成。现有演示使用的是**合成数据**；StableHand 服务器里的真实输出已找到，正在核对参数解码、坐标系和时间戳，还没有完成完整的 21 关节真实数据评测。这里不会把合成测试结果当成真实实验指标。

## 已有功能

- **评测：** 检测覆盖率、世界坐标 MPJPE、手腕位置误差、去除手腕平移后的 MPJPE。
- **轨迹检查：** 计算手腕速度，标记速度异常或缺失预测的候选帧。
- **公平对比：** WiLoR 基线和时序模型仅在共同有效的帧上比较误差。
- **结果导出：** 自动生成 JSON、CSV、曲线图和 Markdown 报告。
- **可视化：** 可选的 Streamlit 页面，以及双手骨架对比视频。
- **真实输出初步检查：** 对已保存的 StableHand 108 维状态进行结构审计和平移通道差异分析，暂不做未经核实的精度换算。

项目不会在评测时重新拟合尺度，也不会利用 GT 调整预测结果。

## 安装与运行

建议使用 Python 3.11，并在独立环境中安装依赖：

```bash
conda create -n egohand-inspector python=3.11 -y
conda activate egohand-inspector

pip install -r requirements.txt
python -m unittest discover -s tests -v
```

### 1. 先用合成数据验证流程

```bash
python scripts/make_demo_data.py

python inspector.py \
  --pred demo_data/pred.npz \
  --baseline demo_data/baseline.npz \
  --gt demo_data/gt.npz \
  --out analysis
```

运行后会在 `analysis/` 下生成：

| 文件 | 内容 |
| --- | --- |
| `summary.json` | 汇总指标 |
| `per_frame.csv` | 每帧、每只手的评测记录 |
| `review_flags.csv` | 需要人工复核的候选帧 |
| `timeline.png` | 轨迹速度、误差和有效帧曲线 |
| `REPORT.md` | 自动生成的简要报告 |

合成样例里人为加入了左手轨迹跳变和右手缺失片段，只用于检查程序是否按预期工作。

### 2. 交互式查看和视频预览

```bash
pip install -r requirements-dashboard.txt
streamlit run dashboard.py
```

当前 Dashboard 的默认路径指向合成样例；接入真实数据后需要修改输入路径。

```bash
# 只画世界坐标双手骨架
python scripts/render_preview.py \
  --pred demo_data/pred.npz \
  --baseline demo_data/baseline.npz \
  --out demo_preview.mp4 \
  --max-frames 90

# 可以额外放一栏已对齐的 RGB 原视频，不会做二维重投影
python scripts/render_preview.py \
  --pred real_pred.npz \
  --baseline real_baseline.npz \
  --rgb-video aligned_rgb.mp4 \
  --out real_preview.mp4 \
  --max-frames 180
```

带 RGB 视频的预览要求视频帧数和输入轨迹逐帧一致。合成演示会明确标注，不作为真实模型效果展示。

## 输入数据格式

主评测程序使用 `.npz`，字段约定如下：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `joints_world` | `(T, 2, 21, 3)` | 左手、右手共 21 个关节；单位为米；位于同一个固定世界坐标系；关节 0 是手腕 |
| `timestamp_sec` | `(T,)` | 严格递增的时间戳，单位为秒 |
| `valid` | `(T, 2)` | 可选，有效预测标记；不提供时默认全部有效 |

合成数据还可以包含 `synthetic_demo=True` 标记。

`--pred`、`--baseline` 和 `--gt` 必须使用**相同的时间轴、左右手顺序、关节定义、单位和世界坐标系**。程序会检查帧数和时间戳，但无法仅凭数组发现错误的相机外参或左右手颠倒。

如果现有模型输出的是 MANO 参数、相机坐标系的手腕位置或 16 关节结果，需要先按原项目的解码器和坐标变换协议导出，不能直接更名为 `joints_world`。

例如，完成正确解码后可以保存为：

```python
import numpy as np

# 以下变量应来自已经核对过的真实推理输出
world_joints = ...  # [T, 2, 21, 3]，米
seconds = ...       # [T]，与 RGB 帧对应
visible = ...       # [T, 2]，有效帧标记

assert world_joints.shape[1:] == (2, 21, 3)
np.savez_compressed(
    "real_pred.npz",
    joints_world=world_joints,
    timestamp_sec=seconds,
    valid=visible,
)
```

这里特别注意：

- HOT3D 的 15 维 PCA 手部参数不能和 WiLoR 的 45 维轴角参数直接逐维比较，应分别经过正确的 MANO 解码并统一关节约定。
- 相机到世界的变换方向必须通过原项目定义核对；不能猜测焦距，也不能通过 GT 拟合尺度来修正推理输出。
- **只有已经保存好预测结果以后**，才使用 GT 计算误差。

## 与现有 StableHand 项目配合

StableHand 模型、数据集和权重都放在服务器端，这个仓库只负责评测与分析，不需要复制整套推理工程。

目录可以按下面方式组织：

```text
/home/qian/chenyuwen/
├── stablehand-repro/
├── stablehand-rgb-deployment/
└── EgoHand-Inspector/
    └── private_data/         # 本地真实输出，不提交到 GitHub
```

### 1. 检查真实文件结构

```bash
python scripts/audit_stablehand_exports.py \
  --root /home/qian/chenyuwen/stablehand-rgb-deployment
```

这个脚本只读文件结构、JSON 字段名称以及有关的源码行，帮助确定参数布局，不会修改原项目，也不会执行推理。分享终端输出前仍需检查是否包含不适合公开的源码内容。

目前检查到的 `unseen_video_v12` 数据包含 158 帧：

| 文件 | 已确认的结构 |
| --- | --- |
| `stablehand_experimental.npz` | `pred_world`、`proposal` 均为 `(158, 108)` |
| `wilor_prediction.npz` | `proposal_cam` 为 `(158, 108)` |
| `hands_world.npz` | `joints` 为 `(158, 2, 16, 3)`；`vertices` 为 `(158, 2, 778, 3)` |
| `baseline_world.npz` | 包含相机变换、手腕坐标和置信度等信息 |

从原部署代码的 `output_writer.py` 可以确认，两只手分别占 54 维，平移通道位于 `[51:54]` 和 `[105:108]`。但这些状态通道的物理单位、坐标约定，以及 16 关节到评测所需 21 关节的对应关系还需要进一步核实。

### 2. 先比较已有预测和输入提案的状态变化

```bash
python scripts/inspect_stablehand_states.py \
  --states ../stablehand-rgb-deployment/outputs/unseen_video_v12/stablehand_experimental.npz \
  --out private_data/unseen_video_v12_state_audit
```

该脚本输出 `summary.json` 和 `per_frame.csv`，统计左右手平移通道相对于 `proposal` 的原始差异，以及变化最大的候选帧。

**这不是 MPJPE，也不能直接解释为毫米误差、轨迹漂移或模型精度提升。** 它不读取 GT，不解码 MANO，也不进行时间轴重采样。现阶段主要用来检查时序模型究竟在哪些帧修改了输入状态。

### 3. 完成数据适配后再运行完整评测

将正确解码和对齐的文件放在 `private_data/` 下，例如：

```text
private_data/clip-xxxx/
├── pred.npz       # StableHand 预测
├── baseline.npz   # WiLoR 基线
└── gt.npz         # 可选，仅供后验评测
```

然后运行：

```bash
python inspector.py \
  --pred private_data/clip-xxxx/pred.npz \
  --baseline private_data/clip-xxxx/baseline.npz \
  --gt private_data/clip-xxxx/gt.npz \
  --out analysis/clip-xxxx
```

如果没有合法可用的 GT，就去掉 `--gt`。这种情况下仍能检查有效帧和轨迹变化，但**不能计算 MPJPE**。


### 3. 检查已经保存的 16 关节轨迹（无需 MANO 解码）

目前 `unseen_video_v12/hands_world.npz` 已经保存了 `[158,2,16,3]` 的关节数组，
`wilor_frontend.npz` 也保存了对应的 158 个时间戳。可以先直接检查已有轨迹：

```bash
python scripts/inspect_stablehand_joints16.py \
  --hands ../stablehand-rgb-deployment/outputs/unseen_video_v12/hands_world.npz \
  --frontend ../stablehand-rgb-deployment/outputs/unseen_video_v12/wilor_frontend.npz \
  --manifest ../stablehand-rgb-deployment/outputs/unseen_video_v12/run_manifest.json \
  --out private_data/unseen_video_v12_joints16_audit
```

输出 `summary.json` 和 `per_frame.csv`，包含有效前向运动学输出数量、帧间时间间隔、
原始坐标单位下的手腕逐帧变化量、变化率和候选复核帧。**这是现有 16 关节结果的轨迹一致性检查，
不是 21 关节 MPJPE；也不等于 StableHand 相对 WiLoR 的精度比较。**

这段视频的 `run_manifest.json` 明确写有 `metric_scale_verified: false`，脚本不会把
空间变化换算成米、毫米或物理速度。速度较大的帧也不直接等于重建失败。



### 整合流程：自动选择 MANO 环境

在服务器上直接执行：

```bash
cd /home/qian/chenyuwen/EgoHand-Inspector
conda activate egohand-inspector
python scripts/run_server_pipeline.py
```

脚本会先运行测试和两项无需 MANO 的真实输出检查，再从 Conda 注册环境和常见位置寻找能够导入原 `official_mano` 的 Python，避免将原环境名称写死。

- 找到可用环境时：继续解码已保存的 108 维预测与输入提案，输出 16 关节差异报告（不是 GT 精度）。
- 找不到可用环境时：保留已完成的初步结果，在 `private_data/unseen_video_v12_full_pipeline/RUN_STATUS.md` 记录检查过的环境和具体导入错误，不会假装已经生成完整报告。
- 如果已知原环境，可指定 `--core-python /实际路径/bin/python`。

正常完成后会生成两份真实数据诊断报告：

- `private_data/unseen_video_v12_full_pipeline/comparison/REPORT.md`：16 关节预测与输入 proposal 的差异。
- `private_data/unseen_video_v12_full_pipeline/offset_diagnostics/REPORT.md`：分析两组预测的手腕平均偏移、随时间变化的残差，以及与原先保存的 `hands_world.npz` 之间的数值一致性。同时保存 `offset_diagnostics.png` 和逐帧 CSV。

新增偏移诊断只用于区分“接近固定偏移”和“随时间变化的差异”，**不以 GT 拟合对齐、不回写预测、不宣称精度提升**。如果流程未完成，先查看同目录的 `RUN_STATUS.md`。所有真实结果保存在本地忽略目录，不会被 Git 提交。

## 指标说明

- **MPJPE：** 在同一世界坐标系下计算 21 个对应关节的平均欧氏距离，不做刚体或尺度对齐。
- **手腕误差：** 预测手腕与 GT 手腕的距离。
- **Root-relative MPJPE：** 只减去两条轨迹各自的手腕平移，不对齐手腕旋转，因此不是 PA-MPJPE。
- **检测覆盖率：** 有效预测占总帧数的比例，不等于目标检测的 Precision 或 Recall。
- **轨迹异常标记：** 手腕速度超过阈值时提示人工复查。快速的真实动作也可能被标记，不能直接认定是模型错误。

比较预测和基线精度时，应重点看 `pred_matched_mpjpe_mm` 与 `baseline_matched_mpjpe_mm`，两者基于相同的有效帧。

## 后续计划

- [ ] 按原项目的 MANO 和坐标定义，把真实 WiLoR、StableHand 输出转换为统一的 21 关节世界坐标序列。
- [ ] 在至少两段真实 RGB 片段上完成评测，核对时间戳、左右手顺序与尺度。
- [ ] 对比逐帧 WiLoR 和冻结 DiT，保留表现变差的真实案例。
- [ ] 结合 RGB 视频人工复核轨迹异常和漏检片段，区分实际观测与原因猜测。
- [ ] 尝试基于质量信息筛选需要复查的片段，并用独立数据验证效果。
- [ ] 在数据许可范围内整理真实演示视频、实验图和项目报告。

## 数据与使用说明

本仓库只存放独立评测工具。原始 RGB 视频、数据集、模型权重、服务器实验输出以及没有授权公开的代码，都不会直接提交到这里。

代码可用不代表相关数据和预训练权重可以任意公开；实际发布之前还需要核对相应许可。完整的服务器操作说明见 [SERVER_WORKFLOW_中文.md](SERVER_WORKFLOW_中文.md)。
