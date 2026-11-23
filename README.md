# EgoHand Inspector

用于第一视角双手三维重建结果的轨迹检查、模型输出对比和异常帧分析。

在 StableHand RGB 推理流程中，WiLoR 前端输出和时序模型预测可能存在明显差异。仅查看整体误差不便定位具体帧，也难以区分检测缺失、相机运动、坐标偏移与手部姿态变化等因素。因此，EgoHand Inspector 将数据格式检查、逐帧统计、轨迹对比和结果可视化整理为独立工具。

本项目不包含新的手部重建模型，也不执行模型训练；主要处理已有推理结果。

## 功能与当前进度

目前已实现以下功能：

- 读取双手三维关节，检查时间戳、有效帧和数组格式。
- 统计关节误差、手腕误差和逐帧轨迹变化；有 GT 时才计算 MPJPE。
- 在共同有效帧上比较两组预测，导出 CSV、JSON 和曲线图。
- 对接现有 StableHand RGB 部署工程，用原项目的 MANO 前向运动学函数解码 108 维状态。
- 分析 StableHand 输出与输入 `proposal` 的关节差异、手腕偏移和偏移随时间的变化。

已经在服务器的 `unseen_video_v12` 片段上完成一次真实数据运行。该片段有 158 帧，左右手各 16 个关节，时间戳跨度约 5.233 秒。MANO 解码及对比报告均已生成。

结果说明：

1. 当前真实片段比较的是 **StableHand 输出与送入时序模型的 proposal**，不是与 GT 的精度比较，也不能直接说成独立 WiLoR baseline 的误差。
2. 原运行记录中的 `metric_scale_verified=false`。下面的空间差值都保留原始坐标单位，不能写成毫米或 MPJPE。

### 一段已完成的运行记录

| 项目 | 左手 | 右手 |
| --- | ---: | ---: |
| 两组预测共同有效帧 | 158 | 158 |
| 平均 16 关节差异（原始单位） | 0.429872 | 0.390676 |
| 平均手腕位置差异（原始单位） | 0.431961 | 0.406158 |
| 去手腕平移后的平均关节差异（原始单位） | 0.036651 | 0.034673 |

上述数值反映两组已保存预测的差异，不代表 StableHand 的精度提升。手腕位置差异明显大于去除手腕平移后的关节差异，后续需要进一步核对坐标约定和偏移的时间变化。

## 项目结构

```text
EgoHand-Inspector/
├── inspector.py                       # 通用 21 关节评测入口
├── dashboard.py                       # 查看评测结果的 Streamlit 页面
├── scripts/
│   ├── run_server_pipeline.py         # 服务器上已有 StableHand 输出的一键分析
│   ├── decode_saved_states.py         # 调用原项目 MANO 解码器
│   ├── analyze_decoded_states.py      # 解码后 16 关节逐帧差异
│   ├── diagnose_real_offsets.py       # 手腕偏移、变化率和保存结果一致性
│   ├── inspect_stablehand_states.py   # 108 维状态中平移通道的差异
│   ├── inspect_stablehand_joints16.py # 已保存 16 关节的连续性检查
│   ├── audit_stablehand_exports.py    # 文件结构和解码代码位置检查
│   ├── make_demo_data.py              # 生成合成测试数据
│   └── render_preview.py              # 通用 21 关节骨架视频预览
├── tests/
├── requirements.txt
└── SERVER_WORKFLOW_中文.md
```

`private_data/`、`analysis/` 等本地结果目录不提交到仓库。真实数据、模型权重和 MANO 模型文件也不在这里。

## 运行

### 1. 环境安装与基础测试

Python 3.11 已验证。

```bash
conda create -n egohand-inspector python=3.11 -y
conda activate egohand-inspector
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

不需要 StableHand 模型也能运行合成样例：

```bash
python scripts/make_demo_data.py
python inspector.py \
  --pred demo_data/pred.npz \
  --baseline demo_data/baseline.npz \
  --gt demo_data/gt.npz \
  --out analysis
```

`analysis/` 下会生成 `summary.json`、`per_frame.csv`、`review_flags.csv`、`timeline.png` 和 `REPORT.md`。

**合成样例仅用于测试代码**，里面人工加入了轨迹跳变和缺失帧，不属于真实模型评测。

### 2. 分析现有 StableHand 推理结果

目录按照下面的方式放置：

```text
workdir/
├── stablehand-rgb-deployment/
└── EgoHand-Inspector/
```

在 `EgoHand-Inspector` 中执行：

```bash
conda activate egohand-inspector
python scripts/run_server_pipeline.py
```

脚本默认从仓库的上一级目录寻找 `stablehand-rgb-deployment`；也可以手动指定：

```bash
python scripts/run_server_pipeline.py --server-root /path/to/workdir
```

脚本先检查已保存的状态、16 关节轨迹和时间戳，再寻找能导入原 `official_mano` 的 Python 环境，对 `pred_world` 和 `proposal` 进行相同的 MANO 解码。它不会重新训练或运行 RGB 推理。

这部分依赖原 StableHand 部署环境以及有权限使用的 MANO 文件，单独克隆本仓库并不能完成真实数据解码。

主要输出文件：

- `private_data/unseen_video_v12_full_pipeline/comparison/REPORT.md`：两组预测的 16 关节差异。
- `private_data/unseen_video_v12_full_pipeline/offset_diagnostics/REPORT.md`：手腕偏移和时序变化。
- 对应目录下的 `summary.json`、`per_frame.csv` 和 PNG 曲线。

如果解码依赖不满足，会在 `RUN_STATUS.md` 中记录已完成的步骤和错误原因。其他命令和目录说明见 [SERVER_WORKFLOW_中文.md](SERVER_WORKFLOW_中文.md)。

### 3. 通用 21 关节评测

`inspector.py` 接受统一格式的 NPZ：

| 字段 | 形状 | 说明 |
| --- | --- | --- |
| `joints_world` | `(T, 2, 21, 3)` | 左、右手；固定世界坐标系；单位为米；第 0 个关节为手腕 |
| `timestamp_sec` | `(T,)` | 严格递增的时间戳，单位为秒 |
| `valid` | `(T, 2)` | 可选的有效帧掩码 |

预测、基线和 GT 的关节顺序、左右手、单位、时间戳及世界坐标系必须一致。程序能检查数组和时间戳，但不能自动识别错误标定。

```bash
python inspector.py \
  --pred private_data/clip/pred.npz \
  --baseline private_data/clip/baseline.npz \
  --gt private_data/clip/gt.npz \
  --out analysis/clip
```

没有 GT 时去掉 `--gt`，仍可检查轨迹和有效帧，但不生成 MPJPE。误差计算不对 GT 做刚体或尺度拟合；root-relative MPJPE 只去除手腕平移，不进行旋转对齐。

当前通用评测要求 **21 关节、真实米制尺度**。服务器现有的 16 关节输出尚未完成对应转换，不能直接传给这一入口。

### 4. 可视化

```bash
python -m pip install -r requirements-dashboard.txt
streamlit run dashboard.py
```

这个页面读取 `inspector.py` 产生的报告和 21 关节 NPZ；目前还没有直接连接到上述真实 16 关节结果。骨架视频也通过 `scripts/render_preview.py` 在通用 21 关节格式下生成。真实 RGB 与 16 关节结果的同步展示仍待接入。

## 后续工作

- 核对 `proposal` 与 `pred_world` 的坐标约定，检查较大的手腕偏移是不是参考系或模型输出定义造成的。
- 将偏移较大的帧与原 RGB 视频对应起来，人工确认具体表现。
- 在其他真实片段上重复分析，避免只根据一段视频下结论。
- 补充 16/21 关节对应关系及可验证的米制评测协议，再做独立 GT 精度对比。

当前版本以评测和问题排查为主。真实 RGB 同步展示、多片段验证及独立 GT 精度评测尚未完成，因此不将现有预测差异解释为重建精度提升。

## 说明

仓库只包含这里编写的评测代码。StableHand、WiLoR、MANO 等模型及其数据需按各自的使用许可获取；原始视频、模型权重和未经授权的实验数据不包含在仓库中。
