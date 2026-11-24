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

已在服务器上对 `egodex_add_remove_lid_v1` 和 `unseen_video_v12` 两段真实保存结果完成批量检查。原 MANO 解码、16 关节差异分析和视频导出均运行成功。

### 真实输出检查结果

| 片段 | 帧数 | 左手共同有效帧 | 右手共同有效帧 | 左手平均16关节差异 | 右手平均16关节差异 |
| --- | ---: | ---: | ---: | ---: | ---: |
| EgoDex 开盖 | 288 | 279 | 283 | 0.3804 | 0.3622 |
| 未见视频 | 158 | 158 | 158 | 0.4299 | 0.3907 |

表中比较的是 StableHand 输出与输入 `proposal`，不是与 GT 的误差。两段运行的 `metric_scale_verified=false`，数值保留原始坐标单位，不能写作毫米或 MPJPE。两段均已生成三维对比 MP4 和 RGB 拼接预览，但逐帧同步仍待人工确认。

重新解码的 16 关节与原项目保存的 `hands_world.npz` 在共同有效帧上的差异为 0。针对手腕偏移、局部关节结构及需复核帧的具体结果，见 [真实输出检查记录](EXPERIMENTS.md)。


## 项目结构

```text
EgoHand-Inspector/
├── inspector.py                       # 通用 21 关节评测入口
├── dashboard.py                       # 查看评测结果的 Streamlit 页面
├── scripts/
│   ├── complete_project.py            # 批量片段发现和结果汇总
│   ├── build_case_study.py             # 候选帧、三维视频和RGB配对预览
│   ├── run_server_pipeline.py         # 单个片段的完整检查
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
├── EXPERIMENTS.md
└── SERVER_WORKFLOW_中文.md
```

`private_data/`、`analysis/` 等本地结果目录不提交到仓库。真实数据、模型权重和 MANO 模型文件也不在这里。

## 批量处理真实片段

在与 StableHand 部署目录并列的位置运行：

```bash
cd /home/qian/chenyuwen/EgoHand-Inspector
conda activate egohand-inspector
python -m pip install -r requirements.txt
python scripts/complete_project.py
cat private_data/PROJECT_SUMMARY/INDEX.md
```

`complete_project.py` 会搜索部署工程中结构完整的已保存输出，运行测试并逐段进行 MANO 解码、16 关节对比、手腕偏移诊断和候选案例筛选。所有结果集中在 `private_data/` 下，不调用推理、训练或 GT，也不上传私有数据。一次默认最多处理 20 个兼容片段，超出的目录会记录为跳过。若某段解码失败，会保留已完成的诊断和具体错误，不会影响其他片段继续运行。

每个成功处理的片段会生成 `comparison/`、`offset_diagnostics/` 和 `case_study/` 三类结果。后者包含：

- `CASE_STUDY.md`：自动选出的复核窗口、具体帧号和时间戳，均标记为待人工复核。
- `review_cases.csv`、`review_cases.json`：可继续人工填写的复核记录。
- `C01_*.png` 等图片：两组 16 关节输出的同帧三维对比。
- `pose_comparison.mp4`：真实预测的三维动画。
- `rgb_pose_comparison.mp4`：仅在原 RGB 的帧数、帧率、容器时间戳能够支持配对时生成；即使自动配对成功，仍需人工确认同步。

`private_data/PROJECT_SUMMARY/INDEX.md` 会列出处理成功的片段及跳过原因，避免把未处理的数据误写成实验成果。

> 该流程输出的是 StableHand 和输入 proposal 的差异。没有可靠 GT 与米制尺度时，不输出 MPJPE，也不自动认定任何候选帧属于模型失败。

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

Streamlit 页面仍读取通用 21 关节评测结果。真实 16 关节数据由 `build_case_study.py` 生成独立 PNG、MP4 和复核清单；RGB 只有通过视频和时间轴检查后才会加入同屏画面。两种格式尚未合并为同一个交互页面。

## 后续工作

- 核对 `proposal` 与 `pred_world` 的坐标约定，检查较大的手腕偏移是不是参考系或模型输出定义造成的。
- 人工复核自动筛出的候选窗口，确认 RGB 同步、遮挡与手部运动情况，记录观察结果。
- 继续收集具有完整输出协议的真实片段，扩大批量诊断范围。
- 补充 16/21 关节对应关系及可验证的米制评测协议，再做独立 GT 精度对比。

当前版本提供真实 16 关节复核图、轨迹视频和有条件的 RGB 自动拼接。是否成功处理更多片段、RGB 是否实际对齐，需要以服务器本地生成的 INDEX.md 和复核结果为准。独立 GT 精度评测仍未完成，不能将两组预测的差异解释为重建精度提升。

## 说明

仓库只包含这里编写的评测代码。StableHand、WiLoR、MANO 等模型及其数据需按各自的使用许可获取；原始视频、模型权重和未经授权的实验数据不包含在仓库中。
