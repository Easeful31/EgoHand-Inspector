# EgoHand Inspector

**第一视角双手三维轨迹分析与质量检查工具**

面向手部三维重建及具身智能操作数据处理场景，将已有模型预测转换为可检查的三维轨迹，对比不同预测结果，定位需要复核的片段，并结合原始视频辅助分析。

## 项目背景

第一视角手部重建会受到遮挡、快速运动、相机位姿变化等因素影响。仅查看平均关节误差，难以定位问题发生的具体时间和手部位置。EgoHand Inspector 将模型输出解码、数据检查、逐帧对比、候选异常筛选及可视化整理为统一的处理流程。

## 技术流程

```mermaid
flowchart LR
    A["StableHand 已有预测<br/>108 维双手状态"] --> B["MANO 前向运动学<br/>每手 16 个关节"]
    B --> C["时间戳与有效帧检查"]
    C --> D["逐帧轨迹及手腕偏移分析"]
    D --> E["候选帧筛选"]
    E --> F["三维对比视频与报告"]
    G["原始 RGB 视频"] --> H["视频时间轴检查"]
    H --> F
```

| 模块 | 功能 |
| --- | --- |
| 数据适配 | 复用 StableHand 原 MANO 解码器，将双手参数转换为三维关节 |
| 轨迹分析 | 比较共同有效帧，统计关节位置差异、手腕偏移和时序变化 |
| 质量检查 | 定位缺失帧、轨迹变化及预测差异较大的复核候选 |
| 可视化 | 导出逐帧曲线、三维对比图和 RGB / 三维拼接预览 |
| 批量处理 | 自动发现兼容片段，记录处理状态并汇总结果 |

技术栈：Python、NumPy、Matplotlib、MANO、FFmpeg、Streamlit、GitHub Actions。StableHand 与 WiLoR 属于上游模型，本项目主要负责结果适配、分析和检查，不包含新的重建网络。

## 实验记录

在两段真实第一视角操作视频的已保存预测上完成批量运行，共 **446 帧**。两段均成功生成三维对比视频和 RGB 拼接预览，共筛出 6 个待人工复核的候选位置。

| 片段 | 帧数 | 左手有效帧 | 右手有效帧 | 平均关节差异（左 / 右） |
| --- | ---: | ---: | ---: | ---: |
| EgoDex 开盖操作 | 288 | 279 | 283 | 0.3804 / 0.3622 |
| Lego 组装与拆卸操作 | 158 | 158 | 158 | 0.4299 / 0.3907 |

两段实验重新解码的 16 关节结果与原工程保存的关节在共同有效帧上数值一致。手腕位置差异明显大于去除手腕平移后的关节差异，其中 Lego 片段的偏移更接近固定偏移，EgoDex 开盖片段的偏移随时间变化更明显。

表中的数值为 StableHand 与输入 `proposal` 的差异，绝对尺度未验证，不作为毫米级误差或模型精度指标。候选帧尚待人工复核，RGB 拼接通过程序的时间轴检查，但实际画面同步仍需确认。

详细数据、偏移统计和复核位置见 [实验记录](EXPERIMENTS.md)。

## 运行

### 通用示例

使用 Python 3.11。以下示例不需要模型权重或真实数据。

```bash
python -m pip install -r requirements.txt
python scripts/make_demo_data.py
python inspector.py --pred demo_data/pred.npz --baseline demo_data/baseline.npz --gt demo_data/gt.npz --out analysis
```

示例使用合成数据测试代码功能，不属于真实模型实验。

### StableHand 已有输出分析

在已部署 StableHand RGB 工程的服务器上执行：

```bash
python scripts/complete_project.py
```

该命令自动查找兼容片段、调用已有 MANO 环境、生成诊断报告及视频，不重新运行模型推理。输出保存在 `private_data/`。

环境要求、输入协议、单片段运行及输出路径见 [服务器运行说明](SERVER_WORKFLOW_中文.md)。

## 本地演示

已有批量实验结果时，可直接导出包含视频、诊断曲线和候选帧图片的离线网页，不重复运行模型：

```bash
python scripts/export_demo_bundle.py
```

生成 `private_data/egohand_demo.zip`，解压后打开 `EgoHand-Inspector-Demo/index.html`。默认仅包含三维对比视频；在数据许可允许且同步已人工检查的情况下，可通过 `--include-rgb` 导出 RGB 拼接预览。

## 项目结构

```text
inspector.py                       通用 21 关节评测
dashboard.py                       21 关节结果查看页面
scripts/
  complete_project.py              批量处理入口
  run_server_pipeline.py           单片段分析流程
  decode_saved_states.py           MANO 参数解码
  analyze_decoded_states.py        16 关节差异分析
  diagnose_real_offsets.py         手腕偏移分析
  build_case_study.py              复核候选与视频生成
  export_demo_bundle.py            本地演示材料导出
tests/                             自动化测试
```

```bash
python -m unittest discover -s tests -v
```

## 数据说明

通用评测入口支持具备一致关节定义、时间轴和米制世界坐标的 21 关节序列；有独立 GT 时可计算 MPJPE。当前真实实验采用原项目的 16 关节输出，主要用于模型输出差异诊断。

真实视频、模型权重和本地实验文件不随仓库发布。展示涉及第三方数据的材料前需核对相应许可。
