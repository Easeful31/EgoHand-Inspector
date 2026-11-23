# EgoHand Inspector：GitHub 与 StableHand 服务器协作方案

> 当前状态：独立评测工具与合成单元测试已可运行。尚未接入真实 StableHand 预测，也未证明任何改进效果。不要将合成结果当作真实科研指标。

## 1. 组织方式

无需从服务器下载 StableHand、HOT3D、ARCTIC、EgoDex、模型权重或其他大文件。在 StableHand 所在服务器上单独克隆本仓库即可：

```text
/home/qian/chenyuwen/
├── stablehand-repro/            # 已有项目：保留原样
├── stablehand-rgb-deployment/   # 已有 RGB 推理项目：保留原样
└── EgoHand-Inspector/          # 本仓库：仅评测和可视化
    ├── inspector.py
    ├── dashboard.py
    ├── scripts/
    ├── tests/
    └── private_data/          # 服务器本地真实数据，不提交 Git
```

请以服务器**实际路径**为准；上述目录是建议结构，不代表已经访问了服务器。

## 2. 新 GitHub 仓库准备好以后

在服务器终端执行（把 `<你的仓库地址>` 替换成创建好的仓库链接）：

```bash
cd /home/qian/chenyuwen
# 例如：git clone https://github.com/<YOUR_USERNAME>/EgoHand-Inspector.git
git clone <你的仓库地址>
cd EgoHand-Inspector
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m unittest discover -s tests -v
python scripts/make_demo_data.py
python inspector.py --pred demo_data/pred.npz --baseline demo_data/baseline.npz --gt demo_data/gt.npz --out analysis
```

这些命令只验证工具对**合成数据**的运行情况。

## 3. 接入 StableHand 的真实结果（关键步骤）

从你的现有 `stablehand-repro` / `stablehand-rgb-deployment` **已保存的预测结果**中导出：

| 内容 | NPZ 键名 | 形状 / 单位 |
|---|---|---|
| 两手世界坐标关节 | `joints_world` | `[T, 2, 21, 3]`，米，左右手顺序固定 |
| 视频帧时间戳 | `timestamp_sec` | `[T]`，严格递增，秒 |
| 手是否有效 | `valid` | `[T, 2]`，布尔值 |

WiLoR baseline 和 StableHand prediction 必须满足**相同的世界坐标系、左右手定义、关节顺序、单位和时间轴**。如果只有相机坐标或 MANO 参数，必须使用已知的相机外参和各自 MANO 解码器正确转换；不要自行估计焦距或用 GT 拟合尺度。原始 GT 只能用于独立评测，不得用于选择或修改输入预测。

建议保存到：

```text
EgoHand-Inspector/private_data/clip-xxxx/
  pred.npz         # StableHand 冻结模型预测
  baseline.npz     # WiLoR 基线（同世界坐标 / 同时间轴）
  gt.npz           # 可选：仅用于后验评测
```

运行：

```bash
python inspector.py \
  --pred private_data/clip-xxxx/pred.npz \
  --baseline private_data/clip-xxxx/baseline.npz \
  --gt private_data/clip-xxxx/gt.npz \
  --out analysis/clip-xxxx
```

若没有许可使用的 GT，去掉 `--gt` 参数；程序仍可输出检测覆盖率、轨迹速度与异常候选，**不能**凭空计算 MPJPE。

## 4. 公布真实结果之前的核验

1. 先确认数据集、视频、权重、代码和企业资产的许可证与公开许可；默认不公开原始 RGB 视频、标注和可还原的个人敏感数据。
2. 不把包含私人目录、API token、SSH 私钥、`.env` 的文件加入 Git。
3. 如果需要公开结果，只导出经授权的汇总表格、指标图、脱敏案例和文字说明；`analysis/` 当前被 `.gitignore` 排除。
4. 在 README 明确标记真实数据集、片段数量、实验协议、缺失率、模型版本和结果限制；合成示例永远标记 `SYNTHETIC`。
5. **不要在服务器推送 StableHand 的完整原始项目或大规模数据集。**

## 5. 从服务器更新 GitHub

这里推送的是 `EgoHand-Inspector` 仓库的**自有工具代码和可公开结果**，不是 StableHand 全目录。GitHub 身份验证建议用 SSH key 或 `gh auth login`，不要把 token 粘贴到聊天或代码里。

```bash
cd /home/qian/chenyuwen/EgoHand-Inspector
git status
# 只添加确认可公开的具体文件
git add README.md inspector.py dashboard.py scripts tests SERVER_WORKFLOW_中文.md
git commit -m "Document reproducible real-data evaluation workflow"
git push
```

> 提示：新建的 GitHub 仓库可先设为 **private** 审核，再改为 public 用于求职作品集；如果创建时是空仓库，需要首次上传代码，然后再在服务器 `git clone`。

## 6. 我们还缺什么？

目前无法直接访问你的 AWS 服务器，也不知道 StableHand 输出文件的实际格式。下一步只需要你在服务器执行**不读取数据、不泄露密码**的目录检查，告诉我已有预测结果文件的路径和字段/shape，即可写一个精确的数据导出适配器。不要发送原始数据、SSH 私钥或凭据。
