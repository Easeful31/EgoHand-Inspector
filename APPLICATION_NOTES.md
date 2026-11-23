# Application form notes — Action Intelligence

**Role:** 第一视角手部与操作三维重建实习生 / Egocentric 3D · Research Internship

The following is a **truthful draft based on previously discussed work**, not an assertion that EgoHand Inspector has already been validated on real data.

## What to attach

- Required: 1-page Chinese résumé (PDF, ideally).
- Supplemental: a 1–2 page portfolio **after running real experiments**, with a before/after or baseline comparison.
- Links: GitHub repo and real-demo video URL (only after the links actually exist).
- Application form: confirm availability for 2027 winter start, **3 days per week**, expected months, and whether occasional on-site travel to Shanghai is feasible. Do not imply the company has accepted this schedule.

## 'A little about your work' (short Chinese draft)

我主要在做第一视角 RGB 双手三维重建的系统复现与误差分析。近期围绕 StableHand 构建了从 RGB 输入、WiLoR 手部估计、VGGT 相机与场景特征，到世界坐标双手轨迹预测的推理链路，并针对不同数据片段分析检测缺失、手腕/手指误差、相机轨迹与标定等问题。实验中也遇到过时序模型输出未必优于逐帧基线的情况，因此我更关注可重复的评测、失败样本定位和真实数据上的系统诊断。希望在第一视角手部、轨迹及机器人数据质量方面进一步开展研发。

**After real validation**, optionally add one sentence naming EgoHand Inspector, exactly what you built and what real metrics were measured.

## Be prepared to explain

1. Why hand GT and MANO PCA/axis-angle conventions cannot be compared component-wise.
2. Difference between camera/world frames, calibration, alignment, absolute vs root-relative error.
3. Why a frozen temporal model can be worse than an upstream baseline on certain clips.
4. How you distinguish actual failure from normal fast motion and avoid tuning on test labels.
5. The job may prefer longer full-time commitment; state your 3-day/week availability upfront.
