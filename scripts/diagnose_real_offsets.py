#!/usr/bin/env python3
"""已有真实 16 关节结果的进一步诊断：平移偏移、时序变化、保存结果一致性。

只读已保存的推理文件，不重新运行 StableHand、不使用 GT、不做尺度校准。
所有几何量均采用未验证的原始坐标单位；均不是重建精度指标。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HANDS = ("left", "right")


def _stats(a):
    a = np.asarray(a, dtype=np.float64)
    a = a[np.isfinite(a)]
    return {
        "count": int(len(a)),
        "mean": float(a.mean()) if len(a) else None,
        "median": float(np.median(a)) if len(a) else None,
        "p95": float(np.quantile(a, .95)) if len(a) else None,
        "max": float(a.max()) if len(a) else None,
    }


def analyze(decoded_file, saved_hands_file=None):
    with np.load(decoded_file, allow_pickle=False) as z:
        need = ("pred_joints16", "proposal_joints16", "pred_valid",
                "proposal_valid", "timestamp_sec", "metric_scale_verified")
        for k in need:
            if k not in z.files:
                raise ValueError(f"{decoded_file}: 缺少 {k}")
        pred = np.asarray(z["pred_joints16"], np.float64)
        base = np.asarray(z["proposal_joints16"], np.float64)
        pv = np.asarray(z["pred_valid"], bool)
        bv = np.asarray(z["proposal_valid"], bool)
        ts = np.asarray(z["timestamp_sec"], np.float64)
        metric_verified = bool(z["metric_scale_verified"].item())
    T = len(pred)
    if T < 2 or pred.shape != (T, 2, 16, 3) or base.shape != pred.shape:
        raise ValueError("预测和输入 proposal 必须都是 [T,2,16,3] 且 T>=2")
    if pv.shape != (T, 2) or bv.shape != (T, 2):
        raise ValueError("有效帧标记必须是 [T,2]")
    if ts.shape != (T,) or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("时间戳应为严格递增的 [T] 秒")
    matched = pv & bv & np.isfinite(pred).all(axis=(2, 3)) & np.isfinite(base).all(axis=(2, 3))
    dt = np.diff(ts)
    wrist_delta = pred[:, :, 0, :] - base[:, :, 0, :]
    wrist_norm = np.linalg.norm(wrist_delta, axis=-1)
    abs_16 = np.linalg.norm(pred - base, axis=-1).mean(axis=-1)
    relative = ((pred - pred[:, :, :1, :]) -
                (base - base[:, :, :1, :]))
    shape_diff = np.linalg.norm(relative, axis=-1).mean(axis=-1)

    summary = {
        "analysis": "real_prediction_disagreement_and_offset_diagnostics",
        "frames": T,
        "timestamp_span_sec": float(ts[-1] - ts[0]),
        "metric_scale_verified": metric_verified,
        "coordinate_units": "UNVERIFIED_RAW_COORDINATES",
        "ground_truth_used": False,
        "notes": [
            "Only compares two saved outputs. Not MPJPE, accuracy or proof of improvement.",
            "Mean wrist offset is estimated only between predictions for diagnosis; it is not used to modify predictions or fit ground truth.",
            "A near-constant offset may reflect reference frames or model corrections; neither explanation is established here.",
            "No meters, millimeters, physical speeds, camera alignment or joint-count extrapolation are assumed.",
            "Saved joints check tests numeric agreement only; source provenance must be confirmed independently.",
        ],
        "hands": {},
    }

    saved = None
    saved_valid = None
    if saved_hands_file is not None:
        with np.load(saved_hands_file, allow_pickle=False) as z:
            if "joints" not in z.files:
                raise ValueError(f"{saved_hands_file}: 缺少 joints")
            saved = np.asarray(z["joints"], np.float64)
            saved_valid = (np.asarray(z["valid_fk"], bool)
                           if "valid_fk" in z.files else np.ones((T, 2), bool))
        if saved.shape != pred.shape or saved_valid.shape != (T, 2):
            raise ValueError("已保存的 16 关节与本次解码的 T/左右手/关节数不一致")

    rows = []
    for h, hand in enumerate(HANDS):
        ok = matched[:, h]
        if ok.any():
            mean_offset = wrist_delta[ok, h, :].mean(axis=0)
        else:
            mean_offset = np.full(3, np.nan)
        residual = np.full(T, np.nan)
        residual[ok] = np.linalg.norm(wrist_delta[ok, h, :] - mean_offset, axis=-1)
        offset_change_rate = np.full(T, np.nan)
        consecutive = ok[1:] & ok[:-1]
        delta_shift = np.linalg.norm(wrist_delta[1:, h] - wrist_delta[:-1, h], axis=-1) / dt
        offset_change_rate[1:][consecutive] = delta_shift[consecutive]
        largest = sorted(np.where(ok)[0].tolist(), key=lambda i: -residual[i])[:10]
        largest_rate = sorted(np.where(np.isfinite(offset_change_rate))[0].tolist(),
                              key=lambda i: -offset_change_rate[i])[:10]

        hand_result = {
            "matched_valid_frames": int(ok.sum()),
            "mean_wrist_offset_xyz_raw": [float(x) for x in mean_offset],
            "mean_wrist_offset_norm_raw": (float(np.linalg.norm(mean_offset)) if ok.any() else None),
            "wrist_disagreement_norm_raw": _stats(wrist_norm[ok, h]),
            "joint16_disagreement_raw": _stats(abs_16[ok, h]),
            "root_relative_joint16_disagreement_raw": _stats(shape_diff[ok, h]),
            "wrist_delta_residual_after_mean_offset_raw": _stats(residual),
            "wrist_delta_change_rate_raw_per_second": _stats(offset_change_rate),
            "largest_offset_residual_frame_indices": largest,
            "largest_offset_change_rate_frame_indices": largest_rate,
        }
        if saved is not None:
            good = (saved_valid[:, h] & np.isfinite(saved[:, h]).all(axis=(1, 2))
                    & ok)
            ref_to_pred = np.linalg.norm(saved[:, h] - pred[:, h], axis=-1).mean(axis=-1)
            ref_to_base = np.linalg.norm(saved[:, h] - base[:, h], axis=-1).mean(axis=-1)
            hand_result["saved_joints16_consistency"] = {
                "comparable_frames": int(good.sum()),
                "difference_to_decoded_pred_raw": _stats(ref_to_pred[good]),
                "difference_to_decoded_proposal_raw": _stats(ref_to_base[good]),
            }
        summary["hands"][hand] = hand_result

        for t in range(T):
            rows.append({
                "frame": t,
                "hand": hand,
                "timestamp_sec": float(ts[t]),
                "matched": int(ok[t]),
                "wrist_delta_x_raw": float(wrist_delta[t, h, 0]) if ok[t] else "",
                "wrist_delta_y_raw": float(wrist_delta[t, h, 1]) if ok[t] else "",
                "wrist_delta_z_raw": float(wrist_delta[t, h, 2]) if ok[t] else "",
                "wrist_delta_norm_raw": float(wrist_norm[t, h]) if ok[t] else "",
                "wrist_offset_residual_raw": float(residual[t]) if ok[t] else "",
                "offset_change_rate_raw_per_second":
                    float(offset_change_rate[t]) if np.isfinite(offset_change_rate[t]) else "",
                "joint16_disagreement_raw": float(abs_16[t, h]) if ok[t] else "",
                "root_relative_joint16_disagreement_raw": float(shape_diff[t, h]) if ok[t] else "",
            })
    return summary, rows


def write(summary, rows, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (out / "per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    fig, axes = plt.subplots(3, 1, figsize=(11, 10), sharex=True, layout="constrained")
    keys = [
        ("wrist_delta_norm_raw", "Wrist difference norm (raw units)"),
        ("wrist_offset_residual_raw", "Residual after mean wrist offset (raw units)"),
        ("offset_change_rate_raw_per_second", "Frame-to-frame change in wrist delta (raw units/s)"),
    ]
    for idx, (key, title) in enumerate(keys):
        for hand in HANDS:
            subset = [r for r in rows if r["hand"] == hand]
            x = [r["timestamp_sec"] for r in subset]
            y = [float(r[key]) if r[key] != "" else np.nan for r in subset]
            axes[idx].plot(x, y, label=hand)
        axes[idx].set_ylabel(title)
        axes[idx].grid(alpha=.2)
        axes[idx].legend()
    axes[-1].set_xlabel("Time since first frame (s)")
    fig.suptitle("StableHand vs proposal - prediction disagreement only (no GT)")
    fig.savefig(out / "offset_diagnostics.png", dpi=140)
    plt.close(fig)

    lh, rh = (summary["hands"][name] for name in HANDS)
    def fmt(hand, key, nested=None):
        value = hand[key] if nested is None else hand[key][nested]
        if value is None:
            return "-"
        return f"{value:.6f}" if isinstance(value, float) else str(value)
    lines = [
        "# StableHand 真实输出：系统性偏移与时序差异诊断",
        "",
        f"**数据：** {summary['frames']} 帧，时间跨度 {summary['timestamp_span_sec']:.3f} 秒。",
        "**重要：** 数据尺度未验证，以下均为原始坐标单位；没有 GT，不是 MPJPE。",
        "",
        "| 指标 | 左手 | 右手 |",
        "| --- | ---: | ---: |",
        f"| 共同有效帧 | {lh['matched_valid_frames']} | {rh['matched_valid_frames']} |",
        f"| 平均手腕偏移向量长度 | {fmt(lh, 'mean_wrist_offset_norm_raw')} | {fmt(rh, 'mean_wrist_offset_norm_raw')} |",
        f"| 手腕差异均值 | {fmt(lh, 'wrist_disagreement_norm_raw', 'mean')} | {fmt(rh, 'wrist_disagreement_norm_raw', 'mean')} |",
        f"| 手腕偏移残差均值 | {fmt(lh, 'wrist_delta_residual_after_mean_offset_raw', 'mean')} | {fmt(rh, 'wrist_delta_residual_after_mean_offset_raw', 'mean')} |",
        f"| 16关节差异均值 | {fmt(lh, 'joint16_disagreement_raw', 'mean')} | {fmt(rh, 'joint16_disagreement_raw', 'mean')} |",
        f"| 去腕平移后16关节差异均值 | {fmt(lh, 'root_relative_joint16_disagreement_raw', 'mean')} | {fmt(rh, 'root_relative_joint16_disagreement_raw', 'mean')} |",
        "",
        "## 建议按顺序查看的候选帧",
        "",
        f"- 左手偏移残差：{lh['largest_offset_residual_frame_indices']}",
        f"- 右手偏移残差：{rh['largest_offset_residual_frame_indices']}",
        f"- 左手偏移变化率：{lh['largest_offset_change_rate_frame_indices']}",
        f"- 右手偏移变化率：{rh['largest_offset_change_rate_frame_indices']}",
        "",
        "偏移接近常量时，需要核对坐标原点和两组输出的定义；",
        "偏移明显随时间变化时，需要结合实际 RGB 视频核对相机运动、手部运动及检测状态。",
        "以上只是排查顺序，不是自动确定错误原因。",
    ]
    if "saved_joints16_consistency" in lh:
        lines += ["", "## 与原项目已保存的16关节文件做数值一致性检查", ""]
        for hand in HANDS:
            v = summary["hands"][hand]["saved_joints16_consistency"]
            lines.append(f"- {hand}: 共同有效帧 {v['comparable_frames']}；"
                         f"距解码 StableHand 均值 {v['difference_to_decoded_pred_raw']['mean']}；"
                         f"距解码 proposal 均值 {v['difference_to_decoded_proposal_raw']['mean']}")
        lines += ["", "此检查不判定哪个文件是真值，也不能单凭数值接近确认来源。"]
    lines += [
        "", "## 局限",
        "", "- 全部数值是同一实验中两组输出的相互差异，不代表精度。",
        "- 平均偏移仅用于诊断，未回写预测，不是对 GT 的配准。",
        "- 该片段绝对尺度未验证，也没有独立真值。",
        "- 候选异常还需要结合有权使用的 RGB 视频逐帧确认。",
        "",
    ]
    (out / "REPORT.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decoded", required=True, type=Path)
    p.add_argument("--saved-hands", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    result, rows = analyze(a.decoded, a.saved_hands)
    write(result, rows, a.out)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"\n已写入：{a.out / 'REPORT.md'}")


if __name__ == "__main__":
    main()
