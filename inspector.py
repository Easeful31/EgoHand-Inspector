#!/usr/bin/env python3
"""EgoHand Inspector: reproducible, coordinate-aware quality analysis.

Only accepts explicitly exported WORLD-space 21-joint hand trajectories.
It does not estimate calibration, auto-align trajectories, or change predictions.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HAND_NAMES = ("left", "right")
WRIST_INDEX = 0


def load_sequence(path):
    """Load explicit contract: joints_world[T,2,21,3] in meters, timestamp_sec[T]."""
    with np.load(path, allow_pickle=False) as data:
        for k in ("joints_world", "timestamp_sec"):
            if k not in data.files:
                raise ValueError(f"{path}: missing required key {k!r}")
        joints = np.asarray(data["joints_world"], dtype=np.float64)
        ts = np.asarray(data["timestamp_sec"], dtype=np.float64)
        raw_valid = np.asarray(data["valid"], dtype=np.bool_) if "valid" in data.files else np.ones(joints.shape[:2], dtype=bool)
        synthetic = bool(data["synthetic_demo"].item()) if "synthetic_demo" in data.files else False
    if joints.ndim != 4 or joints.shape[1:] != (2, 21, 3):
        raise ValueError(f"{path}: joints_world must have shape [T, 2, 21, 3], got {joints.shape}")
    if ts.shape != (joints.shape[0],):
        raise ValueError(f"{path}: timestamp_sec must have shape [T], got {ts.shape}")
    if raw_valid.shape != joints.shape[:2]:
        raise ValueError(f"{path}: valid must have shape [T,2]")
    if not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError(f"{path}: timestamps must be finite and strictly increasing")
    valid = raw_valid & np.isfinite(joints).all(axis=(2, 3))
    return {"joints": joints, "ts": ts, "valid": valid, "synthetic_demo": synthetic}


def assert_same_timeline(a, b, label):
    if a["joints"].shape != b["joints"].shape or not np.allclose(a["ts"], b["ts"], rtol=0, atol=1e-5):
        raise ValueError(f"{label} timelines/shapes differ. Explicitly synchronize inputs before evaluation; no silent matching.")


def position_errors(pred, gt):
    # Errors are in millimeters. No rigid, scale, or root alignment is performed.
    delta = pred - gt
    per_joint = np.linalg.norm(delta, axis=-1) * 1000
    absolute_mpjpe = per_joint.mean(axis=-1)
    wrist = per_joint[:, :, WRIST_INDEX]
    # Translation-only wrist centering, not wrist rotation / Procrustes alignment.
    p_rel = pred - pred[:, :, WRIST_INDEX:WRIST_INDEX + 1, :]
    g_rel = gt - gt[:, :, WRIST_INDEX:WRIST_INDEX + 1, :]
    root_relative = np.linalg.norm(p_rel - g_rel, axis=-1).mean(axis=-1) * 1000
    return absolute_mpjpe, wrist, root_relative


def hand_speeds(sequence):
    ts = sequence["ts"]
    w = sequence["joints"][:, :, WRIST_INDEX, :]
    valid = sequence["valid"]
    speeds = np.full(valid.shape, np.nan)
    both = valid[1:] & valid[:-1]
    delta = np.linalg.norm(w[1:] - w[:-1], axis=-1) / np.diff(ts)[:, None]
    speeds[1:][both] = delta[both]
    return speeds


def masked_mean(arr, mask):
    values = np.asarray(arr)[mask]
    return round(float(np.mean(values)), 4) if values.size else None


def evaluate(pred, gt=None, baseline=None, speed_threshold=2.5):
    if gt is not None:
        assert_same_timeline(pred, gt, "GT")
    if baseline is not None:
        assert_same_timeline(pred, baseline, "Baseline")
    T = len(pred["ts"])
    s = hand_speeds(pred)
    b_s = hand_speeds(baseline) if baseline is not None else None
    err = position_errors(pred["joints"], gt["joints"]) if gt is not None else None
    b_err = position_errors(baseline["joints"], gt["joints"]) if gt is not None and baseline is not None else None
    rows = []
    flags = []
    for t in range(T):
        for h, hand in enumerate(HAND_NAMES):
            p_ok = bool(pred["valid"][t, h])
            g_ok = bool(gt["valid"][t, h]) if gt is not None else False
            b_ok = bool(baseline["valid"][t, h]) if baseline is not None else False
            sp = float(s[t, h]) if np.isfinite(s[t, h]) else None
            jump = p_ok and sp is not None and sp > speed_threshold
            reason = "suspected_wrist_jump" if jump else ("missing_prediction" if not p_ok else "")
            row = {
                "frame": t, "timestamp_sec": round(float(pred["ts"][t]), 6), "hand": hand,
                "pred_valid": int(p_ok), "gt_valid": int(g_ok), "baseline_valid": int(b_ok),
                "wrist_speed_mps": round(sp, 4) if sp is not None else "",
                "baseline_wrist_speed_mps": round(float(b_s[t, h]), 4) if b_s is not None and np.isfinite(b_s[t, h]) else "",
                "mpjpe_mm": round(float(err[0][t, h]), 4) if err is not None and p_ok and g_ok else "",
                "wrist_error_mm": round(float(err[1][t, h]), 4) if err is not None and p_ok and g_ok else "",
                "root_relative_mpjpe_mm": round(float(err[2][t, h]), 4) if err is not None and p_ok and g_ok else "",
                "baseline_mpjpe_mm": round(float(b_err[0][t, h]), 4) if b_err is not None and b_ok and g_ok else "",
                "flag": reason,
            }
            rows.append(row)
            if reason:
                flags.append({"frame": t, "timestamp_sec": row["timestamp_sec"], "hand": hand, "reason": reason,
                              "wrist_speed_mps": sp if sp is not None else ""})

    summary = {
        "data_origin": "SYNTHETIC_TEST_DATA" if pred["synthetic_demo"] else "USER_EXPORTED_DATA",
        "frames": T,
        "hands": {},
        "speed_threshold_mps": speed_threshold,
        "notes": [
            "All coordinates must be world-space in meters, same units/frame/order across files.",
            "No GT-based parameter tuning, rigid alignment, or scale fitting is performed.",
            "High wrist speed is only a review candidate, NOT proven model failure.",
            "Predictions and baselines should be generated independently of GT.",
            "Comparative errors use the SAME available pred/baseline/GT frames per hand.",
        ],
    }
    for h, hand in enumerate(HAND_NAMES):
        pr = pred["valid"][:, h]
        item = {
            "prediction_coverage": round(float(pr.mean()), 4),
            "prediction_valid_frames": int(pr.sum()),
            "suspected_wrist_jump_frames": int(np.count_nonzero(np.isfinite(s[:, h]) & (s[:, h] > speed_threshold))),
            "p95_wrist_speed_mps": round(float(np.quantile(s[np.isfinite(s[:, h]), h], 0.95)), 4) if np.isfinite(s[:, h]).any() else None,
        }
        if gt is not None:
            common_pg = pr & gt["valid"][:, h]
            item["gt_evaluated_frames"] = int(common_pg.sum())
            item["mpjpe_mm"] = masked_mean(err[0][:, h], common_pg)
            item["wrist_error_mm"] = masked_mean(err[1][:, h], common_pg)
            item["root_relative_mpjpe_mm"] = masked_mean(err[2][:, h], common_pg)
        if baseline is not None:
            br = baseline["valid"][:, h]
            item["baseline_coverage"] = round(float(br.mean()), 4)
            if gt is not None:
                common = pr & br & gt["valid"][:, h]
                item["matched_evaluated_frames"] = int(common.sum())
                item["pred_matched_mpjpe_mm"] = masked_mean(err[0][:, h], common)
                item["baseline_matched_mpjpe_mm"] = masked_mean(b_err[0][:, h], common)
                if common.any():
                    item["pred_minus_baseline_mpjpe_mm"] = round(float(np.mean(err[0][common, h] - b_err[0][common, h])), 4)
                else:
                    item["pred_minus_baseline_mpjpe_mm"] = None
        summary["hands"][hand] = item
    return summary, rows, flags


def save_csv(rows, path):
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_timelines(rows, output_png, synthetic=False):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(3, 1, figsize=(13, 9), sharex=True, layout="constrained")
    for name in HAND_NAMES:
        r = [x for x in rows if x["hand"] == name]
        ts = np.array([x["timestamp_sec"] for x in r])
        sp = np.array([float(x["wrist_speed_mps"]) if x["wrist_speed_mps"] != "" else np.nan for x in r])
        err = np.array([float(x["mpjpe_mm"]) if x["mpjpe_mm"] != "" else np.nan for x in r])
        base = np.array([float(x["baseline_mpjpe_mm"]) if x["baseline_mpjpe_mm"] != "" else np.nan for x in r])
        available = np.array([x["pred_valid"] for x in r])
        axes[0].plot(ts, sp, label=name)
        if np.isfinite(err).any():
            axes[1].plot(ts, err, label=f"{name} pred")
        if np.isfinite(base).any():
            axes[1].plot(ts, base, linestyle="--", label=f"{name} baseline")
        axes[2].step(ts, available + (0 if name == "left" else 1.3), where="post", label=name)
    axes[0].set(ylabel="Wrist speed (m/s)", title="Trajectory inspection")
    axes[1].set(ylabel="MPJPE (mm)")
    axes[2].set(ylabel="Valid detection (offset)", xlabel="Time (seconds)")
    for ax in axes:
        ax.grid(alpha=0.2)
        if ax.get_legend_handles_labels()[0]:
            ax.legend(loc="upper right")
    if synthetic:
        fig.suptitle("SYNTHETIC TEST DATA — NOT A REAL EXPERIMENT", color="crimson", fontweight="bold")
    fig.savefig(output_png, dpi=140)
    plt.close(fig)


def write_report(summary, out):
    lines = ["# EgoHand Inspector — Automated Experiment Summary", "", f"**Origin:** {summary['data_origin']}",
             f"**Frames:** {summary['frames']}", "", "## Results", ""]
    for hand, record in summary["hands"].items():
        lines.append(f"### {hand.title()} hand")
        for k, v in record.items():
            lines.append(f"- {k}: {v}")
        lines.append("")
    lines += ["## Limitations / Evaluation protocol", ""] + [f"- {n}" for n in summary["notes"]]
    lines += ["", "## Next steps (human review required)", "", "1. Review flagged frames with RGB video and tracking output.",
              "2. Verify coordinate definitions, units, intrinsics/extrinsics and camera timestamps.",
              "3. Classify observed failures, then apply a justified change and re-run the same protocol.",
              "4. Do not claim error reductions unless verified on independent held-out sequences.", ""]
    Path(out).write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description="3D hand reconstruction trajectory quality inspector")
    parser.add_argument("--pred", required=True, help="world-space hand pose NPZ")
    parser.add_argument("--gt", help="optional ground-truth NPZ; used ONLY in evaluation")
    parser.add_argument("--baseline", help="optional baseline prediction NPZ")
    parser.add_argument("--out", required=True, help="output directory")
    parser.add_argument("--speed-threshold", type=float, default=2.5, help="speed flag only, not accuracy threshold")
    args = parser.parse_args()
    if args.speed_threshold <= 0:
        parser.error("--speed-threshold must be positive")
    pred = load_sequence(args.pred)
    gt = load_sequence(args.gt) if args.gt else None
    baseline = load_sequence(args.baseline) if args.baseline else None
    summary, rows, flags = evaluate(pred, gt, baseline, args.speed_threshold)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    save_csv(rows, out / "per_frame.csv")
    save_csv(flags, out / "review_flags.csv")
    plot_timelines(rows, out / "timeline.png", synthetic=pred["synthetic_demo"])
    write_report(summary, out / "REPORT.md")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote report, CSV and plot to {out}")


if __name__ == "__main__":
    main()
