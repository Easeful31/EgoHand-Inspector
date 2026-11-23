#!/usr/bin/env python3
"""检查已保存的 16 关节手部轨迹；不解码 MANO，不使用 GT，不修改模型输出。

这里的坐标尺度尚未经过米制验证，因此所有空间差值保留原始坐标单位。
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HANDS = ("left", "right")


def _stats(values):
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    if not v.size:
        return {"count": 0, "mean": None, "median": None, "p95": None, "max": None}
    return {
        "count": int(v.size),
        "mean": float(np.mean(v)),
        "median": float(np.median(v)),
        "p95": float(np.quantile(v, .95)),
        "max": float(np.max(v)),
    }


def inspect(hands_file, frontend_file, manifest_file=None):
    with np.load(hands_file, allow_pickle=False) as f:
        required = ("joints", "valid_fk", "wilor_conf")
        for key in required:
            if key not in f.files:
                raise ValueError(f"{hands_file}: missing {key}")
        joints = np.asarray(f["joints"], np.float64)
        valid_fk = np.asarray(f["valid_fk"], bool)
        confidence = np.asarray(f["wilor_conf"], np.float64)

    with np.load(frontend_file, allow_pickle=False) as f:
        if "timestamps_ms" not in f.files:
            raise ValueError(f"{frontend_file}: missing timestamps_ms")
        timestamps = np.asarray(f["timestamps_ms"], np.float64) * .001
        fps = float(np.asarray(f["fps"]).item()) if "fps" in f.files else None

    if joints.ndim != 4 or joints.shape[1:] != (2, 16, 3):
        raise ValueError(f"Expected joints shape [T,2,16,3], got {joints.shape}")
    T = joints.shape[0]
    if valid_fk.shape != (T, 2) or confidence.shape != (T, 2):
        raise ValueError("valid_fk and wilor_conf must be [T,2]")
    if timestamps.shape != (T,) or not np.isfinite(timestamps).all():
        raise ValueError("timestamps_ms must be finite and match joint frame count")
    if T < 2 or not np.all(np.diff(timestamps) > 0):
        raise ValueError("At least 2 strictly increasing timestamps required")

    meta = {}
    if manifest_file is not None:
        with Path(manifest_file).open(encoding="utf-8") as f:
            meta = json.load(f)
        if not isinstance(meta, dict):
            raise ValueError("Manifest must contain a JSON object")

    finite = np.isfinite(joints).all(axis=(2, 3))
    usable = valid_fk & finite
    wrist = joints[:, :, 0, :]
    dt = np.diff(timestamps)
    steps = np.full((T, 2), np.nan, np.float64)
    rates = np.full((T, 2), np.nan, np.float64)
    paired = usable[1:] & usable[:-1]
    raw_delta = np.linalg.norm(wrist[1:] - wrist[:-1], axis=-1)
    steps[1:][paired] = raw_delta[paired]
    rates[1:][paired] = (raw_delta / dt[:, None])[paired]

    summary = {
        "analysis": "saved_16_joint_trajectory_diagnostics",
        "source_hands": str(hands_file),
        "source_timestamps": str(frontend_file),
        "frames": T,
        "joint_count": 16,
        "frame_time_span_sec": float(timestamps[-1] - timestamps[0]),
        "frame_interval_sec": _stats(dt),
        "fps_reported_by_frontend": fps,
        "metric_scale_verified_in_manifest": meta.get("metric_scale_verified", None),
        "gt_used_in_manifest": meta.get("gt_used", None),
        "coordinate_units": "UNVERIFIED_RAW_COORDINATES",
        "caveats": [
            "This is a geometric consistency check, not a 21-joint MPJPE evaluation.",
            "valid_fk means that FK output was recorded as valid; it does not prove hand detection accuracy.",
            "The original coordinate scale is not assumed to be meters; no millimeter or m/s claims are made.",
            "Large frame-to-frame changes can be real motion, tracking failure or coordinate drift; manual review required.",
            "No GT, MANO decoding, alignment, re-fitting, or threshold tuning is performed.",
        ],
        "hands": {},
    }

    rows = []
    for h, name in enumerate(HANDS):
        ranked = np.where(np.isfinite(rates[:, h]))[0]
        ranked = sorted(ranked.tolist(), key=lambda t: -rates[t, h])
        summary["hands"][name] = {
            "fk_valid_frames": int(valid_fk[:, h].sum()),
            "finite_joint_frames": int(finite[:, h].sum()),
            "usable_joint_frames": int(usable[:, h].sum()),
            "usable_fraction": float(usable[:, h].mean()),
            "positive_wilor_conf_frames": int(np.count_nonzero(np.isfinite(confidence[:, h]) & (confidence[:, h] > 0))),
            "raw_wrist_step_distance": _stats(steps[:, h]),
            "raw_wrist_step_rate_per_second": _stats(rates[:, h]),
            "largest_rate_frame_indices": ranked[:5],
        }
        for t in range(T):
            rows.append({
                "frame": t,
                "hand": name,
                "timestamp_sec": float(timestamps[t]),
                "delta_time_sec": float(dt[t - 1]) if t else "",
                "fk_valid": int(valid_fk[t, h]),
                "joints_finite": int(finite[t, h]),
                "usable": int(usable[t, h]),
                "wilor_conf_raw": float(confidence[t, h]) if np.isfinite(confidence[t, h]) else "",
                "wrist_step_raw_units": float(steps[t, h]) if np.isfinite(steps[t, h]) else "",
                "wrist_rate_raw_units_per_sec": float(rates[t, h]) if np.isfinite(rates[t, h]) else "",
            })
    return summary, rows


def save(summary, rows, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    with (folder / "per_frame.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hands", required=True, type=Path)
    p.add_argument("--frontend", required=True, type=Path)
    p.add_argument("--manifest", type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    summary, rows = inspect(a.hands, a.frontend, a.manifest)
    save(summary, rows, a.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\n已写入 {a.out / 'summary.json'} 和 {a.out / 'per_frame.csv'}")


if __name__ == "__main__":
    main()
