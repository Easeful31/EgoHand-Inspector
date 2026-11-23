#!/usr/bin/env python3
"""Compare existing StableHand prediction/proposal state channels without GT.

The program is deliberately conservative: channels 51:54 of each 54D hand
are reported as raw translation state values, NOT verified metric coordinates.
No world frame, physical units, accuracy, or causal interpretation is inferred.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

HAND_LAYOUT = {"left": (51, 54), "right": (105, 108)}


def compare_states(path):
    with np.load(path, allow_pickle=False) as z:
        required = ("pred_world", "proposal")
        for key in required:
            if key not in z.files:
                raise ValueError(f"{path}: missing key {key}")
        pred = np.asarray(z["pred_world"], dtype=np.float64)
        proposal = np.asarray(z["proposal"], dtype=np.float64)
        conf = np.asarray(z["proposal_conf"], dtype=np.float64) if "proposal_conf" in z.files else None

    if pred.ndim != 2 or pred.shape[1] != 108 or pred.shape != proposal.shape:
        raise ValueError(f"Expected matched [T,108] pred_world/proposal, got {pred.shape} and {proposal.shape}")
    if conf is not None and conf.shape != (len(pred), 2):
        raise ValueError(f"Expected proposal_conf shape [T,2], got {conf.shape}")
    if not len(pred):
        raise ValueError("Empty prediction sequence")

    rows = []
    summary = {
        "source": str(path),
        "frames": len(pred),
        "analysis_type": "raw_translation_state_differences_only",
        "ground_truth_used": False,
        "time_axis": "frame_index_only",
        "channels_per_hand": 54,
        "warnings": [
            "Translation channel indices are grounded in output_writer.py, not independently verified as metric coordinates.",
            "Raw translation differences are not MPJPE, drift, physical speed, or reconstruction accuracy.",
            "No timestamp alignment, unit conversion, GT alignment, or MANO decoding is performed.",
            "proposal_conf is reported as recorded; no hard detection threshold is assumed.",
        ],
        "hands": {},
    }
    for hand_id, (hand, (start, end)) in enumerate(HAND_LAYOUT.items()):
        p = pred[:, start:end]
        b = proposal[:, start:end]
        raw_ok = np.isfinite(p).all(axis=1) & np.isfinite(b).all(axis=1)
        delta = np.full(len(pred), np.nan, dtype=np.float64)
        delta[raw_ok] = np.linalg.norm(p[raw_ok] - b[raw_ok], axis=-1)
        for idx in range(len(pred)):
            rows.append({
                "frame": idx,
                "hand": hand,
                "state_delta_norm_raw_units": float(delta[idx]) if raw_ok[idx] else "",
                "proposal_conf_raw": float(conf[idx, hand_id]) if conf is not None and np.isfinite(conf[idx, hand_id]) else "",
                "state_finite": int(raw_ok[idx]),
            })
        finite = delta[np.isfinite(delta)]
        largest = np.argsort(np.nan_to_num(delta, nan=-np.inf))[-min(5, len(finite)):][::-1].tolist() if len(finite) else []
        summary["hands"][hand] = {
            "translation_state_columns_python_slice": [start, end],
            "finite_state_frames": int(raw_ok.sum()),
            "mean_translation_delta_raw_units": float(finite.mean()) if finite.size else None,
            "median_translation_delta_raw_units": float(np.median(finite)) if finite.size else None,
            "p95_translation_delta_raw_units": float(np.quantile(finite, .95)) if finite.size else None,
            "top5_largest_delta_frame_indices": largest,
        }
    return summary, rows


def save_results(summary, rows, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    with (out / "per_frame.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--states", required=True, type=Path, help="stablehand_experimental.npz")
    parser.add_argument("--out", required=True, type=Path, help="Output folder (keep private)")
    args = parser.parse_args()
    summary, rows = compare_states(args.states)
    save_results(summary, rows, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"\nWrote {args.out / 'summary.json'} and {args.out / 'per_frame.csv'}")


if __name__ == "__main__":
    main()
