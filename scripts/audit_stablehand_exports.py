#!/usr/bin/env python3
"""Read-only structural audit for StableHand RGB outputs.

Reports shapes, metadata keys, and relevant source-code lines. Does not decode
poses, calculate errors, use GT, or change files.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np

OUTPUTS = (
    "unseen_video_v12/hands_world.npz",
    "unseen_video_v12/baseline_world.npz",
    "unseen_video_v12/stablehand_experimental.npz",
    "unseen_video_v12/wilor_prediction.npz",
    "unseen_video_v12/wilor_baseline.npz",
    "egodex_add_remove_lid_v1/hands_world.npz",
    "rgb_full_integration_v2/baseline_world.npz",
)
METADATA = (
    "unseen_video_v12/run_manifest.json",
    "unseen_video_v12/input_metadata.json",
    "unseen_video_v12/input_video_info.json",
    "unseen_video_v12/metrics.json",
)
SOURCES = (
    "contracts.py", "rgb_contracts.py", "rgb_system.py",
    "rgb_new_video.py", "rgb_frontend.py", "inference_core.py",
    "output_writer.py", "rgb_compat.py",
)
CODE_MATCH = re.compile(
    r"pred_world|proposal_cam|valid_fk|hands_world|"
    r"(?:mano|pose).{0,22}(?:joint|decode|rot|axis)|"
    r"(?:joint|decode|rot|axis).{0,22}(?:mano|pose)|"
    r"(?:\b54\b|\b108\b)|timestamp", re.IGNORECASE
)


def audit_npz(fp):
    if not fp.is_file():
        print(f"NOT FOUND: {fp}")
        return
    print(f"\nFILE {fp}")
    try:
        with np.load(fp, allow_pickle=False) as data:
            for name in data.files:
                try:
                    arr = data[name]
                    print(f"  {name}: shape={arr.shape}, dtype={arr.dtype}")
                except (OSError, ValueError, KeyError) as exc:
                    print(f"  {name}: error={type(exc).__name__}")
    except (OSError, ValueError) as exc:
        print(f"  ERROR {type(exc).__name__}: {exc}")


def audit_json(fp):
    if not fp.is_file():
        return
    print(f"\nJSON {fp}")
    try:
        with fp.open(encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, dict):
            print("  top-level keys:", ", ".join(sorted(map(str, obj.keys()))[:80]))
            for key in ("camera", "hand", "coordinate", "world", "timestamp", "prediction", "pipeline", "model", "units"):
                for k, value in obj.items():
                    if key in str(k).lower() and isinstance(value, dict):
                        print(f"  {k} subkeys: {', '.join(sorted(map(str, value.keys()))[:25])}")
        else:
            print(f"  root type: {type(obj).__name__}")
    except (OSError, ValueError) as exc:
        print(f"  ERROR {type(exc).__name__}: {exc}")


def audit_source(fp, limit=12):
    if not fp.is_file():
        return
    try:
        lines = fp.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return
    hits = [(idx + 1, line.strip()) for idx, line in enumerate(lines) if CODE_MATCH.search(line)]
    if not hits:
        return
    print(f"\nSOURCE {fp} ({len(hits)} relevant matches; first {limit})")
    for n, line in hits[:limit]:
        print(f"  L{n}: {line[:180]}")
    if len(hits) > limit:
        print(f"  ... {len(hits) - limit} additional matches")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True, help="StableHand RGB deployment directory")
    parser.add_argument("--source-limit", type=int, default=12, help="max matches per source file")
    args = parser.parse_args()
    root = args.root.expanduser().resolve()
    if not root.is_dir() or args.source_limit < 1:
        parser.error("--root must be a directory and --source-limit >= 1")
    print("READ-ONLY AUDIT; NO POSE DECODE, GT ACCESS, OR WRITES")
    for rel in OUTPUTS:
        audit_npz(root / "outputs" / rel)
    for rel in METADATA:
        audit_json(root / "outputs" / rel)
    for rel in SOURCES:
        audit_source(root / rel, limit=args.source_limit)
    print("\nAudit finished. Review source lines for confidential text before sharing.")


if __name__ == "__main__":
    main()
