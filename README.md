# EgoHand Inspector — first-person 3D hand trajectory diagnostics

**Status:** working evaluation starter kit, **not** a completed research result. In the included demo, **ALL DATA ARE SYNTHETIC**. To make a credible research portfolio, connect predictions from a real, properly licensed RGB-only pipeline, validate coordinate systems, review actual failure cases, and report real measured outcomes.

## Why this project

Targeted at egocentric 3D hand reconstruction, camera/hand trajectory failure analysis, and reproducible benchmark/evaluation tooling. It reports detection coverage, world-space MPJPE, wrist error, translation-only root-relative MPJPE, wrist speed, and a shortlist of potential discontinuities. It compares two pipelines **only on matched frames**. It does not hide worse results, re-fit scale or align predictions to ground truth.

## Quick start (Python 3.9+)

```bash
pip install -r requirements.txt
python scripts/make_demo_data.py
python inspector.py --pred demo_data/pred.npz --baseline demo_data/baseline.npz --gt demo_data/gt.npz --out analysis
python -m unittest discover -s tests -v
```

Outputs: `analysis/summary.json`, `per_frame.csv`, `review_flags.csv`, `timeline.png`, `REPORT.md`.

Optional interactive dashboard:

```bash
pip install -r requirements-dashboard.txt
streamlit run dashboard.py
```

The default dashboard paths point to the synthetic smoke-test input. Replace them with your exported files once available.

## Input format / coordinate contract

Each `.npz` needs:

| Key | Shape | Meaning |
|---|---|---|
| `joints_world` | `(T, 2, 21, 3)` | left, right hands; meters in **one fixed world coordinate system**; joint 0 is wrist |
| `timestamp_sec` | `(T,)` | timestamps in strictly increasing seconds |
| `valid` | `(T, 2)` | optional boolean mask for detected/available hands; all valid if absent |

Optional `synthetic_demo=True` causes the outputs/dashboard to be clearly labeled as synthetic.

`--pred`, `--gt`, and `--baseline` must share **the same timestamps, left/right order, joint index convention, units, world frame, and coordinate handedness**. This script rejects mismatched frame counts/time stamps. It cannot discover incorrect calibration or hand ordering on its own.

### Export adapter: adapt to your real StableHand / WiLoR arrays

Your existing project may save MANO pose parameters, camera-space wrists, or another joint convention rather than direct `joints_world` arrays. Export using the actual pipeline's documented decoders and **known** `T_world_camera` convention. Do not apply an arbitrary similarity transform or estimate scale from GT.

```python
import numpy as np
# Read from YOUR existing inference outputs after decoding hand joints
world_joints = ...  # shape [T,2,21,3] (meters), from real pipeline outputs
seconds = ...       # shape [T], aligned RGB time base
visible = ...       # shape [T,2], true for valid estimates
assert world_joints.shape[1:] == (2,21,3)
np.savez_compressed('real_pred.npz', joints_world=world_joints,
                    timestamp_sec=seconds, valid=visible)
```

Do not directly feed HOT3D's 15D PCA MANO parameters to WiLoR's 45D axis-angle interface; first decode using the respective MANO definitions and reconcile joint conventions. A number that looks like a 3D point may be camera-space, not world-space. Double-check transform direction and units before comparing.

## Honest interpretations

- `MPJPE` here is the mean Euclidean error of 21 matching joints in the **common world frame**, **without fitting**. Without GT this metric is not available.
- `root_relative_mpjpe_mm` subtracts wrist **translation only**; it does **not** align wrist orientation, so it is **not** a PA-MPJPE metric.
- Detection coverage is calculated from available predictions, not an object-detection benchmark. It must not be marketed as precision or recall.
- A large wrist speed may be genuine motion. `suspected_wrist_jump` means review candidate only, **not** a diagnosis.
- Compare `pred_matched_mpjpe_mm` and `baseline_matched_mpjpe_mm`, **not** unmatched averages computed over different detected frames.
- The included synthetic test deliberately introduces a left-hand jump and a right-hand missing segment. Synthetic demo results must NEVER be represented as real evaluation.

## Real portfolio acceptance checklist

- [ ] Export at least two **real** RGB-only examples from your StableHand reproduction with consistent coordinates, timestamps and joint definitions.
- [ ] Show WiLoR baseline and frozen DiT side by side; include a case where DiT is worse if it occurs.
- [ ] Verify MPJPE/coverage using ground truth **only after predictions are saved**, and document the actual evaluation protocol.
- [ ] Inspect at least three real failure windows, explain supporting evidence for each claim, and separate observation from hypothesis.
- [ ] Add a justified intervention (e.g., quality-guided flagging and selective review) and a non-leaky controlled comparison. Do **not** claim improvements until measured.
- [ ] Export a 60–90 second demo video from **real permitted data** and capture a screenshot of the real dashboard.
- [ ] Publish code you own and allowed-to-share aggregates; do not publish private videos, datasets, model weights, or employer-owned code without permission.
- [ ] Include hardware, software versions, reproducible commands, dataset split names, licenses, and any caveats.

## Suggested project evidence package

1. 1–2 page `project-report.pdf` generated only after real measurements.
2. One real demonstration video (linked; not uploaded as a large file if portal size is limited).
3. GitHub repository with runnable evaluation code, tests, and **non-sensitive, reproducible** examples.
4. Clear README with failure cases, measured tables, limitations, and next steps.

## Data + IP caution

This repository is intentionally independent of StableHand/WiLoR source code and models. Public availability of a paper, dataset, or pretrained weight does not imply permission to redistribute associated code, images, device data or videos. Check licenses and organizational authorization before sharing.

## Render an MP4 preview (after loading real exported outputs)

```bash
# Uses only world-space pose data; safe fallback even if you have no RGB video.
python scripts/render_preview.py --pred demo_data/pred.npz --baseline demo_data/baseline.npz --out demo_preview.mp4 --max-frames 90

# Optional: include the SOURCE RGB video as a SEPARATE panel (no reprojection).
# Video must match the pose array 1:1 in frame count/order, otherwise the script rejects it.
python scripts/render_preview.py --pred real_pred.npz --baseline real_baseline.npz \
  --rgb-video aligned_rgb.mp4 --out real_preview.mp4 --max-frames 180
```

The sample preview is prominently labeled `SYNTHETIC TEST — NOT REAL EVIDENCE`. Never upload synthetic clips as though they were reconstruction results.

## Use alongside an existing StableHand server installation

The StableHand reconstruction pipeline and large datasets may remain entirely on a remote server. Clone **this independent inspector repository** alongside them, then export only permitted world-space trajectories into locally ignored `private_data/`. Do not duplicate the source pipeline or push dataset/weight artifacts.

See [SERVER_WORKFLOW_中文.md](SERVER_WORKFLOW_中文.md) for a server-side quick start, coordinate-system contract, and publication checklist. The real StableHand integration is **not yet implemented or validated**.


## Real StableHand state inspection (no GT, no decoding)

When the existing RGB deployment stores `stablehand_experimental.npz` with
`pred_world[T,108]` and `proposal[T,108]`, inspect the two translation-state
channels per hand using:

```bash
python scripts/inspect_stablehand_states.py \
  --states ../stablehand-rgb-deployment/outputs/unseen_video_v12/stablehand_experimental.npz \
  --out private_data/unseen_video_v12_state_audit
```

This produces `summary.json` and `per_frame.csv` under the ignored
`private_data/` directory. It computes **raw vector differences**, not
MPJPE, millimeter errors, reconstruction accuracy, or physical speed.
The two 54D hand slices and translation-channel offsets are supported by
the deployment's `output_writer.py`; physical units, transformations, and
the MANO 16-to-21-joint contract still require verification. No GT, video,
weight, or private data is read or submitted by this script.
