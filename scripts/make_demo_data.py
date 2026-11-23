#!/usr/bin/env python3
"""Build marked SYNTHETIC input data for end-to-end smoke testing only."""
from pathlib import Path
import numpy as np

rng = np.random.default_rng(37)
T = 120
ts = np.arange(T, dtype=float) / 30
skeleton = np.zeros((2, 21, 3), dtype=float)
for h in range(2):
    sign = -1 if h == 0 else 1
    skeleton[h, 0] = [sign * .18, 0, .5]
    for finger in range(5):
        for section in range(4):
            idx = 1 + finger * 4 + section
            skeleton[h, idx] = skeleton[h, 0] + [sign * (finger - 2) * .025, (section + 1) * .025, -.01 * finger]
true = np.repeat(skeleton[None], T, axis=0)
for t in range(T):
    true[t, :, :, 0] += .08 * np.sin(2 * np.pi * t / 120)
    true[t, :, :, 1] += .04 * np.sin(2 * np.pi * t / 75)
pred = true + rng.normal(0, .004, size=true.shape)
base = true + rng.normal(0, .008, size=true.shape)
# One deliberately broken left-hand segment, one detection gap (SYNTHETIC).
pred[60:65, 0, :, 0] += .30
valid = np.ones((T, 2), dtype=bool)
valid[30:36, 1] = False
pred[~valid] = np.nan
root = Path(__file__).resolve().parents[1] / "demo_data"
root.mkdir(parents=True, exist_ok=True)
np.savez_compressed(root / "pred.npz", joints_world=pred, timestamp_sec=ts, valid=valid, synthetic_demo=True)
np.savez_compressed(root / "baseline.npz", joints_world=base, timestamp_sec=ts, valid=np.ones_like(valid), synthetic_demo=True)
np.savez_compressed(root / "gt.npz", joints_world=true, timestamp_sec=ts, valid=np.ones_like(valid), synthetic_demo=True)
print(f"SYNTHETIC demo data created: {root}")
