"""Interactive, read-only Streamlit quality review for saved analysis results.

Start after `inspector.py` has generated `analysis/`.
"""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
from inspector import load_sequence

st.set_page_config(page_title="EgoHand Inspector", layout="wide")
st.title("EgoHand Inspector | 3D hand trajectory quality")
st.caption("Inspection tool, not a trained hand-reconstruction model or evidence of improved accuracy.")
folder = Path(st.text_input("Output directory from inspector.py", "analysis"))
pred_path = st.text_input("Prediction NPZ (world coordinates, meters)", "demo_data/pred.npz")
base_path = st.text_input("Baseline NPZ (optional)", "demo_data/baseline.npz")
gt_path = st.text_input("GT NPZ (optional)", "demo_data/gt.npz")
summary_path = folder / "summary.json"
frame_path = folder / "per_frame.csv"
if not summary_path.is_file() or not frame_path.is_file():
    st.info("Generate output first: python inspector.py --pred demo_data/pred.npz --baseline demo_data/baseline.npz --gt demo_data/gt.npz --out analysis")
    st.stop()
summary = json.loads(summary_path.read_text(encoding="utf-8"))
if summary.get("data_origin") == "SYNTHETIC_TEST_DATA":
    st.error("SYNTHETIC TEST DATA ONLY — these plots are not experimental results")
data = pd.read_csv(frame_path)
left, right = st.columns(2)
for col, hand in [(left, "left"), (right, "right")]:
    with col:
        st.subheader(hand.title())
        st.json(summary["hands"][hand])
hand = st.selectbox("Hand to inspect", ["left", "right"])
r = data[data.hand == hand]
st.line_chart(r.set_index("timestamp_sec")[[c for c in ["mpjpe_mm", "baseline_mpjpe_mm", "wrist_speed_mps"] if c in r.columns]])
flags = r[r.flag.notna() & (r.flag != "")]
st.write("Review candidates (not automatically confirmed failure cases)")
st.dataframe(flags, use_container_width=True, hide_index=True)
try:
    pred = load_sequence(pred_path)
    baseline = load_sequence(base_path) if base_path and Path(base_path).is_file() else None
    gt = load_sequence(gt_path) if gt_path and Path(gt_path).is_file() else None
except Exception as exc:
    st.error(f"Unable to load pose arrays: {exc}")
    st.stop()
frame = st.slider("Frame", 0, len(pred["ts"]) - 1, 0)
hidx = 0 if hand == "left" else 1
if not pred["valid"][frame, hidx]:
    st.warning("No valid prediction on this frame")
else:
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
    fig = plt.figure(figsize=(7, 5))
    ax = fig.add_subplot(111, projection="3d")
    datasets = [("prediction", pred, "tab:blue")]
    if baseline is not None:
        datasets.append(("baseline", baseline, "tab:orange"))
    if gt is not None:
        datasets.append(("GT (evaluation only)", gt, "tab:green"))
    for label, seq, color in datasets:
        if not seq["valid"][frame, hidx]:
            continue
        pts = seq["joints"][frame, hidx]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], label=label, s=12, color=color)
        for finger in range(5):
            indices = [0] + list(range(1 + 4 * finger, 5 + 4 * finger))
            ax.plot(pts[indices, 0], pts[indices, 1], pts[indices, 2], color=color, alpha=.7)
    ax.set(xlabel="world X (m)", ylabel="world Y (m)", zlabel="world Z (m)", title=f"Frame {frame} | {hand}")
    ax.legend(loc="upper right")
    st.pyplot(fig)
