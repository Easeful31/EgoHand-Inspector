#!/usr/bin/env python3
"""Render honest side-by-side world-space skeleton previews; no RGB reprojection.

Optional RGB input MUST be frame-aligned to the supplied pose sequence.
Never use a synthetic preview as research evidence.
"""
import argparse
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from inspector import load_sequence, assert_same_timeline  # noqa: E402

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter


def video_frames(path, n):
    if path is None:
        return None
    try:
        import cv2
    except ImportError as exc:
        raise RuntimeError('Optional RGB preview requires opencv-python') from exc
    cap = cv2.VideoCapture(path)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
    cap.release()
    if len(frames) != n:
        raise ValueError(f'RGB video has {len(frames)} decoded frames but pose has {n}: explicitly resample/synchronize first')
    return frames


def render(pred, output, baseline=None, rgb=None, fps=15, max_frames=180):
    if baseline is not None:
        assert_same_timeline(pred, baseline, 'Baseline')
    n = min(len(pred['ts']), max_frames)
    images = video_frames(rgb, len(pred['ts']))
    # Use fixed bounds from prediction and baseline so changes are not obscured by camera auto-scaling.
    samples = [pred['joints'][:n]]
    if baseline is not None:
        samples.append(baseline['joints'][:n])
    finite = np.concatenate([x.reshape(-1, 3) for x in samples], axis=0)
    finite = finite[np.isfinite(finite).all(axis=1)]
    if len(finite) == 0:
        raise ValueError('No finite hand joints for preview')
    center = (np.min(finite, axis=0) + np.max(finite, axis=0)) / 2
    width = max(float(np.max(np.ptp(finite, axis=0))), 0.2) * 1.2
    sides = 3 if images is not None else 2
    fig = plt.figure(figsize=(13 if images is not None else 10, 4.9))
    fig.patch.set_facecolor('white')
    rgb_ax = fig.add_subplot(1, sides, 1) if images is not None else None
    if rgb_ax is not None:
        rgb_artist = rgb_ax.imshow(images[0])
        rgb_ax.set_title('Source RGB (NOT projected)')
        rgb_ax.axis('off')
    axes = []
    for h, hand in enumerate(('left', 'right')):
        pos = (h + 2) if rgb_ax is not None else (h + 1)
        ax = fig.add_subplot(1, sides, pos, projection='3d')
        ax.set(xlabel='X (m)', ylabel='Y (m)', zlabel='Z (m)', title=hand)
        ax.set_xlim(center[0]-width/2, center[0]+width/2)
        ax.set_ylim(center[1]-width/2, center[1]+width/2)
        ax.set_zlim(center[2]-width/2, center[2]+width/2)
        axes.append(ax)
    synthetic = pred['synthetic_demo']
    title = fig.suptitle('SYNTHETIC TEST — NOT REAL EVIDENCE' if synthetic else 'EgoHand: world-space trajectory inspection',
                         color='crimson' if synthetic else 'black', fontsize=13)

    def update(i):
        if rgb_ax is not None:
            rgb_artist.set_data(images[i])
        for h, ax in enumerate(axes):
            # Old 3D line artists removed per frame; small n preferred for this preview script.
            for artist in list(ax.lines) + list(ax.collections):
                artist.remove()
            for seq, color, name in [(baseline, 'tab:orange', 'baseline'), (pred, 'tab:blue', 'prediction')]:
                if seq is None or not seq['valid'][i, h]:
                    continue
                pts = seq['joints'][i, h]
                ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], color=color, s=8, label=name)
                for finger in range(5):
                    inds = [0] + list(range(1 + 4*finger, 5 + 4*finger))
                    ax.plot(pts[inds, 0], pts[inds, 1], pts[inds, 2], color=color, lw=1.6, alpha=.85)
            ax.set_title(f"{('left','right')[h]} | {pred['ts'][i]:.2f}s", fontsize=10)
        return []

    ani = FuncAnimation(fig, update, frames=n, interval=1000/fps, blit=False)
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    ani.save(output, writer=FFMpegWriter(fps=fps, bitrate=1250), dpi=95)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--pred', required=True)
    p.add_argument('--baseline')
    p.add_argument('--rgb-video', help='optional source video, must have exactly T decoded frames')
    p.add_argument('--out', required=True)
    p.add_argument('--fps', type=int, default=15)
    p.add_argument('--max-frames', type=int, default=180)
    args = p.parse_args()
    pred = load_sequence(args.pred)
    baseline = load_sequence(args.baseline) if args.baseline else None
    render(pred, args.out, baseline=baseline, rgb=args.rgb_video, fps=args.fps, max_frames=args.max_frames)
    print('Wrote:', args.out)

if __name__ == '__main__':
    main()
