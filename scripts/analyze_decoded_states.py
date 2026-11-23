#!/usr/bin/env python3
"""对已解码的 16 关节 StableHand/Proposal 轨迹进行同帧诊断，不使用 GT。"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def stats(values):
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if not values.size:
        return {'count': 0, 'mean': None, 'median': None, 'p95': None, 'max': None}
    return {
        'count': int(len(values)), 'mean': float(values.mean()),
        'median': float(np.median(values)),
        'p95': float(np.quantile(values, .95)), 'max': float(values.max()),
    }


def analyze(path):
    with np.load(path, allow_pickle=False) as f:
        required = ('pred_joints16', 'proposal_joints16', 'pred_valid', 'proposal_valid', 'timestamp_sec', 'metric_scale_verified')
        for key in required:
            if key not in f.files:
                raise ValueError(f'{path}: 缺少 {key}')
        p = np.asarray(f['pred_joints16'], np.float64)
        b = np.asarray(f['proposal_joints16'], np.float64)
        pv = np.asarray(f['pred_valid'], bool)
        bv = np.asarray(f['proposal_valid'], bool)
        ts = np.asarray(f['timestamp_sec'], np.float64)
        verified = bool(f['metric_scale_verified'].item())
    T = len(p)
    if p.shape != (T, 2, 16, 3) or b.shape != p.shape or pv.shape != (T, 2) or bv.shape != pv.shape:
        raise ValueError('关节格式必须为 [T,2,16,3]，有效标记为 [T,2]')
    if ts.shape != (T,) or T < 2 or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError('时间戳必须同帧、严格递增')
    common = pv & bv & np.isfinite(p).all(axis=(2,3)) & np.isfinite(b).all(axis=(2,3))
    # 这只是两组预测的差异，绝非对 GT 的 MPJPE。
    d = np.linalg.norm(p - b, axis=-1)
    delta16 = d.mean(axis=-1)
    wrist_delta = d[:, :, 0]
    root_rel_p = p - p[:, :, 0:1, :]
    root_rel_b = b - b[:, :, 0:1, :]
    shape_delta = np.linalg.norm(root_rel_p - root_rel_b, axis=-1).mean(axis=-1)
    for arr in (delta16, wrist_delta, shape_delta):
        arr[~common] = np.nan
    wrist_speed_delta = np.full((T, 2), np.nan)
    dt = np.diff(ts)
    for h in range(2):
        ok = common[1:, h] & common[:-1, h]
        p_speed = np.linalg.norm(np.diff(p[:, h, 0, :], axis=0), axis=1) / dt
        b_speed = np.linalg.norm(np.diff(b[:, h, 0, :], axis=0), axis=1) / dt
        wrist_speed_delta[1:, h][ok] = (p_speed - b_speed)[ok]
    summary = {
        'analysis': 'two_model_prediction_disagreement_16joints',
        'source': str(path), 'frames': int(T),
        'coordinate_units': 'UNVERIFIED_RAW_COORDINATES',
        'metric_scale_verified_in_manifest': verified,
        'ground_truth_used': False,
        'timestamp_span_sec': float(ts[-1] - ts[0]),
        'warnings': [
            'This compares StableHand predictions to model input proposals, NOT GT.',
            'Mean joint difference is NOT MPJPE or a measure of accuracy.',
            'No 21-joint extrapolation, GT alignment, metric scaling, camera pose fitting, or threshold tuning.',
            'Large disagreements are review candidates, not confirmed failures.',
            'The source run explicitly did not verify absolute metric scale.' if not verified else 'Only the source manifest reports metric scale verified; no independent verification here.',
        ],
        'hands': {},
    }
    rows = []
    for h, name in enumerate(('left', 'right')):
        finite_idx = np.where(common[:, h])[0]
        order = sorted(finite_idx.tolist(), key=lambda t: -delta16[t, h])
        summary['hands'][name] = {
            'matched_valid_frames': int(common[:, h].sum()),
            'pred_valid_frames': int(pv[:, h].sum()),
            'proposal_valid_frames': int(bv[:, h].sum()),
            'mean_joint_disagreement_raw': stats(delta16[:, h]),
            'wrist_disagreement_raw': stats(wrist_delta[:, h]),
            'root_relative_shape_disagreement_raw': stats(shape_delta[:, h]),
            'pred_minus_proposal_wrist_step_rate_raw_per_sec': stats(wrist_speed_delta[:, h]),
            'largest_disagreement_frame_indices': order[:10],
        }
        for t in range(T):
            rows.append({
                'frame': t, 'hand': name, 'timestamp_sec': float(ts[t]),
                'matched': int(common[t, h]),
                'mean_joint_diff_raw': float(delta16[t, h]) if common[t, h] else '',
                'wrist_diff_raw': float(wrist_delta[t, h]) if common[t, h] else '',
                'root_relative_shape_diff_raw': float(shape_delta[t, h]) if common[t, h] else '',
            })
    return summary, rows


def write(summary, rows, dest):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    dest = Path(dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    with (dest / 'per_frame.csv').open('w', newline='', encoding='utf-8') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    fig, ax = plt.subplots(figsize=(11, 4))
    for hand in ('left', 'right'):
        data = [r for r in rows if r['hand'] == hand]
        x = [r['timestamp_sec'] for r in data]
        y = [r['mean_joint_diff_raw'] if r['mean_joint_diff_raw'] != '' else np.nan for r in data]
        ax.plot(x, y, label=hand)
    ax.set(xlabel='Time since first frame (s)', ylabel='Mean 16-joint disagreement (raw units)',
           title='StableHand vs input proposal: prediction disagreement only')
    ax.legend()
    ax.grid(alpha=.25)
    fig.tight_layout()
    fig.savefig(dest / 'joint_disagreement.png', dpi=140)
    plt.close(fig)
    lines = [
        '# 真实保存结果的初步分析', '',
        '**数据性质：** StableHand 预测与输入 proposal 的对比，不使用 GT，不代表重建精度。',
        f'**片段长度：** {summary["frames"]} 帧，按真实时间戳计算跨越 {summary["timestamp_span_sec"]:.3f} 秒。',
        '**尺度：** 尚未验证米制尺度。下表均为原始坐标单位，不能写成毫米。', '',
        '| 指标 | 左手 | 右手 |', '| --- | ---: | ---: |',
    ]
    lh, rh = summary['hands']['left'], summary['hands']['right']
    for label, key in [
        ('共同有效帧', 'matched_valid_frames'),
        ('平均16关节差异', 'mean_joint_disagreement_raw'),
        ('手腕平均位置差异', 'wrist_disagreement_raw'),
        ('去手腕平移后的姿态差异', 'root_relative_shape_disagreement_raw'),
    ]:
        def fmt(d):
            val = d[key] if key == 'matched_valid_frames' else d[key]['mean']
            return f'{val:.6f}' if isinstance(val, float) else str(val)
        lines.append(f'| {label} | {fmt(lh)} | {fmt(rh)} |')
    lines += ['', '## 建议复核的帧',
              f'- 左手：{lh["largest_disagreement_frame_indices"]}',
              f'- 右手：{rh["largest_disagreement_frame_indices"]}', '',
              '这些只是两组输出差异大的帧。需要结合视频才能判断是正常快速动作、相机问题还是模型错误。',
              '', '## 本次不能得出的结论', '',
              '- 不能证明 StableHand 比 WiLoR 更准或更差。',
              '- 不能报告毫米级 MPJPE、相机漂移或物理速度。',
              '- 不能把原 16 关节结果当作标准 21 关节。',
              '- 还需要有可独立评测的 GT 和已核实的坐标协议，才能计算重建精度。',
    ]
    (dest / 'REPORT.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--decoded', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    summary, rows = analyze(args.decoded)
    write(summary, rows, args.out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f'\n结果目录：{args.out}')


if __name__ == '__main__':
    main()
