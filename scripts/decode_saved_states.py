#!/usr/bin/env python3
"""按原部署工程的官方 MANO FK 代码，解码两组已保存的 108 维状态。

不导入 GT，不训练模型，不补齐未知的 21 个关节，不做绝对尺度估计。
建议在原 StableHand 推理 Conda 环境内执行。
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np


def validate_inputs(states, frontend):
    with np.load(states, allow_pickle=False) as f:
        for name in ('pred_world', 'proposal', 'proposal_conf'):
            if name not in f.files:
                raise ValueError(f'{states} 缺少 {name}')
        pred = np.asarray(f['pred_world'], dtype=np.float32)
        proposal = np.asarray(f['proposal'], dtype=np.float32)
        conf = np.asarray(f['proposal_conf'], dtype=np.float32)
    with np.load(frontend, allow_pickle=False) as f:
        for name in ('betas', 'timestamps_ms'):
            if name not in f.files:
                raise ValueError(f'{frontend} 缺少 {name}')
        betas = np.asarray(f['betas'], dtype=np.float32)
        times = np.asarray(f['timestamps_ms'], dtype=np.float64)
    if pred.ndim != 2 or pred.shape[1] != 108 or proposal.shape != pred.shape:
        raise ValueError(f'预测和提案必须同为 [T,108]：{pred.shape}, {proposal.shape}')
    t = len(pred)
    if conf.shape != (t, 2) or betas.shape != (20,) or times.shape != (t,):
        raise ValueError(f'维度不符：confidence={conf.shape}, betas={betas.shape}, timestamps={times.shape}')
    if t < 2 or not np.all(np.isfinite(times)) or not np.all(np.diff(times) > 0):
        raise ValueError('真实时间戳必须有限且严格递增，不能以固定 30fps 替代')
    if not np.all(np.isfinite(betas)):
        raise ValueError('MANO betas 包含非有限数值')
    return pred, proposal, conf, betas, times


def decode_states(states, confidences, betas, layers, fk_frame):
    """逐帧复用 rgb_system.export_motion 中的 fk_frame 调用方式。"""
    frames = states.shape[0]
    joints = np.full((frames, 2, 16, 3), np.nan, dtype=np.float32)
    valid = np.zeros((frames, 2), dtype=np.bool_)
    for side, layer in enumerate(layers):
        beta = betas[side * 10:(side + 1) * 10]
        for frame in range(frames):
            state = states[frame, side * 54:(side + 1) * 54]
            if not (np.isfinite(confidences[frame, side]) and confidences[frame, side] > 0):
                continue
            if not np.all(np.isfinite(state)) or np.linalg.norm(state[:6]) < 1e-6:
                continue
            try:
                _, pts, _, _ = fk_frame(state, beta, layer, rot_column=True)
            except Exception as exc:
                raise RuntimeError(f'MANO 解码失败：frame={frame}, side={side}') from exc
            pts = np.asarray(pts, dtype=np.float32)
            if pts.ndim != 2 or pts.shape[0] < 16 or pts.shape[1] != 3:
                raise ValueError(f'fk_frame 返回未知关节格式：{pts.shape}')
            if not np.isfinite(pts[:16]).all():
                continue
            joints[frame, side] = pts[:16]
            valid[frame, side] = True
    return joints, valid


def decode(deploy, out, clip='unseen_video_v12'):
    deploy = Path(deploy).expanduser().resolve()
    if not (deploy / 'rgb_system.py').is_file():
        raise FileNotFoundError(f'无法定位原推理项目：{deploy}/rgb_system.py')
    if clip in ('.', '..') or not re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}', clip):
        raise ValueError('clip 只能是 outputs 下的单层目录名')
    run = deploy / 'outputs' / clip
    states_path = run / 'stablehand_experimental.npz'
    frontend_path = run / 'wilor_frontend.npz'
    manifest_path = run / 'run_manifest.json'
    pred, proposal, conf, betas, times = validate_inputs(states_path, frontend_path)
    if not manifest_path.is_file():
        raise FileNotFoundError(f'缺少尺度协议文件：{manifest_path}')
    with manifest_path.open(encoding='utf-8') as f:
        manifest = json.load(f)
    if not isinstance(manifest, dict):
        raise ValueError('run_manifest.json 不是 JSON object')

    # 与原 rgb_system.export_motion 保持一致，而非另写 MANO/旋转变换。
    sys.path.insert(0, str(deploy))
    import rgb_system  # pylint: disable=import-outside-toplevel
    rgb_system._paths()
    from official_mano import create_mano_layers, fk_frame  # pylint: disable=import-outside-toplevel
    left, right, _ = create_mano_layers()
    layers = (left, right)

    predicted_joints, pred_valid = decode_states(pred, conf, betas, layers, fk_frame)
    proposal_joints, proposal_valid = decode_states(proposal, conf, betas, layers, fk_frame)

    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out,
        pred_joints16=predicted_joints,
        proposal_joints16=proposal_joints,
        pred_valid=pred_valid,
        proposal_valid=proposal_valid,
        proposal_conf=conf,
        timestamp_sec=(times - times[0]) / 1000.0,
        timestamp_origin_ms=np.array(times[0], dtype=np.float64),
        metric_scale_verified=np.array(manifest.get('metric_scale_verified', False), dtype=np.bool_),
        gt_used_in_original_run=np.array(manifest.get('gt_used', False), dtype=np.bool_),
    )
    info = {
        'file': str(out), 'clip': clip, 'frames': int(len(pred)),
        'pred_valid_per_hand': pred_valid.sum(axis=0).tolist(),
        'proposal_valid_per_hand': proposal_valid.sum(axis=0).tolist(),
        'metric_scale_verified': bool(manifest.get('metric_scale_verified', False)),
        'original_run_gt_used': bool(manifest.get('gt_used', False)),
        'decoder': 'rgb_system._paths + official_mano.create_mano_layers/fk_frame(rot_column=True)',
        'shape_parameters': 'wilor_frontend.betas[20] split into 10 per hand',
        'coordinate_units': 'UNVERIFIED; DO NOT CONVERT TO MILLIMETERS',
    }
    print(json.dumps(info, ensure_ascii=False, indent=2))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deploy', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--clip', default='unseen_video_v12', help='outputs 下的片段目录名')
    args = parser.parse_args()
    decode(args.deploy, args.out, clip=args.clip)


if __name__ == '__main__':
    main()
