#!/usr/bin/env python3
"""一条命令完成 StableHand 既有结果的只读审计、16 关节解码和诊断。"""
import argparse
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd):
    print('\n>>> ' + ' '.join(map(str, cmd)), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--server-root', type=Path, default=Path('/home/qian/chenyuwen'))
    p.add_argument('--core-python', type=Path, default=Path('/home/qian/miniforge3/envs/stablehand-core/bin/python'))
    p.add_argument('--skip-tests', action='store_true')
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    deploy = a.server_root / 'stablehand-rgb-deployment'
    inputs = deploy / 'outputs' / 'unseen_video_v12'
    out = repo / 'private_data' / 'unseen_video_v12_full_pipeline'
    if not deploy.is_dir():
        p.error(f'找不到 StableHand 部署目录：{deploy}')
    if not a.core_python.is_file():
        p.error(f'找不到 StableHand 原推理环境的 Python：{a.core_python}')
    if not a.skip_tests:
        run([sys.executable, '-m', 'unittest', 'discover', '-s', 'tests', '-v'], repo)
    run([sys.executable, 'scripts/inspect_stablehand_states.py',
         '--states', inputs / 'stablehand_experimental.npz', '--out', out / 'state'], repo)
    run([sys.executable, 'scripts/inspect_stablehand_joints16.py',
         '--hands', inputs / 'hands_world.npz', '--frontend', inputs / 'wilor_frontend.npz',
         '--manifest', inputs / 'run_manifest.json', '--out', out / 'saved_joints16'], repo)
    try:
        run([a.core_python, 'scripts/decode_saved_states.py', '--deploy', deploy,
             '--out', out / 'decoded_16joints.npz'], repo)
    except subprocess.CalledProcessError:
        print('\nMANO 解码失败：前两项初步统计已保存在私有目录；请查看终端 traceback。')
        print('通常是原 StableHand 环境缺少依赖、官方 MANO 文件路径不同或解码接口有变化。')
        raise
    run([sys.executable, 'scripts/analyze_decoded_states.py',
         '--decoded', out / 'decoded_16joints.npz', '--out', out / 'comparison'], repo)
    print('\n完成：', out / 'comparison' / 'REPORT.md')
    print('注：未使用 GT；未验证米制尺度；这些数值不是 MPJPE。')


if __name__ == '__main__':
    main()
