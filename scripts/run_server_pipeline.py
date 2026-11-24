#!/usr/bin/env python3
"""一条命令对已保存的 StableHand 输出执行只读检查、MANO 解码和对比分析。

不修改原 StableHand 项目，不重新推理，不访问 GT。
"""
import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path


def run(cmd, cwd):
    print("\n>>> " + " ".join(map(str, cmd)), flush=True)
    subprocess.run([str(x) for x in cmd], cwd=cwd, check=True)


def discover_pythons(server_root):
    """通过当前进程、Conda 注册环境及常见位置寻找解释器，不假定环境名称。"""
    candidates = []
    seen = set()

    def add(p):
        if not p:
            return
        path = Path(p).expanduser().absolute()
        if str(path) not in seen and path.is_file():
            seen.add(str(path))
            candidates.append(path)

    # 优先检测用户原有环境；之后查注册的其他 Conda 环境。
    conda = shutil.which("conda")
    if conda:
        try:
            result = subprocess.run([conda, "env", "list", "--json"], capture_output=True,
                                    text=True, timeout=15, check=True)
            envs = json.loads(result.stdout).get("envs", [])
            envs.sort(key=lambda p: (0 if "stablehand" in str(p).lower() else
                                    1 if "wilor" in str(p).lower() else 2, str(p)))
            for env in envs:
                add(Path(env) / "bin" / "python")
        except (subprocess.TimeoutExpired, subprocess.CalledProcessError,
                ValueError, OSError):
            pass
    for base in (Path.home() / "miniforge3", Path.home() / "miniconda3",
                 Path.home() / "anaconda3", Path("/opt/conda"),
                 server_root / "miniforge3"):
        envroot = base / "envs"
        if envroot.is_dir():
            try:
                matches = sorted(envroot.glob("*/bin/python"),
                                 key=lambda p: (0 if "stablehand" in str(p).lower() else
                                                1 if "wilor" in str(p).lower() else 2, str(p)))
                for path in matches:
                    add(path)
            except OSError:
                pass
    for project in ("stablehand-repro", "stablehand-rgb-deployment",
                    "stablehand-official-enhanced"):
        for dirname in (".venv", "venv"):
            add(server_root / project / dirname / "bin" / "python")
    add(sys.executable)
    return candidates


def probe_python(python, deploy):
    """核验当前解释器能够导入原部署使用的 MANO 解码器。"""
    script = ("import sys\n"
              "sys.path.insert(0, sys.argv[1])\n"
              "import numpy\n"
              "import rgb_system\n"
              "rgb_system._paths()\n"
              "from official_mano import create_mano_layers, fk_frame\n"
              "print('MANO_IMPORT_OK')\n")
    try:
        result = subprocess.run([str(python), "-c", script, str(deploy)],
                                capture_output=True, text=True, timeout=25)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return False, type(exc).__name__
    if result.returncode == 0 and "MANO_IMPORT_OK" in result.stdout:
        return True, ""
    details = result.stderr.strip().splitlines()
    return False, (details[-1] if details else f"exit code {result.returncode}")[:250]


def select_python(explicit, server_root, deploy):
    if explicit is not None:
        if not explicit.is_file():
            return None, [f"指定的 Python 不存在: {explicit}"]
        candidates = [explicit]
    else:
        candidates = discover_pythons(server_root)
    failures = []
    for candidate in candidates:
        ok, reason = probe_python(candidate, deploy)
        if ok:
            return candidate, failures
        failures.append(f"{candidate}: {reason}")
    return None, failures


def save_status(out, stage, info, failures=None):
    out.mkdir(parents=True, exist_ok=True)
    payload = {"stage": stage, "message": info, "environment_checks": failures or [],
               "original_model_modified": False, "ground_truth_used": False}
    (out / "RUN_STATUS.json").write_text(json.dumps(payload, indent=2, ensure_ascii=False),
                                         encoding="utf-8")
    lines = ["# EgoHand Inspector 运行状态", "", f"**阶段：** {stage}",
             f"**说明：** {info}", "",
             "前两项初步统计不依赖原 StableHand 的推理环境；",
             "若 MANO 解码无法运行，不能生成完整的 16 关节预测对比报告。", "",
             "## 环境检测结果"]
    lines += ["- " + x for x in (failures or ["未发现异常"])]
    (out / "RUN_STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-root", type=Path, default=None,
                   help="部署工程与本仓库所在的父目录；默认自动使用仓库父目录")
    p.add_argument("--core-python", type=Path, default=None,
                   help="可选：指定能导入原 official_mano 的 Python；默认自动查找")
    p.add_argument("--skip-tests", action="store_true")
    p.add_argument("--skip-video", action="store_true", help="跳过 MP4 编码，仍输出候选帧 PNG")
    p.add_argument("--rgb-video", type=Path, help="自有且已逐帧对齐的 RGB 文件，可选")
    p.add_argument("--clip", default="unseen_video_v12", help="StableHand outputs 下的片段目录名")
    a = p.parse_args()
    repo = Path(__file__).resolve().parents[1]
    server_root = (a.server_root if a.server_root is not None else repo.parent).expanduser().resolve()
    deploy = server_root / "stablehand-rgb-deployment"
    import re
    if a.clip in (".", "..") or not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", a.clip):
        p.error("--clip 必须是 outputs 下的单层目录名")
    inputs = deploy / "outputs" / a.clip
    out = repo / "private_data" / (a.clip + "_full_pipeline")

    if not deploy.is_dir():
        p.error(f"找不到 StableHand 部署目录：{deploy}")
    if not inputs.is_dir():
        p.error(f"找不到片段目录：{inputs}")
    if not a.skip_tests:
        run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"], repo)

    # 先完成与 MANO 环境无关的两项真实输出分析；缺少原环境也不会白跑。
    run([sys.executable, "scripts/inspect_stablehand_states.py",
         "--states", inputs / "stablehand_experimental.npz", "--out", out / "state"], repo)
    run([sys.executable, "scripts/inspect_stablehand_joints16.py",
         "--hands", inputs / "hands_world.npz", "--frontend", inputs / "wilor_frontend.npz",
         "--manifest", inputs / "run_manifest.json", "--out", out / "saved_joints16"], repo)

    print("\n正在查找能够导入原 MANO 解码器的 Python 环境...", flush=True)
    core, failures = select_python(a.core_python, server_root, deploy)
    if core is None:
        reason = ("已完成原始状态和已存 16 关节轨迹检查，但服务器上没有找到"
                  "可正常导入 original official_mano 的 Python 环境。"
                  "没有执行解码或生成虚假的比较结果。"
                  "可以查看 RUN_STATUS.md 中的候选环境及错误。")
        save_status(out, "PARTIAL_ENVIRONMENT_NOT_FOUND", reason, failures)
        print("\n" + reason, flush=True)
        print("状态报告：", out / "RUN_STATUS.md", flush=True)
        return 2

    print(f"MANO 解码环境：{core}", flush=True)
    try:
        run([core, "scripts/decode_saved_states.py", "--deploy", deploy,
             "--clip", a.clip, "--out", out / "decoded_16joints.npz"], repo)
    except subprocess.CalledProcessError as exc:
        reason = (f"MANO 环境导入检查通过，但实际解码失败（退出码 {exc.returncode}）。"
                  "原始状态和已保存 16 关节的分析结果仍然可用；"
                  "请检查终端 traceback 和原 MANO 权重/配置文件。")
        save_status(out, "PARTIAL_MANO_DECODE_FAILED", reason, failures)
        print("\n状态报告：", out / "RUN_STATUS.md", flush=True)
        return 3

    run([sys.executable, "scripts/analyze_decoded_states.py",
         "--decoded", out / "decoded_16joints.npz", "--out", out / "comparison"], repo)
    run([sys.executable, "scripts/diagnose_real_offsets.py",
         "--decoded", out / "decoded_16joints.npz",
         "--saved-hands", inputs / "hands_world.npz",
         "--out", out / "offset_diagnostics"], repo)
    case_cmd = [sys.executable, "scripts/build_case_study.py",
                "--decoded", out / "decoded_16joints.npz",
                "--inputs", inputs,
                "--out", out / "case_study"]
    if a.skip_video:
        case_cmd.append("--skip-video")
    if a.rgb_video:
        case_cmd += ["--rgb-video", a.rgb_video]
    try:
        run(case_cmd, repo)
    except subprocess.CalledProcessError as exc:
        save_status(out, "PARTIAL_VISUALIZATION_FAILED",
                    f"16关节对比和偏移报告已完成；案例视频或图表阶段失败（{exc.returncode}）。")
        return 4
    save_status(out, "COMPLETED", "16关节对比、偏移诊断、复核候选帧和预览均已处理；不代表重建精度。")
    print("\n原始预测差异报告：", out / "comparison" / "REPORT.md", flush=True)
    print("偏移诊断报告：", out / "offset_diagnostics" / "REPORT.md", flush=True)
    print("候选复核报告：", out / "case_study" / "CASE_STUDY.md", flush=True)
    print("注：未使用 GT；未验证米制尺度；这些数值不是 MPJPE。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
