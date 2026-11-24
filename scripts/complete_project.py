#!/usr/bin/env python3
"""批量处理服务器上结构完整的真实 StableHand 已保存输出。

自动发现片段，调用已有解码与诊断流程，汇总结果和未处理原因。
不训练、不重推理、不使用GT，不自动对外发布任何真实数据。
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

REQUIRED = ("stablehand_experimental.npz", "wilor_frontend.npz",
            "hands_world.npz", "run_manifest.json")


def discover(outputs_root):
    found, skipped = [], []
    if not outputs_root.is_dir():
        return found, [(str(outputs_root), "输出目录不存在")]
    for folder in sorted(outputs_root.iterdir()):
        if not folder.is_dir():
            continue
        missing = [x for x in REQUIRED if not (folder / x).is_file()]
        if missing:
            if any((folder / x).is_file() for x in REQUIRED):
                skipped.append((folder.name, "缺少 " + ", ".join(missing)))
            continue
        try:
            manifest = json.loads((folder / "run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            skipped.append((folder.name, "实验记录无法读取"))
            continue
        if not isinstance(manifest, dict):
            skipped.append((folder.name, "实验记录格式不是字典"))
            continue
        if manifest.get("gt_used") is True:
            skipped.append((folder.name, "原运行记录标记使用过GT；暂不纳入无GT诊断"))
            continue
        found.append(folder.name)
    return found, skipped


def result_record(clip, repo, exitcode):
    folder = repo / "private_data" / (clip + "_full_pipeline")
    status_path = folder / "RUN_STATUS.json"
    report_path = folder / "comparison" / "summary.json"
    row = {"clip": clip, "return_code": exitcode, "status": "FAILED",
           "frames": None, "duration_sec": None, "joint_disagreement": {}}
    if status_path.is_file():
        try:
            status = json.loads(status_path.read_text(encoding="utf-8"))
            row["status"] = status.get("stage", "UNKNOWN")
        except (OSError, ValueError):
            row["status"] = "FAILED_STATUS_UNREADABLE"
    if report_path.is_file():
        try:
            summary = json.loads(report_path.read_text(encoding="utf-8"))
            row["frames"] = summary.get("frames")
            row["duration_sec"] = summary.get("timestamp_span_sec")
            for hand in ("left", "right"):
                x = summary.get("hands", {}).get(hand, {})
                row["joint_disagreement"][hand] = (
                    x.get("mean_joint_disagreement_raw", {}).get("mean"))
        except (OSError, ValueError, AttributeError):
            pass
    return row


def make_report(out, rows, skipped, found_count):
    out.mkdir(parents=True, exist_ok=True)
    report = {"processable_clips": found_count, "results": rows,
              "skipped": [{"clip": a, "reason": b} for a, b in skipped],
              "ground_truth_used_by_this_tool": False,
              "metric_evaluation": False,
              "note": "Saved model-output comparisons, not GT precision evaluation."}
    (out / "INDEX.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = [
        "# StableHand 真实输出检查汇总", "",
        f"发现 {found_count} 个结构完整的候选片段，本次记录 {len(rows)} 个处理结果。",
        "本工具只读取已保存的预测，不重新运行模型，不进行GT精度评测。",
        "",
        "| 片段 | 状态 | 帧数 | 时间跨度（秒） | 左手关节差异（原始单位） | 右手关节差异（原始单位） |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    def fmt(x, digits=4):
        return "-" if x is None else f"{x:.{digits}f}"
    for r in rows:
        lines.append(f"| {r['clip']} | {r['status']} | {r['frames'] or '-'} | "
                     f"{fmt(r['duration_sec'], 3)} | "
                     f"{fmt(r['joint_disagreement'].get('left'))} | "
                     f"{fmt(r['joint_disagreement'].get('right'))} |")
    lines += ["", "## 未处理的目录", ""]
    if skipped:
        lines.extend(f"- {a}：{b}" for a, b in skipped)
    else:
        lines.append("没有需要说明的跳过项。")
    lines += [
        "", "## 结果路径", "",
        "每个成功处理的片段均保存在 private_data/<片段名>_full_pipeline/ 中。",
        "case_study/CASE_STUDY.md 是待人工核查的候选帧记录；",
        "comparison/REPORT.md 是预测与输入proposal的关节差异报告；",
        "offset_diagnostics/REPORT.md 是手腕偏移检查报告。",
        "", "## 尚不能完成的结论", "",
        "没有独立GT和已核实的米制尺度，不能从这些差异得出MPJPE或模型精度改善。",
        "RGB合成展示必须通过时间轴与帧数检查；即使通过，也需要人工确认图像内容与轨迹同步。",
        "候选帧不会自动标记为模型失效。",
        "",
    ]
    (out / "INDEX.md").write_text("\n".join(lines), encoding="utf-8")
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--server-root", type=Path, default=None)
    p.add_argument("--max-clips", type=int, default=20,
                   help="单次最多处理多少个兼容片段；超出部分记录为跳过")
    p.add_argument("--skip-video", action="store_true", help="只生成静态候选帧")
    p.add_argument("--skip-tests", action="store_true")
    args = p.parse_args()
    if args.max_clips < 1:
        p.error("--max-clips 必须大于0")
    repo = Path(__file__).resolve().parents[1]
    root = (args.server_root or repo.parent).expanduser().resolve()
    deploy = root / "stablehand-rgb-deployment"
    out = repo / "private_data" / "PROJECT_SUMMARY"
    clips, skipped = discover(deploy / "outputs")
    if not args.skip_tests:
        print("===== 单元测试 =====", flush=True)
        test = subprocess.run([sys.executable, "-m", "unittest",
                               "discover", "-s", "tests", "-v"], cwd=repo)
        if test.returncode:
            make_report(out, [], skipped + [("tests", "单元测试失败")], len(clips))
            return 1
    run_clips = clips[:args.max_clips]
    skipped.extend((c, "超过 --max-clips 上限，本次不运行") for c in clips[args.max_clips:])
    results = []
    for i, clip in enumerate(run_clips, 1):
        print(f"\n===== 真实片段 {i}/{len(run_clips)}：{clip} =====", flush=True)
        cmd = [sys.executable, "scripts/run_server_pipeline.py",
               "--server-root", str(root), "--clip", clip, "--skip-tests"]
        if args.skip_video:
            cmd.append("--skip-video")
        rc = subprocess.run(cmd, cwd=repo).returncode
        results.append(result_record(clip, repo, rc))
        print(f"===== {clip}：退出码 {rc} =====", flush=True)
    make_report(out, results, skipped, len(clips))
    print("\n总报告：", out / "INDEX.md", flush=True)
    if not run_clips:
        print("没有发现兼容的完整输入片段；已写出发现与跳过原因。", flush=True)
        return 2
    if any(r["return_code"] != 0 for r in results):
        print("部分片段未全部完成；具体原因在各片段 RUN_STATUS.md。", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    sys.exit(main())
