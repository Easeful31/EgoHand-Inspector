#!/usr/bin/env python3
"""将已解码的真实16关节输出整理成待复核案例、三维图和视频。

不会调用GT、拟合坐标、推断米制尺度或自动判定失败原因。
RGB只有在视频帧数、帧率和容器时间起点都匹配时才自动拼接。
"""
import argparse
import csv
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

HANDS = ("left", "right")

def find_ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        return exe if Path(exe).is_file() else None
    except (ImportError, OSError, RuntimeError):
        return None



def load_decoded(path):
    with np.load(path, allow_pickle=False) as z:
        keys = ("pred_joints16", "proposal_joints16", "pred_valid",
                "proposal_valid", "timestamp_sec", "metric_scale_verified")
        for k in keys:
            if k not in z.files:
                raise ValueError(f"{path}: missing {k}")
        pred = np.asarray(z["pred_joints16"], np.float64)
        base = np.asarray(z["proposal_joints16"], np.float64)
        pv = np.asarray(z["pred_valid"], bool)
        bv = np.asarray(z["proposal_valid"], bool)
        time = np.asarray(z["timestamp_sec"], np.float64)
        origin = float(z["timestamp_origin_ms"].item()) if "timestamp_origin_ms" in z.files else None
        metric = bool(z["metric_scale_verified"].item())
    T = len(pred)
    if T < 2 or pred.shape != (T, 2, 16, 3) or base.shape != pred.shape:
        raise ValueError("Expected two [T,2,16,3] sequences and T >= 2")
    if pv.shape != (T, 2) or bv.shape != (T, 2):
        raise ValueError("Validity masks must be [T,2]")
    if time.shape != (T,) or not np.isfinite(time).all() or (np.diff(time) <= 0).any():
        raise ValueError("Timestamps must be finite and strictly increasing")
    mask = pv & bv & np.isfinite(pred).all(axis=(2, 3)) & np.isfinite(base).all(axis=(2, 3))
    return dict(pred=pred, proposal=base, valid=mask, ts=time, origin_ms=origin,
                metric_scale_verified=metric)


def pick_cases(data, max_cases=3):
    pred, base, ok, ts = (data[k] for k in ("pred", "proposal", "valid", "ts"))
    T = len(ts)
    joint_diff = np.linalg.norm(pred - base, axis=-1).mean(axis=-1)
    delta = pred[:, :, 0] - base[:, :, 0]
    residual = np.full((T, 2), np.nan)
    change_rate = np.full((T, 2), np.nan)
    for hand in range(2):
        good = ok[:, hand]
        if not good.any():
            continue
        mean = delta[good, hand].mean(axis=0)
        residual[good, hand] = np.linalg.norm(delta[good, hand] - mean, axis=-1)
        consecutive = good[1:] & good[:-1]
        derivative = np.linalg.norm(np.diff(delta[:, hand], axis=0), axis=-1) / np.diff(ts)
        change_rate[1:, hand][consecutive] = derivative[consecutive]
    types = [
        ("手腕偏移变化", change_rate),
        ("手腕偏移残差", residual),
        ("关节预测差异", joint_diff),
    ]
    gap = max(6, int(round(T * .075)))
    cases = []
    for category, scores in types:
        possibilities = []
        for h in range(2):
            for idx in np.where(ok[:, h] & np.isfinite(scores[:, h]))[0]:
                possibilities.append((float(scores[idx, h]), int(idx), h))
        possibilities.sort(key=lambda x: (-x[0], x[1], x[2]))
        for score, i, h in possibilities:
            if any(abs(i - x["frame"]) < gap for x in cases):
                continue
            cases.append({
                "case_id": f"C{len(cases)+1:02d}",
                "hand": HANDS[h],
                "frame": i,
                "time_sec": float(ts[i] - ts[0]),
                "window_start": max(0, i - 4),
                "window_end": min(T - 1, i + 4),
                "selection_rule": category,
                "score_raw": score,
                "review_status": "待人工复核",
                "conclusion": None,
            })
            break
        if len(cases) >= max_cases:
            break
    return cases


def _limits(data, hand):
    p = data["pred"][:, hand]
    b = data["proposal"][:, hand]
    valid = data["valid"][:, hand]
    points = np.concatenate([p[valid].reshape(-1, 3), b[valid].reshape(-1, 3)])
    points = points[np.isfinite(points).all(axis=1)]
    if not len(points):
        return np.zeros(3), 1.
    lo, hi = points.min(axis=0), points.max(axis=0)
    center = (lo + hi) / 2
    width = max(float(np.ptp(points, axis=0).max()) * 1.12, .15)
    return center, width


def _draw_joint(ax, data, frame, hand, center, width):
    ax.cla()
    for field, color, label in (("proposal", "#E09A45", "Proposal"),
                                ("pred", "#267EB4", "StableHand")):
        if not data["valid"][frame, hand]:
            continue
        pts = data[field][frame, hand]
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=16, c=color,
                   label=label, depthshade=False)
        ax.scatter([pts[0, 0]], [pts[0, 1]], [pts[0, 2]],
                   s=85, c=color, marker="x")
    for setlimit, pos in ((ax.set_xlim, center[0]), (ax.set_ylim, center[1]),
                          (ax.set_zlim, center[2])):
        setlimit(pos - width / 2, pos + width / 2)
    ax.set_xlabel("X", fontsize=8)
    ax.set_ylabel("Y", fontsize=8)
    ax.set_zlabel("Z", fontsize=8)
    ax.set_title(f"{HANDS[hand]} / frame {frame}", fontsize=10)
    ax.view_init(elev=20, azim=-65)
    if data["valid"][frame, hand]:
        ax.legend(loc="upper right", fontsize=7)
    # 未经核对的MANO关节排列不绘制连接边，以免产生错误骨架。


def _plot_frame(data, frame, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig = plt.figure(figsize=(11, 5.5))
    for hand in range(2):
        ax = fig.add_subplot(1, 2, hand + 1, projection="3d")
        center, width = _limits(data, hand)
        _draw_joint(ax, data, frame, hand, center, width)
    fig.suptitle(f"Saved MANO 16 joints | frame {frame} | raw coordinates | no GT", fontsize=12)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def _render_mp4(data, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, FFMpegWriter

    binary = find_ffmpeg()
    if not binary:
        return "未生成：缺少 ffmpeg，请安装 requirements.txt"
    matplotlib.rcParams["animation.ffmpeg_path"] = binary
    dt = np.diff(data["ts"])
    median = float(np.median(dt))
    if not np.allclose(dt, median, rtol=.02, atol=1e-5):
        return "未生成：源时间戳不等间隔，不能直接保存为固定帧率视频"
    fps = round(1.0 / median)
    if not 1 <= fps <= 120:
        return "未生成：时间戳对应的帧率不合理"
    fig = plt.figure(figsize=(12, 6))
    axes = [fig.add_subplot(1, 2, i + 1, projection="3d") for i in range(2)]
    bounds = [_limits(data, h) for h in range(2)]

    def update(i):
        for h in range(2):
            _draw_joint(axes[h], data, i, h, *bounds[h])
        fig.suptitle("Real model outputs: StableHand / Proposal | no GT | raw units",
                     fontsize=11)
        return []

    ani = FuncAnimation(fig, update, frames=len(data["ts"]),
                        interval=1000 / fps, blit=False)
    try:
        ani.save(str(path), writer=FFMpegWriter(fps=fps, bitrate=1600), dpi=95)
    except (OSError, ValueError, RuntimeError, subprocess.CalledProcessError) as exc:
        return f"未生成：视频编码失败（{type(exc).__name__}: {str(exc)[:120]}）"
    finally:
        plt.close(fig)
    return f"已生成：{path.name}；{fps}fps"


def _probe_video(path):
    if not shutil.which("ffprobe"):
        try:
            import imageio_ffmpeg
            frames, duration = imageio_ffmpeg.count_frames_and_secs(str(path))
            if frames > 0 and duration > 0:
                return {"frames": int(frames), "fps": float(frames / duration)}, None
        except (ImportError, OSError, RuntimeError, ValueError):
            pass
        return None, "缺少可靠的视频帧数/帧率探测器"
    command = ["ffprobe", "-v", "error", "-select_streams", "v:0",
               "-count_frames", "-show_entries",
               "stream=nb_read_frames,nb_frames,avg_frame_rate",
               "-of", "json", str(path)]
    try:
        result = subprocess.run(command, capture_output=True, text=True, timeout=45,
                                check=True)
        meta = json.loads(result.stdout)["streams"][0]
        n = meta.get("nb_read_frames") or meta.get("nb_frames")
        number = int(n)
        rate = meta.get("avg_frame_rate", "0/0")
        num, den = (int(x) for x in rate.split("/", 1))
        fps = num / den if den else 0
        return dict(frames=number, fps=fps), None
    except (OSError, ValueError, KeyError, IndexError, subprocess.TimeoutExpired,
            subprocess.CalledProcessError, ZeroDivisionError) as exc:
        return None, f"无法读取视频元信息：{type(exc).__name__}"


def select_rgb(data, inputs, requested=None):
    T = len(data["ts"])
    candidates = []
    if requested is not None:
        candidates.append(Path(requested))
    else:
        for name in ("input_video_info.json", "input_metadata.json"):
            file = inputs / name
            if not file.is_file():
                continue
            try:
                obj = json.loads(file.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            if not isinstance(obj, dict):
                continue
            for key in ("path", "video"):
                value = obj.get(key)
                if isinstance(value, str) and value.lower().endswith(
                        (".mp4", ".mov", ".avi", ".mkv")):
                    path = Path(value)
                    if path.is_absolute():
                        candidates.append(path)
                    else:
                        for base in (inputs, inputs.parents[1], inputs.parents[2]):
                            candidates.append(base / path)
    messages = []
    for path in candidates:
        if not path.is_file():
            messages.append(f"{path.name}: 文件不存在")
            continue
        info, reason = _probe_video(path)
        if info is None:
            messages.append(f"{path.name}: {reason}")
            continue
        fps_expected = float(1.0 / np.median(np.diff(data["ts"])))
        origin = data["origin_ms"]
        if info["frames"] < T or abs(info["fps"] - fps_expected) > fps_expected * .015:
            messages.append(f"{path.name}: 视频 {info['frames']} 帧 / {info['fps']:.3f}fps，"
                            f"轨迹 {T} 帧 / {fps_expected:.3f}fps；拒绝自动配对")
            continue
        if origin is None or abs(origin) > (1000 / fps_expected):
            messages.append(f"{path.name}: 时间起点无法核对；拒绝自动配对")
            continue
        if info["frames"] > T:
            # 仅在容器时间戳明确标记且从第一帧开始、连续取样时使用较长源视频前T帧。
            meta_path = inputs / "input_metadata.json"
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                meta = {}
            if meta.get("timestamp_source") != "container":
                messages.append(f"{path.name}: 视频比轨迹长，且时间戳来源未获容器确认")
                continue
            dt = np.diff(data["ts"])
            if not np.allclose(dt, 1.0 / info["fps"], rtol=.015, atol=1e-3):
                messages.append(f"{path.name}: 轨迹不是视频开头连续等间隔帧")
                continue
            return path, (f"源视频共{info['frames']}帧；按容器时间戳匹配开头连续"
                          f"{T}帧，仍需人工确认画面同步")
        return path, "视频帧数、帧率和时间起点检查通过；仍需人工核对逐帧内容"
    return None, ("；".join(messages) if messages else "未找到可核对的原始 RGB 路径")


def _combine_rgb(src, pose_video, output, frame_count):
    binary = find_ffmpeg()
    if not binary:
        return "未生成：缺少 ffmpeg"
    filt = ("[0:v]scale=800:450:force_original_aspect_ratio=decrease,"
            "pad=800:450:(ow-iw)/2:(oh-ih)/2,setsar=1[a];"
            "[1:v]scale=800:450,setsar=1[b];[a][b]hstack=inputs=2:shortest=1[v]")
    cmd = [binary, "-hide_banner", "-loglevel", "error", "-y",
           "-i", str(src), "-i", str(pose_video), "-filter_complex", filt,
           "-map", "[v]", "-an", "-frames:v", str(frame_count), "-c:v", "libx264",
           "-pix_fmt", "yuv420p", str(output)]
    try:
        subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
                       timeout=300, check=True)
    except (OSError, subprocess.TimeoutExpired, subprocess.CalledProcessError) as exc:
        return f"未生成：RGB 拼接失败（{type(exc).__name__}）"
    return f"已生成：{output.name}；需要人工核查同步"


def build(decoded, inputs, out, rgb_video=None, skip_video=False):
    data = load_decoded(decoded)
    cases = pick_cases(data)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)

    for case in cases:
        case["preview_file"] = f"{case['case_id']}_frame_{case['frame']:04d}.png"
        _plot_frame(data, case["frame"], out / case["preview_file"])

    with (out / "review_cases.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["case_id", "hand", "frame", "time_sec", "window_start", "window_end",
                "selection_rule", "score_raw", "review_status", "conclusion", "preview_file"]
        writer = csv.DictWriter(f, fieldnames=cols)
        writer.writeheader()
        writer.writerows(cases)

    rgb, rgb_status = select_rgb(data, Path(inputs), requested=rgb_video)
    pose_mp4_status = "按参数跳过视频编码" if skip_video else _render_mp4(data, out / "pose_comparison.mp4")
    combined_status = "未生成：无可核对的 RGB"
    if rgb is not None and (out / "pose_comparison.mp4").is_file():
        combined_status = _combine_rgb(rgb, out / "pose_comparison.mp4",
                                       out / "rgb_pose_comparison.mp4", len(data["ts"]))
    summary = {
        "frames": len(data["ts"]),
        "duration_sec": float(data["ts"][-1] - data["ts"][0]),
        "metric_scale_verified": data["metric_scale_verified"],
        "gt_used": False,
        "candidate_count": len(cases),
        "rgb_source_checked": str(rgb) if rgb is not None else None,
        "rgb_alignment_status": rgb_status,
        "pose_video": pose_mp4_status,
        "rgb_pose_video": combined_status,
        "limitations": [
            "Cases are automatically prioritized for human review, not confirmed failures.",
            "No metric reconstruction accuracy or MPJPE is calculated.",
            "The MANO 16-joint ordering is not assumed; preview draws points without invented edges.",
            "RGB candidate requires manual inspection even after metadata match.",
        ],
    }
    (out / "review_cases.json").write_text(
        json.dumps({"summary": summary, "cases": cases}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    lines = [
        "# 真实片段复核记录", "",
        f"输入：{len(data['ts'])} 帧，跨度 {summary['duration_sec']:.3f} 秒；"
        "StableHand 与输入 proposal 的 16 关节。",
        "",
        "以下片段是依据预测之间的差异自动挑出的待复核位置，并非已经确认的失败案例。",
        "未使用 GT，绝对尺度未验证，所有差值使用原始坐标单位。",
        "",
        "| 案例 | 手 | 帧 | 相对时间 | 选取依据 | 状态 |",
        "| --- | --- | ---: | ---: | --- | --- |",
    ]
    for c in cases:
        lines.append(f"| {c['case_id']} | {c['hand']} | {c['frame']} | "
                     f"{c['time_sec']:.3f}s | {c['selection_rule']} | 待人工复核 |")
    lines.extend([
        "", "## 输出", "",
        f"- 三维对比 MP4：{pose_mp4_status}",
        f"- 原始 RGB 匹配：{rgb_status}",
        f"- RGB 与三维拼接：{combined_status}",
        "- 每个候选帧均有 PNG 图，关节连接未假定为已核验。",
        "", "## 人工复核要点", "",
        "观察候选帧前后各数帧：先确认原始 RGB 与轨迹同步，再检查可见性、手部快速运动、"
        "相机运动与两组轨迹偏移。记录观察到的事实和仍未确定的原因，不把输出差异当作精度改进。",
        "", "## 边界", "",
        "该片段没有可用的独立 GT 和已经验证的米制尺度，不能计算 MPJPE 或宣布性能改善。",
        "",
    ])
    (out / "CASE_STUDY.md").write_text("\n".join(lines), encoding="utf-8")
    return summary, cases


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--decoded", required=True, type=Path)
    p.add_argument("--inputs", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--rgb-video", type=Path, help="仅接受已对齐并经帧数、帧率核对的本地视频")
    p.add_argument("--skip-video", action="store_true")
    a = p.parse_args()
    summary, cases = build(a.decoded, a.inputs, a.out, a.rgb_video, a.skip_video)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"复核候选片段：{len(cases)}；报告：{a.out / 'CASE_STUDY.md'}")


if __name__ == "__main__":
    main()
