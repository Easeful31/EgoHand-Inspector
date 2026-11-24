#!/usr/bin/env python3
"""从已完成的本地实验导出演示网页与 ZIP，不重新解码或运行模型。"""
import argparse
import html
import json
import re
import shutil
import tempfile
import zipfile
from pathlib import Path

LABELS = {
    "egodex_add_remove_lid_v1": "EgoDex 开盖操作",
    "unseen_video_v12": "Lego 组装与拆卸操作",
}


def read_json(path):
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def safe_clip(name):
    return isinstance(name, str) and bool(
        re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9_.-]{0,127}", name)
    )


def escape(value):
    return html.escape(str(value), quote=True)


def build_bundle(data_root, output, include_rgb=False):
    data_root = Path(data_root).resolve()
    output = Path(output).resolve()
    index = read_json(data_root / "PROJECT_SUMMARY" / "INDEX.json")
    if output.suffix.lower() != ".zip":
        raise ValueError("输出文件必须为 .zip")
    output.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        root = Path(temp) / "EgoHand-Inspector-Demo"
        root.mkdir()
        cards = []
        frames = 0
        candidates = 0
        for record in index.get("results", []):
            clip = record.get("clip")
            if not safe_clip(clip) or record.get("return_code") != 0:
                continue
            if record.get("status") != "COMPLETED":
                continue
            source = data_root / (clip + "_full_pipeline")
            comparison = read_json(source / "comparison" / "summary.json")
            review = read_json(source / "case_study" / "review_cases.json")
            video_summary = review["summary"]
            n = int(comparison["frames"])
            if n != int(video_summary["frames"]):
                raise ValueError(f"{clip}: 报告帧数不一致")
            assets = root / "assets" / clip
            assets.mkdir(parents=True)
            prefix = f"assets/{clip}/"
            figures = []
            for path in (
                source / "comparison" / "joint_disagreement.png",
                source / "offset_diagnostics" / "offset_diagnostics.png",
            ):
                if path.is_file():
                    shutil.copy2(path, assets / path.name)
                    figures.append(prefix + path.name)

            video = source / "case_study" / "pose_comparison.mp4"
            rgb = source / "case_study" / "rgb_pose_comparison.mp4"
            selected = None
            if include_rgb and rgb.is_file() and str(video_summary.get("rgb_pose_video", "")).startswith("已生成"):
                selected = rgb
            elif video.is_file() and str(video_summary.get("pose_video", "")).startswith("已生成"):
                selected = video
            video_tag = "<p>本片段没有可导出的视频。</p>"
            if selected is not None:
                shutil.copy2(selected, assets / selected.name)
                caption = "RGB 与三维轨迹拼接预览（逐帧同步待确认）" if selected == rgb else "双手三维关节对比"
                video_tag = (
                    f'<video controls playsinline preload="metadata" src="{escape(prefix + selected.name)}"></video>'
                    f'<p class="note">{escape(caption)}</p>'
                )

            cases = []
            for case in review.get("cases", []):
                name = case.get("preview_file", "")
                if not isinstance(name, str) or Path(name).name != name or not re.fullmatch(r"C\d+_frame_\d+\.png", name):
                    continue
                image = source / "case_study" / name
                if not image.is_file():
                    continue
                shutil.copy2(image, assets / name)
                cases.append(
                    f'<figure><img loading="lazy" src="{escape(prefix + name)}" alt="候选帧三维对比">'
                    f'<figcaption>{escape(case["hand"])} · 第 {escape(case["frame"])} 帧 · '
                    f'{float(case["time_sec"]):.2f}s · {escape(case["selection_rule"])}'
                    "</figcaption></figure>"
                )

            left = comparison["hands"]["left"]["matched_valid_frames"]
            right = comparison["hands"]["right"]["matched_valid_frames"]
            label = LABELS.get(clip, clip)
            card = (
                f'<section><h2>{escape(label)}</h2>'
                f'<p class="note">{escape(clip)} · {n} 帧 · {float(comparison["timestamp_span_sec"]):.2f} 秒</p>'
                f'<div class="metrics"><div><strong>{left}/{n}</strong><span>左手共同有效帧</span></div>'
                f'<div><strong>{right}/{n}</strong><span>右手共同有效帧</span></div>'
                f'<div><strong>{len(cases)}</strong><span>复核候选图</span></div></div>'
                + video_tag
                + ('<h3>逐帧诊断</h3><div class="figures">' + "".join(
                    f'<figure><img loading="lazy" src="{escape(path)}" alt="轨迹差异诊断图"></figure>'
                    for path in figures
                ) + '</div>' if figures else '')
                + ('<h3>待人工复核的候选帧</h3><div class="figures">' + "".join(cases) + '</div>' if cases else '')
                + '</section>'
            )
            cards.append(card)
            frames += n
            candidates += len(cases)

        if not cards:
            raise RuntimeError("未发现已完成的实验，请确认 PROJECT_SUMMARY/INDEX.json")
        page = """<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>EgoHand Inspector | Demo</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f3f5f7;color:#142234;font:16px/1.65 system-ui,sans-serif}
main{max-width:1060px;margin:auto;padding:32px 18px}header{padding:18px 0 24px}
h1{font-size:36px;line-height:1.2;margin:0 0 8px}h2{margin-top:0}h3{font-size:16px;margin:24px 0 10px}
p{margin:8px 0 12px}.note{color:#536274;font-size:14px}
section{background:white;border:1px solid #dfe5eb;border-radius:12px;padding:24px;margin:0 0 20px}
.metrics,.figures{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin:16px 0}
.metrics div{padding:12px 14px;border:1px solid #dfe5eb;border-radius:7px}
.metrics strong,.metrics span{display:block}.metrics strong{font-size:24px}.metrics span{font-size:13px;color:#536274}
video,img{display:block;width:100%;height:auto}video{background:#111827;border-radius:8px}
figure{margin:0;padding:6px;border:1px solid #e5e7eb;border-radius:6px}figcaption{font-size:12px;padding:6px;color:#536274}
footer{color:#536274;font-size:13px}a{color:#155c98}
</style></head><body><main><header><h1>EgoHand Inspector</h1>
<p>第一视角双手三维轨迹分析与质量检查工具</p>
<p>将已有模型预测进行 MANO 解码、有效帧检查、逐帧差异分析和候选帧可视化。</p>
"""
        page += (
            f'<div class="metrics"><div><strong>{len(cards)}</strong><span>真实片段</span></div>'
            f'<div><strong>{frames}</strong><span>视频帧数</span></div>'
            f'<div><strong>{candidates}</strong><span>候选帧截图</span></div></div>'
            '</header>' + "".join(cards) +
            '<footer><p>说明：当前视频来自已保存的预测结果。比较对象为 StableHand 与输入 proposal，'
            '未使用独立 GT，绝对尺度未验证。候选位置用于辅助人工复核，并非已确认的重建失败。</p>'
            '<p>本地演示文件。对外分享原始 RGB 或其他第三方数据前，应确认相应许可。</p>'
            '<p><a href="https://github.com/Easeful31/EgoHand-Inspector">GitHub 项目</a></p></footer></main></body></html>'
        )
        (root / "index.html").write_text(page, encoding="utf-8")
        (root / "使用说明.txt").write_text(
            "解压后直接用浏览器打开 index.html。网页、图片和视频均保存在本地。\n"
            "分享前检查视频播放、RGB 同步及相关数据许可。\n",
            encoding="utf-8",
        )
        temporary_zip = Path(temp) / "bundle.zip"
        with zipfile.ZipFile(temporary_zip, "w", compression=zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root.parent))
        temporary_zip.replace(output)
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("private_data"))
    parser.add_argument("--out", type=Path, default=Path("private_data/egohand_demo.zip"))
    parser.add_argument("--include-rgb", action="store_true", help="本地演示中包含RGB拼接视频，分享前确认数据许可")
    args = parser.parse_args()
    output = build_bundle(args.data, args.out, args.include_rgb)
    print(f"演示包：{output}")
    print("解压后打开 EgoHand-Inspector-Demo/index.html")


if __name__ == "__main__":
    main()
