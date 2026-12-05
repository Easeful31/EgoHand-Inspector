"""Operator-scoped multimodal tools for LangGraph; never expose private files via HTTP."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from inspection_agent import ROOT, SYSTEM, TOOLS, InspectionTools, tool
from vision_review import vision_review

EXPERIMENTS = {
    "lid": "egodex_add_remove_lid_v1_full_pipeline",
    "lego": "unseen_video_v12_full_pipeline",
}
VISION_TOOLS = [
    TOOLS[0],
    tool("list_experiments", "列出本次操作者授权的实验；不能访问其他实验", {}, []),
    tool("inspect_trajectory", "计算当前实验的三维关节差异统计和自动复核候选", {}, []),
    tool("select_candidate_frames", "读取按确定性算法筛选的候选帧及case_id", {}, []),
    tool("analyze_multimodal", "使用指定候选case_id自动提取RGB及三维图，并调用VLM。仅限候选帧；需要人工验证对齐。",
         {"case_id": {"type": "string", "description": "由select_candidate_frames返回的候选ID"}}, ["case_id"]),
]
VISION_SYSTEM = SYSTEM + """
你只能分析操作者授权的一段实验。先调用 select_candidate_frames 或 inspect_trajectory 获取候选，
再使用 analyze_multimodal 检查与用户问题相关的候选。最多两个不同候选。
VLM输出是待验证的观察和推测，不能视为已确认错误或根因；拼接视频的RGB与三维帧对应未经独立验证。
工具返回的 source 和 case_id 是引用依据。不要仅凭全片段统计断言某帧的局部姿态。
RGB与三维预览的同步不确定只限制视觉解释，不会改变从两组NPZ计算出的差异或变化率；除非有独立证据证明两组预测本身错位，不得归因为同步导致数值增大。
不同候选规则的分数定义和单位不同，不得直接按分数大小跨规则排序。未复核候选仅说明本轮预算或选择范围，不代表风险更低。
区分平均偏移向量的范数与逐帧腕差异范数的均值；区分全片段汇总与逐帧数值。
"""


def extract_pair(video, frame, output):
    """Extract by zero-based decoded frame index, not approximate seeking."""
    from PIL import Image
    from scripts.build_case_study import find_ffmpeg
    if type(frame) is not int or frame < 0:
        raise ValueError("invalid frame")
    ffmpeg = find_ffmpeg()
    if not ffmpeg:
        raise RuntimeError("FFmpeg unavailable")
    combined = output / "combined.png"
    subprocess.run([ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(video), "-vf", f"select=eq(n\\,{frame})",
                    "-frames:v", "1", str(combined)], check=True, timeout=120,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    with Image.open(combined) as image:
        if image.size != (1600, 450):
            raise ValueError("unexpected paired preview geometry")
        rgb, pose = output / "rgb.png", output / "pose.png"
        image.crop((0, 0, 800, 450)).save(rgb)
        image.crop((800, 0, 1600, 450)).save(pose)
    return rgb, pose


class MultimodalTools:
    def __init__(self, experiment, question, *, consent=False, hybrid=False,
                 root=ROOT, review=vision_review, extract=extract_pair):
        if not consent:
            raise ValueError("explicit permission to send images and statistics is required")
        if experiment not in EXPERIMENTS or not question.strip() or len(question) > 1800:
            raise ValueError("invalid experiment or question")
        self.experiment, self.question = experiment, question
        self.root = Path(root).resolve()
        self.clip = (self.root / "private_data" / EXPERIMENTS[experiment]).resolve()
        if not self.clip.is_relative_to(self.root / "private_data"):
            raise ValueError("clip outside authorized root")
        self.decoded = self._file("decoded_16joints.npz")
        self.video = self._file("case_study/rgb_pose_comparison.mp4")
        self.review, self.extract = review, extract
        self.registry = InspectionTools(self.decoded, root=self.root)
        if hybrid:
            from advanced_rag import HybridTools
            self.search = HybridTools(root=self.root)
        else:
            self.search = InspectionTools(root=self.root)
        self.stats = None
        self.cache = {}
        self.attempted = set()

    def _file(self, relative):
        path = (self.clip / relative).resolve()
        if not path.is_relative_to(self.clip) or not path.is_file():
            raise ValueError("required authorized experiment artifact unavailable")
        return path

    def statistics(self):
        if self.stats is None:
            self.stats = self.registry.execute("inspect_local_clip", {})
        return self.stats

    def execute(self, name, args):
        if not isinstance(args, dict):
            raise ValueError("invalid arguments")
        if name == "search_experiment_docs":
            return self.search.execute(name, args)
        if name in ("list_experiments", "inspect_trajectory", "select_candidate_frames"):
            if args:
                raise ValueError("unexpected arguments")
            if name == "list_experiments":
                return {"source": "operator-authorized experiment", "experiment": self.experiment}
            stats = self.statistics()
            if name == "inspect_trajectory":
                return {**stats, "source": f"{self.experiment}:decoded_16joints"}
            return {"source": f"{self.experiment}:review_candidates",
                    "review_candidates": stats["review_candidates"]}
        if name != "analyze_multimodal" or set(args) != {"case_id"}:
            raise ValueError("unknown tool or invalid arguments")
        cid = args["case_id"]
        if not isinstance(cid, str):
            raise ValueError("invalid case id")
        stats = self.statistics()
        candidates = {c["case_id"]: c for c in stats["review_candidates"]}
        if cid not in candidates:
            raise ValueError("case is not a known review candidate")
        if cid in self.cache:
            return self.cache[cid]
        if cid in self.attempted or len(self.attempted) >= 2:
            return {"error": "VLM review attempt budget exhausted or previous attempt failed"}
        self.attempted.add(cid)
        case = candidates[cid]
        frame = case["frame"]
        if type(frame) is not int or not 0 <= frame < stats["summary"]["frames"]:
            raise ValueError("invalid candidate frame")
        try:
            with tempfile.TemporaryDirectory(prefix="egohand-") as tmp:
                rgb, pose = self.extract(self.video, frame, Path(tmp))
                prompt = (f"实验 {self.experiment}，候选 {cid}，拼接视频帧索引 {frame}，"
                          f"候选信息：{json.dumps(case, ensure_ascii=False)}。"
                          "RGB和三维图来自同一拼接帧，但未独立验证内容的逐帧同步。"
                          "用户问题：" + self.question)
                result = self.review(prompt, rgb, pose, self.decoded, consent=True)
        except (subprocess.SubprocessError, OSError, RuntimeError, ValueError, KeyError):
            return {"error": "Frame extraction or VLM review failed; check artifacts and VLM configuration"}
        record = {"source": f"{self.experiment}:{cid}:frame_{frame}:vlm",
                  "candidate": case, "answer": result["answer"],
                  "alignment": "same_preview_frame_not_independently_verified",
                  "ground_truth_used": False}
        self.cache[cid] = record
        return record


def main():
    from graph_agent import run_graph
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("question")
    p.add_argument("--experiment", choices=EXPERIMENTS, required=True)
    p.add_argument("--hybrid", action="store_true")
    p.add_argument("--allow-send-images-and-stats", action="store_true",
                   help="Authorize selected experiment images and derived stats for configured VLM and text model APIs")
    a = p.parse_args()
    if not a.allow_send_images_and_stats:
        p.error("explicit authorization is required")
    try:
        registry = MultimodalTools(a.experiment, a.question, consent=True, hybrid=a.hybrid)
        result = run_graph(a.question, registry=registry, tool_defs=VISION_TOOLS, system=VISION_SYSTEM)
        print(json.dumps(result, ensure_ascii=False, indent=2))
    except (ValueError, RuntimeError, OSError, KeyError, ImportError):
        p.exit(1, "Multimodal agent failed: check authorized artifacts, dependencies and API configuration.\n")


if __name__ == "__main__":
    main()
