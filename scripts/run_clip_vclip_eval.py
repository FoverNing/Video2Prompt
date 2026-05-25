import argparse
import csv
import math
import re
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, CLIPModel, CLIPProcessor, XCLIPModel

from project_paths import (
    CLIP_MODEL_DIR,
    VIDEO200_CAPTION_DIR,
    VIDEO200_EVAL_DIR,
    VIDEO200_WAN_OUTPUT_DIR,
    VIDEO200_WATERMARK_DIR,
    XCLIP_MODEL_DIR,
)

DEFAULT_ORIG_DIR = VIDEO200_WATERMARK_DIR
DEFAULT_GEN_DIR = VIDEO200_WAN_OUTPUT_DIR
DEFAULT_CAPTION_DIR = VIDEO200_CAPTION_DIR
DEFAULT_OUTPUT_DIR = VIDEO200_EVAL_DIR / "clip_vclip"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="对原视频、生成视频和文本做 CLIP / 视频版 CLIP 对比评测")
    parser.add_argument("--orig-dir", type=Path, default=DEFAULT_ORIG_DIR)
    parser.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    parser.add_argument("--caption-dir", type=Path, default=DEFAULT_CAPTION_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--clip-model", type=str, default=str(CLIP_MODEL_DIR))
    parser.add_argument("--vclip-model", type=str, default=str(XCLIP_MODEL_DIR))
    parser.add_argument("--sample-frames", type=int, default=8)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def l2_normalize(array: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(array)
    if norm == 0:
        return array
    return array / norm


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    a = l2_normalize(a.astype(np.float32))
    b = l2_normalize(b.astype(np.float32))
    return float(np.dot(a, b))


def read_text(path: Path) -> str:
    return path.read_text(encoding="utf-8").strip()


def extract_numeric_id(path: Path) -> str | None:
    match = re.match(r"(\d+)", path.stem)
    return match.group(1) if match else None


def list_eval_items(orig_dir: Path, gen_dir: Path, caption_dir: Path) -> list[dict]:
    orig_map = {p.stem: p for p in orig_dir.glob("*.mp4")}
    caption_map = {p.stem: p for p in caption_dir.glob("*.txt")}
    items = []
    for gen_path in sorted(gen_dir.glob("*.mp4")):
        sample_id = extract_numeric_id(gen_path)
        if not sample_id:
            continue
        orig_path = orig_map.get(sample_id)
        caption_path = caption_map.get(sample_id)
        if orig_path and caption_path:
            items.append(
                {
                    "sample_id": sample_id,
                    "gen_name": gen_path.name,
                    "orig_path": orig_path,
                    "gen_path": gen_path,
                    "caption_path": caption_path,
                }
            )
    return items


def sample_video_frames(video_path: Path, num_frames: int) -> list[Image.Image]:
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(f"无法读取视频帧数: {video_path}")

    indices = np.linspace(0, max(frame_count - 1, 0), num=num_frames, dtype=int)
    frames = []
    wanted = set(int(i) for i in indices.tolist())
    current = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if current in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frames.append(Image.fromarray(rgb))
        current += 1
        if len(frames) >= len(wanted):
            break

    cap.release()

    if not frames:
        raise RuntimeError(f"未能从视频中采样到帧: {video_path}")

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return frames[:num_frames]


def build_clip_models(device: str, clip_model_name: str, vclip_model_name: str):
    clip_processor = CLIPProcessor.from_pretrained(clip_model_name, local_files_only=True)
    clip_model = CLIPModel.from_pretrained(clip_model_name, local_files_only=True).to(device)
    clip_model.eval()

    vclip_processor = AutoProcessor.from_pretrained(vclip_model_name, local_files_only=True)
    vclip_model = XCLIPModel.from_pretrained(vclip_model_name, local_files_only=True).to(device)
    vclip_model.eval()

    return clip_processor, clip_model, vclip_processor, vclip_model


@torch.inference_mode()
def get_clip_text_feature(text: str, processor: CLIPProcessor, model: CLIPModel, device: str) -> np.ndarray:
    inputs = processor(text=[text], return_tensors="pt", truncation=True).to(device)
    features = model.get_text_features(**inputs)
    if hasattr(features, "pooler_output"):
        features = features.pooler_output
    elif hasattr(features, "text_embeds"):
        features = features.text_embeds
    return features[0].detach().float().cpu().numpy()


@torch.inference_mode()
def get_clip_video_feature(
    frames: list[Image.Image], processor: CLIPProcessor, model: CLIPModel, device: str
) -> np.ndarray:
    inputs = processor(images=frames, return_tensors="pt").to(device)
    features = model.get_image_features(**inputs)
    if hasattr(features, "pooler_output"):
        features = features.pooler_output
    elif hasattr(features, "image_embeds"):
        features = features.image_embeds
    mean_feature = features.detach().float().cpu().numpy().mean(axis=0)
    return mean_feature


@torch.inference_mode()
def get_vclip_text_feature(text: str, processor: AutoProcessor, model: XCLIPModel, device: str) -> np.ndarray:
    inputs = processor(text=[text], return_tensors="pt", truncation=True).to(device)
    features = model.get_text_features(**inputs)
    if hasattr(features, "pooler_output"):
        features = features.pooler_output
    elif hasattr(features, "text_embeds"):
        features = features.text_embeds
    return features[0].detach().float().cpu().numpy()


@torch.inference_mode()
def get_vclip_video_feature(
    frames: list[Image.Image], processor: AutoProcessor, model: XCLIPModel, device: str
) -> np.ndarray:
    np_frames = [np.array(frame) for frame in frames]
    inputs = processor(videos=[np_frames], return_tensors="pt").to(device)
    features = model.get_video_features(**inputs)
    if hasattr(features, "pooler_output"):
        features = features.pooler_output
    elif hasattr(features, "video_embeds"):
        features = features.video_embeds
    return features[0].detach().float().cpu().numpy()


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def write_markdown_summary(output_path: Path, rows: list[dict], summary: dict) -> None:
    lines = [
        "# CLIP 与视频版 CLIP 对比结果",
        "",
        "## 说明",
        "",
        "- `原视频-文本_CLIP`：原视频与对应文本的 CLIP 相似度",
        "- `生成视频-文本_CLIP`：生成视频与对应文本的 CLIP 相似度",
        "- `原生成视频_CLIP`：原视频与生成视频的 CLIP 相似度",
        "- `原视频-文本_VCLIP`：原视频与对应文本的视频版 CLIP 相似度",
        "- `生成视频-文本_VCLIP`：生成视频与对应文本的视频版 CLIP 相似度",
        "- `原生成视频_VCLIP`：原视频与生成视频的视频版 CLIP 相似度",
        "",
        "## 汇总",
        "",
        f"- 样本数：{summary['count']}",
        f"- 原视频-文本_CLIP 平均值：{format_float(summary['orig_text_clip_mean'])}",
        f"- 生成视频-文本_CLIP 平均值：{format_float(summary['gen_text_clip_mean'])}",
        f"- 原生成视频_CLIP 平均值：{format_float(summary['orig_gen_clip_mean'])}",
        f"- 原视频-文本_VCLIP 平均值：{format_float(summary['orig_text_vclip_mean'])}",
        f"- 生成视频-文本_VCLIP 平均值：{format_float(summary['gen_text_vclip_mean'])}",
        f"- 原生成视频_VCLIP 平均值：{format_float(summary['orig_gen_vclip_mean'])}",
        "",
        "## 逐条结果",
        "",
        "| ID | 生成视频 | 原视频-文本_CLIP | 生成视频-文本_CLIP | 原生成视频_CLIP | 原视频-文本_VCLIP | 生成视频-文本_VCLIP | 原生成视频_VCLIP |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in rows:
        lines.append(
            f"| {row['sample_id']} | {row['gen_name']} | {format_float(row['orig_text_clip'])} | "
            f"{format_float(row['gen_text_clip'])} | {format_float(row['orig_gen_clip'])} | "
            f"{format_float(row['orig_text_vclip'])} | {format_float(row['gen_text_vclip'])} | "
            f"{format_float(row['orig_gen_vclip'])} |"
        )
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def mean_of(rows: list[dict], key: str) -> float:
    if not rows:
        return float("nan")
    return float(sum(row[key] for row in rows) / len(rows))


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    items = list_eval_items(args.orig_dir, args.gen_dir, args.caption_dir)
    if not items:
        raise SystemExit("未找到可对齐的 原视频 + 生成视频 + 文本 样本")

    print(f"找到可评测样本数: {len(items)}", flush=True)
    clip_processor, clip_model, vclip_processor, vclip_model = build_clip_models(
        args.device, args.clip_model, args.vclip_model
    )

    rows = []
    for item in items:
        sample_id = item["sample_id"]
        caption = read_text(item["caption_path"])
        orig_frames = sample_video_frames(item["orig_path"], args.sample_frames)
        gen_frames = sample_video_frames(item["gen_path"], args.sample_frames)

        clip_text = get_clip_text_feature(caption, clip_processor, clip_model, args.device)
        clip_orig = get_clip_video_feature(orig_frames, clip_processor, clip_model, args.device)
        clip_gen = get_clip_video_feature(gen_frames, clip_processor, clip_model, args.device)

        vclip_text = get_vclip_text_feature(caption, vclip_processor, vclip_model, args.device)
        vclip_orig = get_vclip_video_feature(orig_frames, vclip_processor, vclip_model, args.device)
        vclip_gen = get_vclip_video_feature(gen_frames, vclip_processor, vclip_model, args.device)

        row = {
            "sample_id": sample_id,
            "gen_name": item["gen_name"],
            "orig_text_clip": cosine_similarity(clip_orig, clip_text),
            "gen_text_clip": cosine_similarity(clip_gen, clip_text),
            "orig_gen_clip": cosine_similarity(clip_orig, clip_gen),
            "orig_text_vclip": cosine_similarity(vclip_orig, vclip_text),
            "gen_text_vclip": cosine_similarity(vclip_gen, vclip_text),
            "orig_gen_vclip": cosine_similarity(vclip_orig, vclip_gen),
        }
        rows.append(row)
        print(
            f"[{sample_id}] {item['gen_name']} "
            f"CLIP(原文={row['orig_text_clip']:.4f}, 生文={row['gen_text_clip']:.4f}, 原生={row['orig_gen_clip']:.4f}) "
            f"VCLIP(原文={row['orig_text_vclip']:.4f}, 生文={row['gen_text_vclip']:.4f}, 原生={row['orig_gen_vclip']:.4f})",
            flush=True,
        )

    rows.sort(key=lambda x: (int(x["sample_id"]), x["gen_name"]))

    csv_path = args.output_dir / "clip_vclip_results.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "sample_id",
                "gen_name",
                "orig_text_clip",
                "gen_text_clip",
                "orig_gen_clip",
                "orig_text_vclip",
                "gen_text_vclip",
                "orig_gen_vclip",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "count": len(rows),
        "orig_text_clip_mean": mean_of(rows, "orig_text_clip"),
        "gen_text_clip_mean": mean_of(rows, "gen_text_clip"),
        "orig_gen_clip_mean": mean_of(rows, "orig_gen_clip"),
        "orig_text_vclip_mean": mean_of(rows, "orig_text_vclip"),
        "gen_text_vclip_mean": mean_of(rows, "gen_text_vclip"),
        "orig_gen_vclip_mean": mean_of(rows, "orig_gen_vclip"),
    }

    summary_path = args.output_dir / "评测汇总.md"
    write_markdown_summary(summary_path, rows, summary)

    print(f"CSV 已保存: {csv_path}", flush=True)
    print(f"汇总已保存: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
