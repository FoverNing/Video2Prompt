import argparse
import csv
import json
import math
import re
from pathlib import Path

import cv2
import numpy as np
import torch

from project_paths import VIDEO200_EVAL_DIR, VIDEO200_WAN_OUTPUT_DIR, VIDEO200_WATERMARK_DIR

DEFAULT_ORIG_DIR = VIDEO200_WATERMARK_DIR
DEFAULT_GEN_DIR = VIDEO200_WAN_OUTPUT_DIR
DEFAULT_OUTPUT_DIR = VIDEO200_EVAL_DIR / "stream"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="将原视频与生成视频转换为 STREAM 所需的 npy 数据集，并计算 STREAM-T / STREAM-F / STREAM-D。"
    )
    parser.add_argument("--orig-dir", type=Path, default=DEFAULT_ORIG_DIR)
    parser.add_argument("--gen-dir", type=Path, default=DEFAULT_GEN_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--num-frames", type=int, default=16, help="每个视频均匀采样的帧数，需与 STREAM(num_frame=...) 一致")
    parser.add_argument(
        "--model",
        type=str,
        default="dinov2",
        choices=["swav", "dinov2"],
        help="STREAM 官方支持的特征骨干；首次运行可能通过 torch.hub 下载权重",
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit", type=int, default=0, help="仅处理前 N 条对齐样本；0 表示处理全部")
    parser.add_argument("--resize-width", type=int, default=0, help="导出到 npy 前统一缩放宽度；0 表示保持原始宽度")
    parser.add_argument("--resize-height", type=int, default=0, help="导出到 npy 前统一缩放高度；0 表示保持原始高度")
    parser.add_argument("--overwrite-prepared", action="store_true", help="覆盖已生成的 npy 缓存")
    parser.add_argument("--prepare-only", action="store_true", help="只做 mp4 -> npy 预处理，不执行 STREAM 打分")
    return parser.parse_args()


def extract_numeric_id(path: Path) -> str | None:
    match = re.match(r"(\d+)", path.stem)
    return match.group(1) if match else None


def list_eval_items(orig_dir: Path, gen_dir: Path, limit: int = 0) -> list[dict]:
    orig_map = {p.stem: p for p in orig_dir.glob("*.mp4")}
    items = []
    for gen_path in sorted(gen_dir.glob("*.mp4")):
        sample_id = extract_numeric_id(gen_path)
        if not sample_id:
            continue
        orig_path = orig_map.get(sample_id)
        if not orig_path:
            continue
        items.append(
            {
                "sample_id": sample_id,
                "orig_path": orig_path,
                "gen_path": gen_path,
            }
        )
    if limit > 0:
        items = items[:limit]
    return items


def sample_video_frames(
    video_path: Path,
    num_frames: int,
    resize_width: int = 0,
    resize_height: int = 0,
) -> np.ndarray:
    cap = cv2.VideoCapture(str(video_path))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        cap.release()
        raise RuntimeError(f"无法读取视频帧数: {video_path}")

    indices = np.linspace(0, max(frame_count - 1, 0), num=num_frames, dtype=int)
    wanted = set(int(i) for i in indices.tolist())
    frames: list[np.ndarray] = []
    current = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if current in wanted:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            if resize_width > 0 and resize_height > 0:
                rgb = cv2.resize(rgb, (resize_width, resize_height), interpolation=cv2.INTER_AREA)
            frames.append(rgb.astype(np.uint8))
        current += 1
        if len(frames) >= len(wanted):
            break

    cap.release()

    if not frames:
        raise RuntimeError(f"未能从视频中采样到帧: {video_path}")

    while len(frames) < num_frames:
        frames.append(frames[-1].copy())

    return np.stack(frames[:num_frames], axis=0).astype(np.uint8)


def ensure_stream_installed():
    try:
        from stream import STREAM  # noqa: F401
    except ImportError as exc:
        raise SystemExit(
            "未找到 `stream` 包，请先执行 `python -m pip install v-stream`，然后重试。"
        ) from exc


def prepare_npy_datasets(
    items: list[dict],
    output_dir: Path,
    num_frames: int,
    resize_width: int,
    resize_height: int,
    overwrite_prepared: bool,
) -> tuple[Path, Path, Path]:
    prepared_root = output_dir / "prepared"
    real_dir = prepared_root / "real"
    fake_dir = prepared_root / "fake"
    real_dir.mkdir(parents=True, exist_ok=True)
    fake_dir.mkdir(parents=True, exist_ok=True)

    metadata_path = output_dir / "prepared_metadata.csv"

    with metadata_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["index", "sample_id", "orig_video", "gen_video", "real_npy", "fake_npy"],
        )
        writer.writeheader()

        for index, item in enumerate(items):
            real_name = f"vid_{index:05d}.npy"
            fake_name = f"vid_{index:05d}.npy"
            real_npy_path = real_dir / real_name
            fake_npy_path = fake_dir / fake_name

            if overwrite_prepared or not real_npy_path.exists():
                real_frames = sample_video_frames(
                    item["orig_path"],
                    num_frames=num_frames,
                    resize_width=resize_width,
                    resize_height=resize_height,
                )
                np.save(real_npy_path, real_frames)

            if overwrite_prepared or not fake_npy_path.exists():
                fake_frames = sample_video_frames(
                    item["gen_path"],
                    num_frames=num_frames,
                    resize_width=resize_width,
                    resize_height=resize_height,
                )
                np.save(fake_npy_path, fake_frames)

            writer.writerow(
                {
                    "index": index,
                    "sample_id": item["sample_id"],
                    "orig_video": str(item["orig_path"]),
                    "gen_video": str(item["gen_path"]),
                    "real_npy": str(real_npy_path),
                    "fake_npy": str(fake_npy_path),
                }
            )

    return real_dir, fake_dir, metadata_path


def save_feature_arrays(
    output_dir: Path,
    real_skewness,
    fake_skewness,
    real_mean_signal,
    fake_mean_signal,
) -> None:
    feature_dir = output_dir / "features"
    feature_dir.mkdir(parents=True, exist_ok=True)
    np.save(feature_dir / "real_skewness.npy", real_skewness.cpu().numpy())
    np.save(feature_dir / "fake_skewness.npy", fake_skewness.cpu().numpy())
    np.save(feature_dir / "real_mean_signal.npy", real_mean_signal.cpu().numpy())
    np.save(feature_dir / "fake_mean_signal.npy", fake_mean_signal.cpu().numpy())


def format_float(value: float) -> str:
    if math.isnan(value):
        return "nan"
    return f"{value:.6f}"


def write_markdown_summary(output_path: Path, summary: dict) -> None:
    resize_text = "保持原始分辨率"
    if summary["resize_width"] > 0 and summary["resize_height"] > 0:
        resize_text = f"{summary['resize_width']}x{summary['resize_height']}"

    lines = [
        "# STREAM 评测结果",
        "",
        "## 说明",
        "",
        "- `STREAM-T`：衡量生成视频集合与原视频集合在时间频域统计上的接近程度",
        "- `STREAM-F`：生成集合对原集合的 precision 型覆盖情况",
        "- `STREAM-D`：生成集合对原集合的 recall 型覆盖情况",
        "",
        "## 运行配置",
        "",
        f"- 原视频目录：`{summary['orig_dir']}`",
        f"- 生成视频目录：`{summary['gen_dir']}`",
        f"- 对齐样本数：{summary['count']}",
        f"- 每视频采样帧数：{summary['num_frames']}",
        f"- 导出分辨率：{resize_text}",
        f"- STREAM 骨干模型：`{summary['model']}`",
        f"- 设备：`{summary['device']}`",
        "",
        "## 指标结果",
        "",
        f"- STREAM-T：{format_float(summary['stream_t'])}",
        f"- STREAM-F：{format_float(summary['stream_f'])}",
        f"- STREAM-D：{format_float(summary['stream_d'])}",
        "",
        "## 产物",
        "",
        f"- 对齐清单：`{summary['metadata_path']}`",
        f"- JSON 汇总：`{summary['json_path']}`",
        f"- 特征缓存目录：`{summary['feature_dir']}`",
        "",
        "## 备注",
        "",
        "- 当前脚本按生成视频逐条对齐原视频；若同一原视频存在多个生成版本，会在真实集合中重复对应条目。",
        "- STREAM 官方实现要求输入为 `vid_00000.npy` 这类 `(f, h, w, c)` 的 `uint8` 视频数组；本脚本已自动完成转换。",
    ]
    output_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    ensure_stream_installed()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    items = list_eval_items(args.orig_dir, args.gen_dir, limit=args.limit)
    if not items:
        raise SystemExit("未找到可对齐的 原视频 + 生成视频 样本")

    print(f"找到可评测样本数: {len(items)}", flush=True)
    real_dir, fake_dir, metadata_path = prepare_npy_datasets(
        items=items,
        output_dir=args.output_dir,
        num_frames=args.num_frames,
        resize_width=args.resize_width,
        resize_height=args.resize_height,
        overwrite_prepared=args.overwrite_prepared,
    )
    print(f"已完成 npy 预处理: {real_dir} / {fake_dir}", flush=True)

    if args.prepare_only:
        print("已启用 --prepare-only，跳过 STREAM 指标计算。", flush=True)
        return

    from stream import STREAM

    print(
        f"开始计算 STREAM 指标，model={args.model}, num_frames={args.num_frames}, device={args.device}",
        flush=True,
    )
    evaluator = STREAM(num_frame=args.num_frames, model=args.model)
    real_skewness, real_mean_signal = evaluator.calculate_skewness(
        str(real_dir), device=args.device, batch_size=args.batch_size, num_workers=args.num_workers
    )
    fake_skewness, fake_mean_signal = evaluator.calculate_skewness(
        str(fake_dir), device=args.device, batch_size=args.batch_size, num_workers=args.num_workers
    )

    stream_t = float(evaluator.stream_T(fake_skewness, real_skewness))
    stream_s = evaluator.stream_S(fake_mean_signal, real_mean_signal)
    stream_f = float(stream_s["stream_F"])
    stream_d = float(stream_s["stream_D"])

    save_feature_arrays(args.output_dir, real_skewness, fake_skewness, real_mean_signal, fake_mean_signal)

    summary = {
        "orig_dir": str(args.orig_dir),
        "gen_dir": str(args.gen_dir),
        "count": len(items),
        "num_frames": args.num_frames,
        "resize_width": args.resize_width,
        "resize_height": args.resize_height,
        "model": args.model,
        "device": args.device,
        "stream_t": stream_t,
        "stream_f": stream_f,
        "stream_d": stream_d,
        "metadata_path": str(metadata_path),
        "feature_dir": str(args.output_dir / "features"),
    }

    json_path = args.output_dir / "stream_results.json"
    summary["json_path"] = str(json_path)
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    markdown_path = args.output_dir / "评测汇总.md"
    write_markdown_summary(markdown_path, summary)

    print(f"STREAM-T: {stream_t:.6f}", flush=True)
    print(f"STREAM-F: {stream_f:.6f}", flush=True)
    print(f"STREAM-D: {stream_d:.6f}", flush=True)
    print(f"结果已写入: {json_path}", flush=True)
    print(f"汇总已写入: {markdown_path}", flush=True)


if __name__ == "__main__":
    main()
