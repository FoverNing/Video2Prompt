import argparse
import math
import subprocess
import sys
from pathlib import Path

import torch
from diffusers.utils import export_to_video

from project_paths import VIDEO200_CAPTION_DIR, VIDEO200_WAN_OUTPUT_DIR

CAPTION_DIR = VIDEO200_CAPTION_DIR
OUTPUT_DIR = VIDEO200_WAN_OUTPUT_DIR
DEFAULT_LOG_PATH = OUTPUT_DIR / "批量生成日志_steps30_分批.txt"

from wan_model_lib import NEGATIVE_PROMPT, build_pipeline, check_model_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="批量生成 captions_qwen 后 100 条视频")
    parser.add_argument("--start-index", type=int, default=100, help="从排序后的第几个样本开始，默认 100 表示后 100 条。")
    parser.add_argument("--limit", type=int, default=100, help="本次最多生成多少条。")
    parser.add_argument("--steps", type=int, default=30, help="推理步数。")
    parser.add_argument("--guidance-scale", type=float, default=5.0, help="引导系数。")
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81, help="81 帧在 15 FPS 下约为 5.4 秒。")
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--single-id", type=int, default=None, help="只生成单个编号，便于测试。")
    parser.add_argument("--force", action="store_true", help="若输出已存在，强制覆盖重新生成。")
    parser.add_argument("--batch-size", type=int, default=0, help="大于 0 时按批次调度子进程运行。")
    parser.add_argument("--log-path", type=Path, default=DEFAULT_LOG_PATH, help="批次模式日志文件。")
    parser.add_argument("--clear-log", action="store_true", help="批次模式开始前清空旧日志。")
    return parser.parse_args()


def load_prompts(start_index: int, limit: int, single_id: int | None) -> list[tuple[int, str]]:
    files = sorted(CAPTION_DIR.glob("*.txt"), key=lambda p: int(p.stem))
    if single_id is not None:
        path = CAPTION_DIR / f"{single_id}.txt"
        if not path.exists():
            raise FileNotFoundError(f"未找到编号 {single_id} 的文本文件: {path}")
        return [(single_id, path.read_text(encoding="utf-8").strip())]

    subset = files[start_index : start_index + limit]
    result = []
    for path in subset:
        result.append((int(path.stem), path.read_text(encoding="utf-8").strip()))
    return result


def log_message(log_path: Path, message: str) -> None:
    print(message, flush=True)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as f:
        f.write(message + "\n")


def run_in_batches(args: argparse.Namespace) -> None:
    if args.single_id is not None:
        raise SystemExit("批次模式不支持与 --single-id 同时使用。")
    if args.batch_size <= 0:
        raise SystemExit("--batch-size 必须大于 0。")

    if args.clear_log and args.log_path.exists():
        args.log_path.unlink()

    total_batches = math.ceil(args.limit / args.batch_size)
    log_message(
        args.log_path,
        f"开始执行批量任务：start_index={args.start_index}，limit={args.limit}，batch_size={args.batch_size}，steps={args.steps}，guidance_scale={args.guidance_scale}",
    )

    for batch_idx, batch_start in enumerate(
        range(args.start_index, args.start_index + args.limit, args.batch_size),
        start=1,
    ):
        batch_limit = min(args.batch_size, args.start_index + args.limit - batch_start)
        cmd = [
            sys.executable,
            "-u",
            str(Path(__file__).resolve()),
            "--start-index",
            str(batch_start),
            "--limit",
            str(batch_limit),
            "--steps",
            str(args.steps),
            "--guidance-scale",
            str(args.guidance_scale),
            "--height",
            str(args.height),
            "--width",
            str(args.width),
            "--num-frames",
            str(args.num_frames),
            "--fps",
            str(args.fps),
            "--seed",
            str(args.seed),
        ]
        if args.force:
            cmd.append("--force")

        log_message(
            args.log_path,
            f"[{batch_idx}/{total_batches}] 开始批次：start_index={batch_start}，limit={batch_limit}",
        )
        subprocess.run(cmd, check=True)
        log_message(
            args.log_path,
            f"[{batch_idx}/{total_batches}] 完成批次：start_index={batch_start}，limit={batch_limit}",
        )

    log_message(args.log_path, "批量任务全部完成")


def main() -> None:
    args = parse_args()
    if args.batch_size > 0:
        run_in_batches(args)
        return

    missing = check_model_files()
    if missing:
        print("模型文件不完整，缺少以下文件：", flush=True)
        for rel in missing:
            print(f"- {rel}", flush=True)
        raise SystemExit(2)

    prompts = load_prompts(args.start_index, args.limit, args.single_id)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f"待处理数量: {len(prompts)}", flush=True)
    pipe, device = build_pipeline()

    for idx, (sample_id, prompt) in enumerate(prompts, start=1):
        output_path = OUTPUT_DIR / f"{sample_id}.mp4"
        if output_path.exists() and output_path.stat().st_size > 0 and not args.force:
            print(f"[{idx}/{len(prompts)}] 跳过已存在: {output_path.name}", flush=True)
            continue

        generator = torch.Generator(device=device).manual_seed(args.seed + sample_id)
        print(f"[{idx}/{len(prompts)}] 开始生成: {sample_id}.mp4", flush=True)
        print(f"Prompt 预览: {prompt[:80].replace(chr(10), ' ')}", flush=True)

        frames = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance_scale,
            generator=generator,
        ).frames[0]

        export_to_video(frames, str(output_path), fps=args.fps)
        print(f"[{idx}/{len(prompts)}] 已保存: {output_path}", flush=True)


if __name__ == "__main__":
    main()
