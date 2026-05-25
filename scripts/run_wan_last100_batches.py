import argparse
import subprocess
import sys
from pathlib import Path

from project_paths import SCRIPTS_DIR, VIDEO200_WAN_OUTPUT_DIR

SCRIPT_PATH = SCRIPTS_DIR / "run_wan_batch_last100.py"
LOG_PATH = VIDEO200_WAN_OUTPUT_DIR / "批量生成日志_steps30_分批.txt"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="按 10 条一批运行 Wan 后 100 条视频生成任务")
    parser.add_argument("--start-index", type=int, default=100, help="排序后的起始索引，默认 100。")
    parser.add_argument("--total", type=int, default=100, help="总任务数，默认 100。")
    parser.add_argument("--batch-size", type=int, default=10, help="每批数量，默认 10。")
    parser.add_argument("--steps", type=int, default=30, help="每条视频的推理步数。")
    parser.add_argument("--guidance-scale", type=float, default=6.0, help="引导系数。")
    return parser.parse_args()


def log(message: str) -> None:
    print(message, flush=True)


def run_batch(start_index: int, total: int, batch_size: int, steps: int, guidance_scale: float) -> None:
    cmd = [
        sys.executable,
        "-u",
        str(SCRIPT_PATH),
        "--start-index",
        str(start_index),
        "--limit",
        str(total),
        "--batch-size",
        str(batch_size),
        "--steps",
        str(steps),
        "--guidance-scale",
        str(guidance_scale),
        "--log-path",
        str(LOG_PATH),
        "--clear-log",
    ]
    log("该脚本已退化为兼容入口，实际批次逻辑已合并到 run_wan_batch_last100.py")
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    run_batch(args.start_index, args.total, args.batch_size, args.steps, args.guidance_scale)


if __name__ == "__main__":
    main()
