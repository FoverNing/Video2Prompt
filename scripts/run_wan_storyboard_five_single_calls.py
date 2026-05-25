from pathlib import Path
import subprocess
import sys

from project_paths import SCRIPTS_DIR, V100_STORYBOARD_DIR

SCRIPT_PATH = SCRIPTS_DIR / "run_wan_storyboard_shortfilm.py"
STORY_DIR = V100_STORYBOARD_DIR
LIMIT = 5


def main() -> None:
    print("该脚本已退化为兼容入口，批量短片能力已合并到 run_wan_storyboard_shortfilm.py", flush=True)
    cmd = [
        sys.executable,
        str(SCRIPT_PATH),
        "--story-dir",
        str(STORY_DIR),
        "--limit",
        str(LIMIT),
        "--steps",
        "50",
        "--guidance-scale",
        "6.0",
        "--height",
        "480",
        "--width",
        "832",
        "--num-frames",
        "81",
        "--fps",
        "15",
    ]
    subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
