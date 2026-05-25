import argparse
import re
from pathlib import Path

from wan_storyboard_lib import StoryConfig, build_pipeline, check_model_files, generate_story
from project_paths import (
    V100_CAPTION_DIR,
    V100_GENERATED_FROM_CAPTION_STORYBOARD_DIR,
    V100_GENERATED_FROM_CAPTION_VIDEO_DIR,
)


CAPTION_DIR = V100_CAPTION_DIR
STORYBOARD_ROOT = V100_GENERATED_FROM_CAPTION_STORYBOARD_DIR
VIDEO_ROOT = V100_GENERATED_FROM_CAPTION_VIDEO_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="根据 v100 caption 用 Wan2.1 生成 15 秒三分镜视频")
    parser.add_argument("--caption-dir", type=Path, default=CAPTION_DIR)
    parser.add_argument("--storyboard-root", type=Path, default=STORYBOARD_ROOT)
    parser.add_argument("--video-root", type=Path, default=VIDEO_ROOT)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--start-index", type=int, default=0, help="按排序后的 caption 列表跳过前 N 个。")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def split_caption_into_scenes(text: str) -> list[str]:
    normalized = text.replace("\r\n", "\n").strip()

    numbered = re.findall(
        r"(?:^|\n)\s*\d+\.\s*\*\*Scene\s*\d+\*\*:\s*(.+?)(?=(?:\n\s*\d+\.\s*\*\*Scene\s*\d+\*\*:)|\Z)",
        normalized,
        flags=re.IGNORECASE | re.DOTALL,
    )
    if len(numbered) >= 3:
        return [re.sub(r"\s+", " ", part).strip() for part in numbered[:3]]

    paragraphs = [re.sub(r"\s+", " ", part).strip() for part in normalized.split("\n\n") if part.strip()]
    filtered = [part for part in paragraphs if not part.lower().startswith("each scene emphasizes")]
    if len(filtered) >= 3:
        return filtered[:3]

    if len(paragraphs) >= 3:
        return paragraphs[:3]

    raise ValueError("caption 无法拆分为 3 个分镜")


def build_scene_prompt(scene_text: str, scene_index: int) -> str:
    cinematic_suffix = (
        " cinematic video, coherent motion, subject consistency, natural lighting, detailed environment, "
        "stable composition, realistic texture, no subtitles, no watermark"
    )
    return f"Scene {scene_index}: {scene_text}{cinematic_suffix}"


def collect_caption_files(caption_dir: Path) -> list[Path]:
    return sorted(path for path in caption_dir.glob("*.txt") if path.is_file())


def build_config_from_caption(path: Path, args: argparse.Namespace) -> StoryConfig:
    caption_text = path.read_text(encoding="utf-8").strip()
    scenes = split_caption_into_scenes(caption_text)
    return StoryConfig(
        story_name=path.stem,
        scenes=[
            {"title": f"分镜{i}", "prompt": build_scene_prompt(scene, i)}
            for i, scene in enumerate(scenes, start=1)
        ],
        steps=args.steps,
        guidance_scale=args.guidance_scale,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        fps=args.fps,
        seed=args.seed,
    )


def main() -> None:
    args = parse_args()
    missing = check_model_files()
    if missing:
        print("模型文件不完整，缺少以下文件：", flush=True)
        for rel in missing:
            print(f"- {rel}", flush=True)
        raise SystemExit(2)

    caption_files = collect_caption_files(args.caption_dir)
    if args.start_index > 0:
        caption_files = caption_files[args.start_index :]
    if args.limit > 0:
        caption_files = caption_files[: args.limit]
    if not caption_files:
        raise SystemExit(f"未找到 caption 文件：{args.caption_dir}")

    pipe, device = build_pipeline()
    for idx, caption_file in enumerate(caption_files, start=1):
        print(f"===== 开始第 {idx}/{len(caption_files)} 部：{caption_file.stem} =====", flush=True)
        config = build_config_from_caption(caption_file, args)
        generate_story(
            pipe=pipe,
            device=device,
            config=config,
            storyboard_root=args.storyboard_root,
            video_root=args.video_root,
            force=args.force,
        )
        print(f"===== 完成第 {idx}/{len(caption_files)} 部：{caption_file.stem} =====", flush=True)


if __name__ == "__main__":
    main()
