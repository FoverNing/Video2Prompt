from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import imageio_ffmpeg
import torch
from diffusers import WanPipeline
from diffusers.utils import export_to_video

from wan_model_lib import NEGATIVE_PROMPT, build_pipeline as build_wan_pipeline, check_model_files as check_wan_model_files
from project_paths import V100_GENERATED_STORYBOARD_DIR, V100_STORYBOARD_DIR


STORYBOARD_ROOT = V100_STORYBOARD_DIR
VIDEO_ROOT = V100_GENERATED_STORYBOARD_DIR


@dataclass
class StoryConfig:
    story_name: str
    scenes: list[dict[str, str]]
    steps: int = 50
    guidance_scale: float = 6.0
    height: int = 480
    width: int = 832
    num_frames: int = 81
    fps: int = 15
    seed: int = 2026


def check_model_files() -> list[str]:
    return check_wan_model_files()


def build_pipeline() -> tuple[WanPipeline, str]:
    return build_wan_pipeline()


def sanitize_name(value: str) -> str:
    cleaned = []
    for ch in value.strip():
        if ch.isalnum() or ch in {"-", "_"}:
            cleaned.append(ch)
        elif "\u4e00" <= ch <= "\u9fff":
            cleaned.append(ch)
        elif ch in {" ", "　"}:
            cleaned.append("_")
    result = "".join(cleaned).strip("_")
    return result or "未命名短片"


def concat_videos(video_paths: list[Path], output_path: Path) -> None:
    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()
    list_path = output_path.with_suffix(".txt")
    list_path.write_text(
        "\n".join([f"file '{path.as_posix()}'" for path in video_paths]),
        encoding="utf-8",
    )

    import subprocess

    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(list_path),
        "-c",
        "copy",
        str(output_path),
    ]
    subprocess.run(cmd, check=True)


def inspect_video(path: Path) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(str(path))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return frames, fps, width, height


def write_storyboard_file(storyboard_path: Path, config: StoryConfig) -> Path:
    lines = [
        f"项目名称：{config.story_name}",
        "",
        "生成参数：",
        f"- steps: {config.steps}",
        f"- guidance_scale: {config.guidance_scale}",
        f"- 分辨率: {config.width}x{config.height}",
        f"- 帧数: {config.num_frames}",
        f"- 帧率: {config.fps}",
        f"- 随机种子基值: {config.seed}",
        "",
        "分镜剧本：",
    ]
    for idx, scene in enumerate(config.scenes, start=1):
        lines.append(f"{idx}. {scene['title']}")
        lines.append(scene["prompt"])
        lines.append("")
    storyboard_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")
    return storyboard_path


def parse_storyboard_text_file(path: Path) -> StoryConfig:
    lines = [line.rstrip("\n") for line in path.read_text(encoding="utf-8").splitlines()]

    story_name = path.stem
    scenes: list[dict[str, str]] = []
    current_title = None
    current_prompt_lines: list[str] = []

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("项目名称："):
            story_name = line.split("：", 1)[1].strip() or story_name
            continue
        if line.startswith("生成参数：") or line.startswith("分镜剧本："):
            continue
        if line.startswith("- "):
            continue
        if line[0].isdigit() and ". " in line:
            if current_title and current_prompt_lines:
                scenes.append(
                    {
                        "title": current_title,
                        "prompt": "".join(current_prompt_lines).strip(),
                    }
                )
            current_title = line.split(". ", 1)[1].strip()
            current_prompt_lines = []
            continue
        if current_title:
            current_prompt_lines.append(line)

    if current_title and current_prompt_lines:
        scenes.append(
            {
                "title": current_title,
                "prompt": "".join(current_prompt_lines).strip(),
            }
        )

    if not scenes:
        raise ValueError(f"剧本文件中未解析出有效分镜：{path}")

    return StoryConfig(story_name=story_name, scenes=scenes)


def collect_storyboard_files(input_dir: Path) -> list[Path]:
    return sorted(path for path in input_dir.glob("*.txt") if path.is_file())


def generate_story(
    pipe: WanPipeline,
    device: str,
    config: StoryConfig,
    storyboard_root: Path = STORYBOARD_ROOT,
    video_root: Path = VIDEO_ROOT,
    force: bool = False,
) -> dict[str, Any]:
    story_name = sanitize_name(config.story_name)
    storyboard_path = storyboard_root / f"{story_name}.txt"
    output_dir = video_root / story_name / f"steps{config.steps}_scale{config.guidance_scale:.1f}"

    storyboard_root.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    storyboard_path = write_storyboard_file(storyboard_path, config)
    print(f"剧本已保存: {storyboard_path}", flush=True)

    video_paths: list[Path] = []
    for idx, scene in enumerate(config.scenes, start=1):
        output_path = output_dir / f"scene_{idx}.mp4"
        if output_path.exists() and output_path.stat().st_size > 0 and not force:
            print(f"跳过已存在分镜: {output_path}", flush=True)
            video_paths.append(output_path)
            continue
        print(f"{config.story_name} | {scene['title']}", flush=True)
        generator = torch.Generator(device=device).manual_seed(config.seed + idx)
        frames = pipe(
            prompt=scene["prompt"],
            negative_prompt=NEGATIVE_PROMPT,
            height=config.height,
            width=config.width,
            num_frames=config.num_frames,
            num_inference_steps=config.steps,
            guidance_scale=config.guidance_scale,
            generator=generator,
        ).frames[0]
        export_to_video(frames, str(output_path), fps=config.fps)
        print(f"已保存: {output_path}", flush=True)
        video_paths.append(output_path)

    merged_path = output_dir / "shortfilm_3scene.mp4"
    if merged_path.exists() and merged_path.stat().st_size > 0 and not force:
        print(f"跳过已存在成片: {merged_path}", flush=True)
    else:
        concat_videos(video_paths, merged_path)
        print(f"已合并成片: {merged_path}", flush=True)

    stats = []
    for path in video_paths + [merged_path]:
        frames, fps, width, height = inspect_video(path)
        print(f"{path.name}: frames={frames}, fps={fps}, size={width}x{height}", flush=True)
        stats.append(
            {
                "path": path,
                "frames": frames,
                "fps": fps,
                "width": width,
                "height": height,
            }
        )

    return {
        "story_name": config.story_name,
        "output_dir": output_dir,
        "storyboard_path": storyboard_path,
        "videos": video_paths,
        "merged_path": merged_path,
        "stats": stats,
    }
