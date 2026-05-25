import argparse
from pathlib import Path
from wan_storyboard_lib import (
    StoryConfig,
    build_pipeline,
    check_model_files,
    collect_storyboard_files,
    generate_story,
    parse_storyboard_text_file,
)

SCENES = [
    {
        "title": "分镜一：雨夜启程",
        "prompt": (
            "电影感中景，雨夜的未来城市街头，湿漉漉的地面反射霓虹灯。"
            "一名穿深色风衣的年轻信使站在便利店门口，低头看着手里发光的金属盒。"
            "远处车辆缓慢驶过，空气中有细雨和薄雾。镜头稳定，轻微推进，真实电影摄影，细节清晰。"
        ),
    },
    {
        "title": "分镜二：天桥奔跑",
        "prompt": (
            "夜色中的高架天桥，蓝紫色霓虹和城市灯光在玻璃护栏上滑动。"
            "同一名年轻信使抱着发光金属盒沿着天桥快速奔跑，风衣摆动，背景车流形成拖影。"
            "镜头从侧后方跟拍，节奏紧张，电影感动作场面，主体始终清晰。"
        ),
    },
    {
        "title": "分镜三：黎明交付",
        "prompt": (
            "黎明前的高楼天台，天空由深蓝逐渐转为橙色。"
            "年轻信使将发光金属盒交给一位穿白色外套的女子，两人站在城市天际线前。"
            "盒子被打开，柔和金光照亮两人的面部，风轻轻吹动衣摆。镜头缓慢拉远，情绪克制而温暖，电影结尾感。"
        ),
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="生成一个约 15 秒、三分镜的 Wan 短片")
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--guidance-scale", type=float, default=6.0)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--story-name", type=str, default="未来信使三分镜")
    parser.add_argument("--story-file", type=Path, default=None)
    parser.add_argument("--story-dir", type=Path, default=None, help="批量读取目录下全部剧本。")
    parser.add_argument("--limit", type=int, default=0, help="批量模式下最多处理多少份剧本，0 表示全部。")
    return parser.parse_args()


def build_config(args: argparse.Namespace) -> StoryConfig:
    if args.story_file:
        config = parse_storyboard_text_file(args.story_file)
        config.steps = args.steps
        config.guidance_scale = args.guidance_scale
        config.height = args.height
        config.width = args.width
        config.num_frames = args.num_frames
        config.fps = args.fps
        config.seed = args.seed
        return config

    return StoryConfig(
        story_name=args.story_name,
        scenes=SCENES,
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
    if args.story_file and args.story_dir:
        raise SystemExit("--story-file 与 --story-dir 不能同时使用。")

    missing = check_model_files()
    if missing:
        print("模型文件不完整，缺少以下文件：", flush=True)
        for rel in missing:
            print(f"- {rel}", flush=True)
        raise SystemExit(2)

    pipe, device = build_pipeline()
    if args.story_dir:
        story_files = collect_storyboard_files(args.story_dir)
        if args.limit > 0:
            story_files = story_files[: args.limit]
        if not story_files:
            raise SystemExit(f"目录中未找到剧本文件：{args.story_dir}")

        for index, story_file in enumerate(story_files, start=1):
            print(f"===== 开始第 {index}/{len(story_files)} 部：{story_file.stem} =====", flush=True)
            batch_args = argparse.Namespace(**vars(args))
            batch_args.story_file = story_file
            config = build_config(batch_args)
            generate_story(pipe=pipe, device=device, config=config)
            print(f"===== 完成第 {index}/{len(story_files)} 部：{story_file.stem} =====", flush=True)
        return

    config = build_config(args)
    generate_story(pipe=pipe, device=device, config=config)


if __name__ == "__main__":
    main()
