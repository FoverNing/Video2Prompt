import argparse
from pathlib import Path

import torch
from diffusers.utils import export_to_video

from project_paths import SCRIPTS_DIR
from wan_model_lib import NEGATIVE_PROMPT, build_pipeline, check_model_files


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Minimal local Wan2.1 Diffusers run")
    parser.add_argument(
        "--prompt",
        default="A cat walks on the grass, realistic",
        help="Prompt for video generation.",
    )
    parser.add_argument(
        "--output",
        default=str(SCRIPTS_DIR / "wan_min_output.mp4"),
        help="Output mp4 path.",
    )
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num-frames", type=int, default=81)
    parser.add_argument("--steps", type=int, default=20)
    parser.add_argument("--guidance-scale", type=float, default=5.0)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()

def main() -> None:
    args = parse_args()

    missing = check_model_files()
    if missing:
        print("Model is not fully downloaded yet. Missing files:")
        for rel in missing:
            print(f" - {rel}")
        raise SystemExit(2)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = torch.Generator(device=device).manual_seed(args.seed)

    print("Loading pipeline...")
    pipe, _ = build_pipeline()

    print("Generating video...")
    frames = pipe(
        prompt=args.prompt,
        negative_prompt=NEGATIVE_PROMPT,
        height=args.height,
        width=args.width,
        num_frames=args.num_frames,
        num_inference_steps=args.steps,
        guidance_scale=args.guidance_scale,
        generator=generator,
    ).frames[0]

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    export_to_video(frames, str(output_path), fps=15)
    print(f"Saved to: {output_path}")


if __name__ == "__main__":
    main()
