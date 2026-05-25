from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPTS_DIR = REPO_ROOT / "scripts"
MODEL_DIR = REPO_ROOT / "model"
VIDEO200_DIR = REPO_ROOT / "video-200"
V100_DIR = REPO_ROOT / "v100"

VIDEO200_WATERMARK_DIR = VIDEO200_DIR / "water_mark_out"
VIDEO200_WAN_OUTPUT_DIR = VIDEO200_DIR / "wan_out_last100"
VIDEO200_CAPTION_DIR = VIDEO200_DIR / "captions_qwen"
VIDEO200_EVAL_DIR = VIDEO200_DIR / "eval_results"

V100_CAPTION_DIR = V100_DIR / "caption"
V100_STORYBOARD_DIR = V100_DIR / "storyboards"
V100_GENERATED_STORYBOARD_DIR = V100_DIR / "generated_videos" / "storyboard_shortfilm"
V100_GENERATED_FROM_CAPTION_STORYBOARD_DIR = V100_DIR / "generated_from_caption" / "storyboards"
V100_GENERATED_FROM_CAPTION_VIDEO_DIR = V100_DIR / "generated_from_caption" / "videos"

QWEN_MODEL_DIR = MODEL_DIR / "Qwen2.5-VL-7B-Instruct"
WAN_MODEL_DIR = MODEL_DIR / "Wan2.1-T2V-1.3B"
CLIP_MODEL_DIR = MODEL_DIR / "clip-vit-base-patch32"
XCLIP_MODEL_DIR = MODEL_DIR / "xclip-base-patch32"
