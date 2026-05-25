import json
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from project_paths import QWEN_MODEL_DIR, V100_CAPTION_DIR, V100_GENERATED_STORYBOARD_DIR

MODEL_DIR = str(QWEN_MODEL_DIR)
VIDEO_ROOT = V100_GENERATED_STORYBOARD_DIR
OUTPUT_DIR = V100_CAPTION_DIR
PROMPT = "描述视频内容（英文）"
MAX_NEW_TOKENS = 512


def collect_videos() -> list[tuple[str, Path]]:
    items = []
    for path in sorted(VIDEO_ROOT.glob("*/steps50_scale6.0/shortfilm_3scene.mp4")):
        story_name = path.parent.parent.name
        if story_name == "未来信使三分镜":
            continue
        items.append((story_name, path))
    return items


def build_model():
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_DIR,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        local_files_only=True,
    )
    processor = AutoProcessor.from_pretrained(MODEL_DIR, local_files_only=True)
    return model, processor


def caption_video(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    video_path: Path,
) -> str:
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "video", "video": str(video_path)},
                {"type": "text", "text": PROMPT},
            ],
        }
    ]

    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    image_inputs, video_inputs, video_kwargs = process_vision_info(messages, return_video_kwargs=True)
    if "fps" in video_kwargs and isinstance(video_kwargs["fps"], list):
        video_kwargs["fps"] = video_kwargs["fps"][0]
    inputs = processor(
        text=[text],
        images=image_inputs,
        videos=video_inputs,
        padding=True,
        return_tensors="pt",
        **video_kwargs,
    )
    inputs = inputs.to("cuda")

    generated_ids = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS)
    generated_ids_trimmed = [
        out_ids[len(in_ids) :] for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]
    return output_text.strip()


def main() -> None:
    videos = collect_videos()
    if not videos:
        raise SystemExit("未找到可用于 v100 caption 的 15 秒成片")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    model, processor = build_model()

    index_items = []
    for idx, (story_name, video_path) in enumerate(videos, start=1):
        print(f"[{idx}/{len(videos)}] 正在处理：{story_name}", flush=True)
        caption = caption_video(model, processor, video_path)
        caption_path = OUTPUT_DIR / f"{story_name}.txt"
        caption_path.write_text(caption + "\n", encoding="utf-8")
        index_items.append(
            {
                "story_name": story_name,
                "video_file": str(video_path),
                "caption_file": str(caption_path),
                "caption": caption,
            }
        )
        print(f"已保存：{caption_path}", flush=True)

    (OUTPUT_DIR / "caption_index.json").write_text(
        json.dumps({"items": index_items}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    (OUTPUT_DIR / "caption_summary.json").write_text(
        json.dumps(
            {
                "video_dir": str(VIDEO_ROOT),
                "output_dir": str(OUTPUT_DIR),
                "count": len(index_items),
                "prompt": PROMPT,
                "max_new_tokens": MAX_NEW_TOKENS,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
