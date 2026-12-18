"""Run Qwen3-VL-8B-Instruct on one driving video."""

import argparse
import json
from pathlib import Path

import torch
from qwen_vl_utils import process_vision_info
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen3VLForConditionalGeneration


def load_model(model_path):
    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    quantization = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    model = Qwen3VLForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        dtype=torch.bfloat16,
        quantization_config=quantization,
        device_map={"": 0},
    ).eval()
    return processor, model


def predict(processor, model, video, instruction, max_new_tokens):
    messages = [{"role": "user", "content": [
        {"type": "video", "video": str(video.resolve()), "nframes": 8,
         "max_pixels": 384 * 384},
        {"type": "text", "text": instruction},
    ]}]
    prompt = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    images, video_inputs, video_kwargs = process_vision_info(
        messages, image_patch_size=16, return_video_kwargs=True, return_video_metadata=True,
    )
    videos, metadata = zip(*video_inputs)
    inputs = processor(
        text=[prompt], images=images, videos=list(videos), video_metadata=list(metadata),
        return_tensors="pt", do_resize=False, **video_kwargs,
    ).to(model.device)
    with torch.inference_mode():
        output = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    caption = processor.batch_decode(
        output[:, inputs.input_ids.shape[1]:], skip_special_tokens=True,
    )[0].strip()
    return caption


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--model", default=str(root / "models" / "Qwen3-VL-8B-Instruct"))
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt", default=(
        "Describe the visible action of the ego vehicle in one short English sentence."
    ))
    prompts.add_argument("--prompt-file", type=Path)
    parser.add_argument("--max-new-tokens", type=int, default=40)
    args = parser.parse_args()
    if args.max_new_tokens < 1:
        parser.error("--max-new-tokens must be positive.")
    if args.prompt_file:
        try:
            args.prompt = args.prompt_file.read_text(encoding="utf-8-sig").strip()
        except (OSError, UnicodeError) as exc:
            parser.error(str(exc))
        if not args.prompt:
            parser.error("The prompt file is empty.")
    if not args.video.is_file():
        parser.error(f"Video file does not exist: {args.video}")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this 4-bit deployment.")

    processor, model = load_model(args.model)
    caption = predict(processor, model, args.video, args.prompt, args.max_new_tokens)
    print(json.dumps({"video": str(args.video), "prediction": caption}, ensure_ascii=False))


if __name__ == "__main__":
    main()
