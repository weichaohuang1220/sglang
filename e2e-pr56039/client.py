"""Requests for the PR #56039 end-to-end check (issue #55702).

Sends, to an already running SGLang server:

  generate_ids_literal  /generate, input_ids + one image; the user text holds the
                        literal string "<image>" (the request from the issue)
  generate_ids_control  same, with "[image]" instead of "<image>"
  chat_text_literal     /v1/chat/completions with the same content; this is the
                        text path, kept for context only
  chat_text_control     /v1/chat/completions without the literal

and writes status codes and bodies to a JSON file.
"""

import argparse
import base64
import io
import json
import sys
import time

import requests
from PIL import Image, ImageDraw
from transformers import AutoTokenizer

LITERAL_TEXT = (
    "What colour is the square? Answer in one short sentence. "
    "Note: the string <image> in this sentence is plain text, not a picture."
)
CONTROL_TEXT = LITERAL_TEXT.replace("<image>", "[image]")
MAX_NEW_TOKENS = 32


def make_image_data_uri() -> str:
    image = Image.new("RGB", (224, 224), "white")
    ImageDraw.Draw(image).rectangle([56, 56, 168, 168], fill=(220, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


def render_prompt_ids(tokenizer, text: str):
    messages = [
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}
    ]
    try:
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
        rendered_by = "tokenizer.apply_chat_template"
    except Exception as error:  # the template file can be processor-only
        prompt = (
            "<|im_start|>user\n<|vision_start|><|image_pad|><|vision_end|>"
            f"{text}<|im_end|>\n<|im_start|>assistant\n"
        )
        rendered_by = f"manual ChatML (apply_chat_template failed: {error})"
    ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    return prompt, ids, rendered_by


def post(url: str, payload: dict) -> dict:
    started = time.time()
    try:
        response = requests.post(url, json=payload, timeout=300)
    except Exception as error:
        return {"status": None, "error": repr(error)}
    result = {"status": response.status_code, "seconds": round(time.time() - started, 2)}
    try:
        body = response.json()
    except ValueError:
        body = response.text
    result["body"] = body
    return result


def summarize(endpoint: str, result: dict) -> dict:
    body = result.get("body")
    summary = {"status": result.get("status"), "seconds": result.get("seconds")}
    if result.get("status") == 200 and isinstance(body, dict):
        if endpoint == "/generate":
            summary["output_text"] = body.get("text")
            meta = body.get("meta_info", {})
            summary["prompt_tokens"] = meta.get("prompt_tokens")
            summary["completion_tokens"] = meta.get("completion_tokens")
        else:
            summary["output_text"] = body["choices"][0]["message"]["content"]
            usage = body.get("usage", {})
            summary["prompt_tokens"] = usage.get("prompt_tokens")
            summary["completion_tokens"] = usage.get("completion_tokens")
    else:
        summary["error_body"] = body if body is not None else result.get("error")
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://127.0.0.1:30000")
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--label", default="")
    args = parser.parse_args()

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    image_pad_id = tokenizer.convert_tokens_to_ids("<|image_pad|>")
    image_uri = make_image_data_uri()

    record = {"label": args.label, "model": args.model, "requests": [], "prompts": {}}
    cases = [("literal", LITERAL_TEXT), ("control", CONTROL_TEXT)]
    for case, text in cases:
        prompt, ids, rendered_by = render_prompt_ids(tokenizer, text)
        decoded = tokenizer.decode(ids, skip_special_tokens=False)
        checks = {
            "rendered_by": rendered_by,
            "num_input_ids": len(ids),
            "image_pad_token_id": image_pad_id,
            "image_pad_tokens_in_input_ids": ids.count(image_pad_id),
            "literal_<image>_in_decoded_prompt": decoded.count("<image>"),
            "tokens_of_the_literal": tokenizer.tokenize("<image>"),
        }
        record["prompts"][case] = {"prompt": prompt, "input_ids": ids, **checks}
        assert checks["image_pad_tokens_in_input_ids"] == 1, checks
        assert checks["literal_<image>_in_decoded_prompt"] == (case == "literal"), checks

        payload = {
            "input_ids": ids,
            "image_data": image_uri,
            "sampling_params": {"temperature": 0, "max_new_tokens": MAX_NEW_TOKENS},
        }
        for attempt in range(1, args.repeat + 1):
            result = post(f"{args.base_url}/generate", payload)
            record["requests"].append(
                {
                    "name": f"generate_ids_{case}",
                    "endpoint": "/generate",
                    "attempt": attempt,
                    **summarize("/generate", result),
                }
            )

        chat_payload = {
            "model": args.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": image_uri}},
                        {"type": "text", "text": text},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": MAX_NEW_TOKENS,
        }
        result = post(f"{args.base_url}/v1/chat/completions", chat_payload)
        record["requests"].append(
            {
                "name": f"chat_text_{case}",
                "endpoint": "/v1/chat/completions",
                "attempt": 1,
                **summarize("/v1/chat/completions", result),
            }
        )

    with open(args.out, "w") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    for request in record["requests"]:
        detail = request.get("output_text") or request.get("error_body")
        print(f"{request['name']:<22} #{request['attempt']} -> {request['status']}  {detail!r}"[:260])
    return 0


if __name__ == "__main__":
    sys.exit(main())
