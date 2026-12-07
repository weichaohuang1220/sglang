"""Send one chat completion to a running server and save what came back."""

import argparse
import json
import time

import requests

PROMPT = "What is 2 + 3? Answer with one number."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()

    payload = {
        "model": args.model,
        "messages": [{"role": "user", "content": PROMPT}],
        "temperature": 0,
        "max_tokens": 16,
    }
    record = {"prompt": PROMPT, "payload": payload}
    started = time.time()
    try:
        response = requests.post(
            f"{args.base_url}/v1/chat/completions", json=payload, timeout=120
        )
        record["status"] = response.status_code
        try:
            body = response.json()
            record["content"] = body["choices"][0]["message"]["content"]
            record["usage"] = body.get("usage")
        except Exception:
            record["body"] = response.text[:500]
    except Exception as error:
        record["error"] = repr(error)
    record["seconds"] = round(time.time() - started, 2)
    with open(args.out, "w") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    print(f"chat: status={record.get('status')} content={record.get('content')!r} error={record.get('error')}")


if __name__ == "__main__":
    main()
