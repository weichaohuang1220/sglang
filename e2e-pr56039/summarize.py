"""Collect the per-cell results and server log excerpts into SUMMARY.md."""

import argparse
import json
import re
import subprocess
from pathlib import Path

CELLS = [f"{c}_{l}" for c in ("base", "pr") for l in ("off", "level1", "level2", "level3")]
REQUESTS = [
    "generate_ids_literal",
    "generate_ids_control",
    "chat_text_literal",
    "chat_text_control",
]


def sh(command: str) -> str:
    try:
        return subprocess.run(
            command, shell=True, capture_output=True, text=True, timeout=60
        ).stdout.strip()
    except Exception as error:
        return f"(failed: {error})"


def statuses(record, name):
    found = [r for r in record.get("requests", []) if r["name"] == name]
    return found


def cell_text(found):
    if not found:
        return "n/a"
    codes = [str(r["status"]) for r in found]
    return codes[0] if len(set(codes)) == 1 and len(codes) == 1 else " ".join(codes)


def error_message(request):
    body = request.get("error_body")
    if isinstance(body, dict):
        error = body.get("error", body)
        if isinstance(error, dict):
            return str(error.get("message", error))
        return str(error)
    return str(body)


def log_excerpts(log_path: Path):
    lines = []
    if not log_path.is_file():
        return lines
    receive_shown = 0
    for line in log_path.read_text(errors="replace").splitlines():
        if "Receive: obj=" in line and "input_ids=[" in line and receive_shown < 1:
            # Only the first token-id request; show what the log has for `text`.
            match = re.search(r"text=", line)
            start = match.start() if match else 0
            prefix = line[: line.index("Receive:")] + "Receive: obj=GenerateReqInput(... "
            lines.append(prefix + line[start : start + 230] + " ...")
            receive_shown += 1
        elif "image placeholders" in line or "Mismatch:" in line:
            if len([x for x in lines if "placeholders" in x or "Mismatch" in x]) < 2:
                lines.append(line[:300])
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", default="/root/pr56039")
    args = parser.parse_args()
    work = Path(args.work)
    records = {}
    for cell in CELLS:
        path = work / "results" / f"{cell}.json"
        if path.is_file():
            records[cell] = json.loads(path.read_text())

    out = []
    out.append("# End-to-end check for PR #56039 (issue #55702)\n")
    out.append("## Environment\n")
    out.append("```")
    out.append(sh("nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader"))
    out.append(sh("nvidia-smi | grep -o 'CUDA Version: [0-9.]*'"))
    out.append(sh("(nvcc --version || echo 'nvcc not found') | tail -1"))
    out.append(sh(". /etc/os-release; echo $PRETTY_NAME; python -V"))
    out.append(
        sh(
            "python -c \"import torch, transformers; print('torch', torch.__version__, '| transformers', transformers.__version__)\""
        )
    )
    out.append("```\n")

    any_record = next(iter(records.values()), {})
    out.append(f"Model: `{any_record.get('model', '?')}`\n")
    commits = {c: records[f"{c}_off"]["commit"] for c in ("base", "pr") if f"{c}_off" in records}
    for name, sha in commits.items():
        out.append(f"- `{name}` = `{sha}`")
    out.append("")

    out.append("## HTTP status per cell\n")
    out.append("| commit | logging flags | /generate, token ids, literal `<image>` (x3) | /generate, token ids, control (x3) | chat, literal | chat, control |")
    out.append("|---|---|---|---|---|---|")
    for cell in CELLS:
        record = records.get(cell)
        if record is None:
            out.append(f"| {cell} | (not run) | | | | |")
            continue
        flags = record["launch_command"].split(f"--port ")[1].split(" ", 1)
        flags = flags[1] if len(flags) > 1 and flags[1].strip() else "(none)"
        row = [cell.split("_")[0], f"`{flags}`"]
        for name in REQUESTS:
            row.append(cell_text(statuses(record, name)))
        out.append("| " + " | ".join(row) + " |")
    out.append("")

    out.append("## Details per cell\n")
    for cell in CELLS:
        record = records.get(cell)
        if record is None:
            continue
        out.append(f"### {cell}\n")
        out.append(f"- commit `{record['commit']}`, fix present in imported module: {record['request_logger_has_fix']}")
        out.append(f"- launch: `{record['launch_command']}`")
        for name in REQUESTS:
            for request in statuses(record, name):
                if request["status"] == 200:
                    detail = (
                        f"prompt_tokens={request.get('prompt_tokens')}, "
                        f"output={request.get('output_text')!r}"
                    )
                else:
                    detail = f"error: {error_message(request)!r}"
                out.append(f"- `{name}` #{request['attempt']}: **{request['status']}** {detail}"[:420])
        excerpts = log_excerpts(work / "logs" / f"server_{cell}.log")
        if excerpts:
            out.append("\nServer log excerpts:\n\n```")
            out.extend(excerpts)
            out.append("```")
        out.append("")

    prompts = any_record.get("prompts", {})
    if prompts:
        out.append("## Requests\n")
        for case, info in prompts.items():
            out.append(f"### {case}\n")
            out.append("```")
            out.append(info["prompt"])
            out.append("```")
            checks = {k: v for k, v in info.items() if k not in ("prompt", "input_ids")}
            out.append(f"- checks: `{json.dumps(checks, ensure_ascii=False)}`")
            out.append(f"- input_ids: `{info['input_ids']}`\n")

    summary = "\n".join(out) + "\n"
    (work / "results" / "SUMMARY.md").write_text(summary)
    print(summary)


if __name__ == "__main__":
    main()
