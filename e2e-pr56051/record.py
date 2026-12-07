"""Turn one cell's server log into a small JSON record."""

import argparse
import json
import os
import re

EXCEPTION_LINE = re.compile(r"^[A-Za-z_][\w.]*(Error|Exception|Exit|Interrupt)\b.*")
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def last_traceback(lines):
    starts = [i for i, line in enumerate(lines) if "Traceback (most recent call last)" in line]
    if not starts:
        return []
    block = []
    for line in lines[starts[-1]:]:
        block.append(line)
        if EXCEPTION_LINE.match(line):
            break
    return block


def main():
    parser = argparse.ArgumentParser()
    for name in ("cell", "commit", "has-fix", "flags", "command", "outcome", "exit-code",
                 "elapsed", "log", "chat", "out", "oom-before", "oom-after", "gpu-used-before"):
        parser.add_argument(f"--{name}", default="")
    args = parser.parse_args()

    with open(args.log, errors="replace") as handle:
        lines = [ANSI.sub("", line.rstrip("\n")) for line in handle]

    exception_lines = []
    for line in lines:
        if EXCEPTION_LINE.match(line) and line not in exception_lines:
            exception_lines.append(line)
    traceback = last_traceback(lines)
    chat = None
    if args.chat and os.path.exists(args.chat):
        with open(args.chat) as handle:
            chat = json.load(handle)

    record = {
        "cell": args.cell,
        "commit": args.commit,
        "new_check_present": args.has_fix,
        "flags": args.flags,
        "launch_command": args.command,
        "outcome": args.outcome,
        "exit_code": args.exit_code,
        "seconds": args.elapsed,
        "oom_kill_before": args.oom_before,
        "oom_kill_after": args.oom_after,
        "gpu_memory_used_before": args.gpu_used_before,
        "ready_line_seen": any("The server is fired up and ready to roll" in line for line in lines),
        "sigquit_line_seen": any("Received sigquit from a child process" in line for line in lines),
        "exception_lines": exception_lines,
        "final_exception": traceback[-1] if traceback and EXCEPTION_LINE.match(traceback[-1]) else "",
        "traceback_tail": traceback[-12:],
        "offloader_log_lines": [line for line in lines if "[offloader]" in line][:3],
        "load_weight_lines": [line for line in lines if "Load weight end" in line][:2],
        "log_tail": lines[-8:],
        "log_line_count": len(lines),
        "chat": chat,
    }
    with open(args.out, "w") as handle:
        json.dump(record, handle, indent=2, ensure_ascii=False)
    print(f"[{args.cell}] final exception: {record['final_exception'] or '(none)'}")


if __name__ == "__main__":
    main()
