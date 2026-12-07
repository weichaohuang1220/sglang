"""Write results/SUMMARY.md from the per-cell records."""

import argparse
import json
import os

COMMITS = [("base", "main (PR base)"), ("pr", "this PR")]
CONFIGS = ["noflag", "group1", "issue", "cpugb"]


def read(path):
    try:
        with open(path) as handle:
            return handle.read().rstrip()
    except OSError:
        return "(missing)"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--work", required=True)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()
    results = os.path.join(args.work, "results")

    out = ["# PR #56051 end-to-end check", "", f"Model: `{args.model}`", "",
           "## Environment", "", "```", read(os.path.join(results, "environment.txt")), "```", "",
           "## Commits", "", "```", read(os.path.join(results, "commits.txt")), "```", "",
           "## Server launches", "",
           "| commit | extra flags | outcome | exit code | seconds | final exception in the log | chat request |",
           "|---|---|---|---|---|---|---|"]
    records = []
    for cname, clabel in COMMITS:
        for config in CONFIGS:
            path = os.path.join(results, f"{cname}_{config}.json")
            if not os.path.exists(path):
                out.append(f"| {clabel} | ({config}) | not run | | | | |")
                continue
            with open(path) as handle:
                record = json.load(handle)
            records.append((clabel, record))
            chat = record.get("chat")
            chat_text = "not sent"
            if chat:
                chat_text = f"HTTP {chat.get('status')}, {chat.get('content')!r}" if "status" in chat else f"error {chat.get('error')}"
            final = record["final_exception"] or "(none)"
            out.append(
                f"| {clabel} `{record['commit'][:8]}` | `{record['flags'] or '(none)'}` | {record['outcome']} | "
                f"{record['exit_code'] or 'n/a'} | {record['seconds']} | `{final[:230]}` | {chat_text} |"
            )
    out += ["", "## Per-launch details", ""]
    for clabel, record in records:
        out += [f"### {record['cell']} ({clabel})", "",
                f"- command: `{record['launch_command']}`",
                f"- commit: `{record['commit']}`, new check present in the imported module: {record['new_check_present']}",
                f"- outcome: {record['outcome']}, exit code: {record['exit_code'] or 'n/a'}, seconds: {record['seconds']}",
                f"- ready line seen: {record['ready_line_seen']}, sigquit line seen: {record['sigquit_line_seen']}",
                f"- cgroup oom_kill counter before/after: {record['oom_kill_before'] or '?'} / {record['oom_kill_after'] or '?'}; "
                f"GPU memory used before launch: {record['gpu_memory_used_before'] or '?'}",
                f"- distinct exception lines in the log: {record['exception_lines'] or '(none)'}"]
        if record["load_weight_lines"]:
            out += ["- weight load:", "", "```"] + record["load_weight_lines"] + ["```"]
        if record["offloader_log_lines"]:
            out += ["- offloader log:", "", "```"] + record["offloader_log_lines"] + ["```"]
        if record["traceback_tail"]:
            out += ["- last traceback (tail):", "", "```"] + record["traceback_tail"] + ["```"]
        out += ["- last log lines:", "", "```"] + record["log_tail"] + ["```"]
        if record.get("chat"):
            out += ["- chat request:", "", "```json", json.dumps(record["chat"], indent=2, ensure_ascii=False), "```"]
        out.append("")
    out += ["## Tests", ""]
    for cname, clabel in COMMITS:
        out += [f"### {clabel}", "", "```", read(os.path.join(results, f"tests_{cname}.txt")), "```", ""]

    path = os.path.join(results, "SUMMARY.md")
    with open(path, "w") as handle:
        handle.write("\n".join(out) + "\n")
    print("\n".join(out[: 24 + len(records)]))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
