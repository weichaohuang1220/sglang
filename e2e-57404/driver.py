#!/usr/bin/env python3
"""GPU end-to-end check for PR 57404 v3: an input-logprob chunk keeps its
2048-row default and is shrunk once at start-up when its logits would not fit
the memory left after start-up.

Runs main and the fix commit side by side on one pod and writes every result to
$WORK/results (one JSON per step, SUMMARY.md, results.tgz). A step whose JSON
already exists is skipped, so the driver can be restarted after an interruption.

    python driver.py all          # every step in order
    python driver.py tp1_fix      # one step (re-runs it if FORCE=1)
"""

import json
import os
import re
import signal
import socket
import statistics
import subprocess
import sys
import tarfile
import threading
import time
import traceback
from pathlib import Path

import requests

WORK = Path(os.environ.get("WORK", "/root/e2e57404"))
REPO = Path(os.environ.get("REPO", str(WORK / "sglang")))
RES = WORK / "results"
LOGS = WORK / "logs"
PORT = int(os.environ.get("PORT", "30000"))
URL = f"http://127.0.0.1:{PORT}"
PY = os.environ.get("PYTHON_BIN", sys.executable)
DRY = os.environ.get("E2E_DRY_RUN") == "1"
FAKE_SERVER = os.environ.get("E2E_FAKE_SERVER", "")
FORCE = os.environ.get("FORCE") == "1"
READY_TIMEOUT = int(os.environ.get("READY_TIMEOUT", "1800"))

FIX_SHA = os.environ["FIX_SHA"]
MAIN_SHA = os.environ["MAIN_SHA"]

QWEN = "Qwen/Qwen3.5-4B"
LORA_BASE = "Qwen/Qwen2.5-0.5B-Instruct"
LORA_DIR = WORK / "lora-synth"
# Small models leave plenty of room at this fraction, so no run is memory-bound.
SMALL_MODEL_ARGS = ["--mem-fraction-static", "0.6"]
# The issue's launch command, minus host/port/tp/seed which launch() adds.
QWEN_ARGS = ["--context-length", "8192"]

# Free memory after start-up, read from the server log (GiB).
TARGET_FREE = float(os.environ.get("TARGET_FREE", "2.3"))
ACCEPT_FREE = (
    TARGET_FREE - 0.5,
    TARGET_FREE + 0.5,
)  # stop calibrating inside this window
VALID_FREE = (1.0, 3.5)  # a crash/no-crash pair outside it does not count
AMPLE_FREE = 7.0  # equivalence and speed runs, where main must not crash
MAX_CAL_LAUNCHES = 4


# The fix logs this once when it shrinks a chunk to fit free memory.
SHRINK_MARK = "Input logprob chunks use"
# The reporter had 3.34 GB free after start-up; 0.80 leaves about that on a 4090.
ISSUE_MF = float(os.environ.get("ISSUE_MF", "0.80"))
# sglang.benchmark.serving (now server_traffic): streaming, prompt logprobs.
BENCH_ROUNDS = int(os.environ.get("BENCH_ROUNDS", "2"))
BENCH_INPUT = int(os.environ.get("BENCH_INPUT", "3000"))
BENCH_OUTPUT = int(os.environ.get("BENCH_OUTPUT", "64"))
BENCH_CASES = (("c1", 1, 16), ("c128", 128, 256))
BENCH_KEYS = (
    "completed",
    "duration",
    "request_throughput",
    "input_throughput",
    "output_throughput",
    "mean_ttft_ms",
    "median_ttft_ms",
    "p99_ttft_ms",
    "mean_itl_ms",
    "median_itl_ms",
    "p99_itl_ms",
    "median_e2e_latency_ms",
    "max_concurrent_requests",
)

PARA = (
    "Question: A library lends an average of 40 books every day, and on Fridays it lends 40% more "
    "than the daily average. How many books does it lend from Monday to Friday?\n"
    "Answer: On Friday it lends 40 * 40 / 100 = 16 more books, so 56 books. "
    "Monday to Thursday it lends 4 * 40 = 160 books. In total 160 + 56 = 216 books.\n\n"
)


def now():
    return time.strftime("%H:%M:%S", time.gmtime())


def say(msg):
    line = f"[{now()} UTC] {msg}"
    print(line, flush=True)
    with open(RES / "progress.txt", "a") as f:
        f.write(line + "\n")


def run(cmd, timeout=None, env=None, cwd=None):
    return subprocess.run(
        cmd, capture_output=True, text=True, timeout=timeout, env=env, cwd=cwd
    )


# ----------------------------------------------------------------------------
# GPUs
# ----------------------------------------------------------------------------


def gpu_query():
    """[{index, used_mib, total_mib}] for every visible GPU."""
    if DRY:
        return [{"index": i, "used_mib": 600, "total_mib": 24564} for i in range(2)]
    out = run(
        [
            "nvidia-smi",
            "--query-gpu=index,memory.used,memory.total",
            "--format=csv,noheader,nounits",
        ],
        timeout=30,
    ).stdout
    rows = []
    for line in out.strip().splitlines():
        idx, used, total = [x.strip() for x in line.split(",")]
        rows.append({"index": int(idx), "used_mib": int(used), "total_mib": int(total)})
    return rows


def gpu_total_gib():
    return min(g["total_mib"] for g in gpu_query()) / 1024


def wait_gpus_idle(timeout=180):
    """Wait until no GPU holds more than 1.5 GiB (the previous server is gone)."""
    deadline = time.time() + timeout
    while time.time() < deadline:
        if all(g["used_mib"] < 1536 for g in gpu_query()):
            return True
        time.sleep(3)
    return False


class GpuSampler(threading.Thread):
    """Peak memory.used per GPU while requests run."""

    def __init__(self, gpus):
        super().__init__(daemon=True)
        self.gpus = gpus
        self.peak = {}
        self.stop_flag = threading.Event()

    def run(self):
        while not self.stop_flag.is_set():
            try:
                for g in gpu_query():
                    if g["index"] in self.gpus:
                        self.peak[g["index"]] = max(
                            self.peak.get(g["index"], 0), g["used_mib"]
                        )
            except Exception:
                pass
            time.sleep(0.2)

    def finish(self):
        self.stop_flag.set()
        self.join(timeout=5)
        return dict(self.peak)


# ----------------------------------------------------------------------------
# Source checkout
# ----------------------------------------------------------------------------


def checkout(sha):
    r = run(["git", "-C", str(REPO), "checkout", "-q", "--detach", sha])
    if r.returncode != 0:
        raise RuntimeError(f"git checkout {sha} failed: {r.stderr}")
    head = run(["git", "-C", str(REPO), "rev-parse", "HEAD"]).stdout.strip()
    # A build may touch generated files; the files the fix changes must be pristine.
    dirty = run(
        [
            "git",
            "-C",
            str(REPO),
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            *fix_files(),
        ]
    ).stdout.strip()
    if head != sha or dirty:
        raise RuntimeError(f"checkout mismatch: HEAD={head} dirty={dirty!r}")
    return code_version()


_FIX_FILES = []


def fix_files():
    if not _FIX_FILES:
        out = run(
            ["git", "-C", str(REPO), "diff", "--name-only", MAIN_SHA, FIX_SHA]
        ).stdout
        _FIX_FILES.extend(out.split())
        if not _FIX_FILES:
            raise RuntimeError("no files differ between MAIN_SHA and FIX_SHA")
    return _FIX_FILES


def code_version():
    src = (REPO / "python/sglang/srt/layers/logprob_processor.py").read_text()
    return "fix" if "def fit_input_logprob_chunks_to_memory" in src else "main"


# ----------------------------------------------------------------------------
# Server lifecycle
# ----------------------------------------------------------------------------

AVAIL_RE = re.compile(r"avail mem=([0-9.]+) GB")
RANK_RE = re.compile(r"^\[[^\]]*\bTP(\d+)\b[^\]]*\]")
MF_RE = re.compile(r"""['"]?mem_fraction_static['"]?\s*[:=]\s*([0-9.]+)""")
OOM_RE = re.compile(r"OutOfMemoryError|CUDA out of memory|memory allocation failed")


def port_free():
    with socket.socket() as s:
        return s.connect_ex(("127.0.0.1", PORT)) != 0


class Server:
    def __init__(self, name, sha, model, args, tp=1, env=None):
        self.name = name
        self.sha = sha
        self.model = model
        self.args = list(args)
        self.tp = tp
        self.env_extra = dict(env or {})
        self.log_path = LOGS / f"{name}.log"
        self.proc = None
        self.record = {
            "name": name,
            "sha": sha,
            "model": model,
            "tp": tp,
            "args": self.args,
            "env": self.env_extra,
        }

    def cmd(self):
        base = [
            "--model-path",
            self.model,
            "--host",
            "127.0.0.1",
            "--port",
            str(PORT),
            "--tp-size",
            str(self.tp),
            "--random-seed",
            "0",
            *self.args,
        ]
        if FAKE_SERVER:
            return [PY, FAKE_SERVER, *base]
        return [PY, "-m", "sglang.launch_server", *base]

    def start(self):
        self.record["code"] = checkout(self.sha)
        if not port_free():
            raise RuntimeError(f"port {PORT} is busy before {self.name}")
        if not wait_gpus_idle():
            raise RuntimeError(f"GPUs still hold memory before {self.name}")
        env = dict(os.environ)
        env.pop("SGLANG_LOGPROB_CHUNK_SIZE", None)
        env.update(self.env_extra)
        env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(self.tp))
        env["E2E_REPO"] = str(REPO)
        self.record["cmd"] = " ".join(self.cmd())
        say(
            f"launch {self.name}: {self.record['code']} {self.sha[:10]} {self.record['cmd']}"
        )
        log = open(self.log_path, "w")
        t0 = time.time()
        self.proc = subprocess.Popen(
            self.cmd(),
            stdout=log,
            stderr=subprocess.STDOUT,
            env=env,
            cwd=str(WORK),
            start_new_session=True,
        )
        while time.time() - t0 < READY_TIMEOUT:
            if self.proc.poll() is not None:
                self.record["ready"] = False
                self.record["launch_error"] = f"exited with {self.proc.returncode}"
                self.record["log_tail"] = self.log_tail(40)
                say(f"{self.name} exited during start-up ({self.proc.returncode})")
                return False
            if "fired up and ready to roll" in self.log_text():
                try:
                    if requests.get(URL + "/health", timeout=10).status_code == 200:
                        break
                except requests.RequestException:
                    pass
            time.sleep(2)
        else:
            self.record["ready"] = False
            self.record["launch_error"] = f"not ready after {READY_TIMEOUT}s"
            self.record["log_tail"] = self.log_tail(40)
            self.stop()
            return False
        self.record["ready"] = True
        self.record["startup_s"] = round(time.time() - t0, 1)
        free, per_rank = self.avail_after_startup()
        self.record["avail_gib"] = free
        self.record["avail_gib_per_rank"] = per_rank
        self.record["gpus_after_ready"] = [
            g for g in gpu_query() if g["index"] < self.tp
        ]
        self.record["server_info"] = self.server_info()
        # Graph-pool free blocks count as cached memory but only borrowing can use them.
        self.record["graph_pool_log"] = [
            l.strip()[-160:] for l in self.log_text().splitlines() if "Graph pool" in l
        ][:4]
        if self.record["server_info"].get("mem_fraction_static") is None:
            m = MF_RE.search(self.log_text())
            if m:
                self.record["server_info"]["mem_fraction_static"] = float(m.group(1))
        say(
            f"{self.name} ready in {self.record['startup_s']}s, free after start-up "
            f"{free} GiB, mem_fraction_static={self.record['server_info'].get('mem_fraction_static')}"
        )
        return True

    def log_text(self):
        try:
            return self.log_path.read_text(errors="replace")
        except FileNotFoundError:
            return ""

    def log_tail(self, n):
        return self.log_text().splitlines()[-n:]

    def avail_after_startup(self):
        """Last 'avail mem=' before the ready line, per TP rank; the minimum counts."""
        text = self.log_text().split("fired up and ready to roll")[0]
        per_rank = {}
        for line in text.splitlines():
            m = AVAIL_RE.search(line)
            if m:
                rank = RANK_RE.search(line)
                per_rank[rank.group(1) if rank else "0"] = float(m.group(1))
        return (min(per_rank.values()) if per_rank else None), per_rank

    def server_info(self):
        keep = (
            "mem_fraction_static",
            "chunked_prefill_size",
            "attention_backend",
            "max_total_num_tokens",
            "cuda_graph_max_bs",
            "disable_cuda_graph",
            "lora_backend",
            "max_running_requests",
            "version",
        )
        try:
            info = requests.get(URL + "/server_info", timeout=30).json()
        except Exception as e:
            return {"error": repr(e)}
        (LOGS / f"{self.name}.server_info.json").write_text(json.dumps(info, indent=1))
        out = {k: info.get(k) for k in keep if k in info}
        states = info.get("internal_states") or []
        if states and isinstance(states[0], dict):
            for k in ("max_total_num_tokens", "memory_usage"):
                if k in states[0]:
                    out[f"state.{k}"] = states[0][k]
        return out

    def alive(self):
        return self.proc is not None and self.proc.poll() is None

    def shrink_logged(self):
        return SHRINK_MARK in self.log_text()

    def wait_exit(self, timeout):
        deadline = time.time() + timeout
        while time.time() < deadline:
            if not self.alive():
                return True
            time.sleep(1)
        return False

    def oom_evidence(self):
        lines = self.log_text().splitlines()
        hits = [l.strip()[:400] for l in lines if OOM_RE.search(l)]
        frames = [
            l.strip()[:300]
            for l in lines
            if re.search(
                r"(logprob_processor|logits_processor|parallel_state)\.py\", line", l
            )
        ]
        return {"oom_lines": hits[:6], "frames": frames[-8:]}

    def stop(self):
        if self.proc is None:
            return
        pgid = self.proc.pid
        for sig, wait in ((signal.SIGTERM, 40), (signal.SIGKILL, 20)):
            try:
                os.killpg(pgid, sig)
            except ProcessLookupError:
                break
            deadline = time.time() + wait
            while time.time() < deadline and self.proc.poll() is None:
                time.sleep(1)
            if self.proc.poll() is not None:
                # Children of the group may outlive the launcher.
                try:
                    os.killpg(pgid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                break
        self.record["exit_code"] = self.proc.returncode
        deadline = time.time() + 60
        while time.time() < deadline and not port_free():
            time.sleep(1)
        wait_gpus_idle()


# ----------------------------------------------------------------------------
# Prompts and requests
# ----------------------------------------------------------------------------

_TOKENIZERS = {}


class _FakeTokenizer:
    class _Enc:
        def __init__(self, ids):
            self.input_ids = ids

    def __call__(self, text):
        return self._Enc(self.encode(text))

    def encode(self, text):
        return [hash(w) % 30000 + 10 for w in text.split()]


def tokenizer(model):
    if model not in _TOKENIZERS:
        if DRY:
            _TOKENIZERS[model] = _FakeTokenizer()
        else:
            from transformers import AutoTokenizer

            _TOKENIZERS[model] = AutoTokenizer.from_pretrained(model)
    return _TOKENIZERS[model]


def issue_prompt(model=QWEN):
    """The prompt built by the issue's reproduction script (~2,950 tokens)."""
    tok = tokenizer(model)
    prompt = "The following are worked examples.\n\n"
    while len(tok(prompt).input_ids) < 2900:
        prompt += PARA
    return prompt, len(tok(prompt).input_ids)


def text_of_tokens(model, n):
    tok = tokenizer(model)
    prompt = "The following are worked examples.\n\n"
    while len(tok(prompt).input_ids) < n:
        prompt += PARA
    return prompt, len(tok(prompt).input_ids)


def ids_of_length(model, n):
    text, _ = text_of_tokens(model, n + 50)
    ids = tokenizer(model)(text).input_ids
    return ids[:n]


def post(path, payload, timeout):
    t0 = time.time()
    try:
        r = requests.post(URL + path, json=payload, timeout=timeout)
        out = {"status": r.status_code, "elapsed_s": round(time.time() - t0, 3)}
        try:
            out["json"] = r.json()
        except ValueError:
            out["text"] = r.text[:500]
        return out
    except requests.RequestException as e:
        return {
            "status": None,
            "elapsed_s": round(time.time() - t0, 3),
            "error": f"{type(e).__name__}: {str(e)[:300]}",
        }


def flush_cache():
    try:
        requests.post(URL + "/flush_cache", timeout=60)
    except requests.RequestException:
        pass


def health_generate():
    try:
        return requests.get(URL + "/health_generate", timeout=90).status_code
    except requests.RequestException as e:
        return f"{type(e).__name__}"


def completions_echo(model, prompt, logprobs=5):
    payload = {
        "model": model,
        "prompt": prompt,
        "max_tokens": 8,
        "temperature": 0,
        "echo": True,
    }
    if logprobs is not None:
        payload["logprobs"] = logprobs
    return post("/v1/completions", payload, timeout=300)


def generate_ids(ids, top=5, max_new=8, lora=None):
    payload = {
        "input_ids": ids,
        "sampling_params": {"max_new_tokens": max_new, "temperature": 0},
        "return_logprob": True,
        "logprob_start_len": 0,
        "top_logprobs_num": top,
    }
    if lora is not None:
        payload["lora_path"] = lora
    return post("/generate", payload, timeout=300)


def summarize_response(resp, expect_prompt_tokens=None):
    """Keep the outcome, drop the big payload (saved separately when needed)."""
    out = {k: v for k, v in resp.items() if k != "json"}
    j = resp.get("json")
    if isinstance(j, dict):
        if "choices" in j:
            lp = (j["choices"][0].get("logprobs") or {}).get("token_logprobs")
            usage = j.get("usage") or {}
            out["token_logprobs"] = len(lp) if lp is not None else None
            out["prompt_tokens"] = usage.get("prompt_tokens")
            out["completion_tokens"] = usage.get("completion_tokens")
            if lp is not None and usage:
                out["count_ok"] = len(lp) == usage.get("prompt_tokens", -1) + usage.get(
                    "completion_tokens", -1
                )
        elif "meta_info" in j:
            mi = j["meta_info"]
            itl = mi.get("input_token_logprobs")
            out["input_token_logprobs"] = len(itl) if itl is not None else None
            out["output_token_logprobs"] = len(mi.get("output_token_logprobs") or [])
            if expect_prompt_tokens is not None and itl is not None:
                out["count_ok"] = len(itl) == expect_prompt_tokens
        else:
            out["body"] = str(j)[:300]
    return out


def after_failure(server, wait=90):
    """Server state after a request that got no 200."""
    exited = server.wait_exit(wait)
    state = {"server_exited": exited}
    if not exited:
        state["health_generate"] = health_generate()
    state.update(server.oom_evidence())
    return state


# ----------------------------------------------------------------------------
# Logprob comparison
# ----------------------------------------------------------------------------


def logprob_view(resp):
    mi = resp["json"]["meta_info"]
    return {
        "input": mi.get("input_token_logprobs"),
        "input_top": mi.get("input_top_logprobs"),
        "output": mi.get("output_token_logprobs"),
        "output_ids": resp["json"].get("output_ids"),
        "text": resp["json"].get("text"),
    }


def _pairs(a, b, path, acc):
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        if len(a) != len(b):
            acc["structure_mismatch"].append(f"{path}: len {len(a)} vs {len(b)}")
            return
        for i, (x, y) in enumerate(zip(a, b)):
            _pairs(x, y, f"{path}[{i}]", acc)
    elif isinstance(a, float) or isinstance(b, float):
        if a is None or b is None:
            if a is not b:
                acc["structure_mismatch"].append(f"{path}: {a} vs {b}")
            return
        d = abs(float(a) - float(b))
        acc["max_abs_diff"] = max(acc["max_abs_diff"], d)
        if d != 0:
            acc["n_diff"] += 1
        acc["n_values"] += 1
    else:
        if a != b:
            acc["token_mismatch"] += 1


def compare(v1, v2):
    acc = {
        "max_abs_diff": 0.0,
        "n_diff": 0,
        "n_values": 0,
        "token_mismatch": 0,
        "structure_mismatch": [],
    }
    for key in ("input", "input_top", "output", "output_ids"):
        _pairs(v1.get(key), v2.get(key), key, acc)
    acc["structure_mismatch"] = acc["structure_mismatch"][:5]
    acc["identical"] = (
        acc["n_diff"] == 0
        and acc["token_mismatch"] == 0
        and not acc["structure_mismatch"]
    )
    return acc


def save_view(name, view):
    (RES / "raw").mkdir(exist_ok=True)
    (RES / "raw" / f"{name}.json").write_text(json.dumps(view))


def load_view(name):
    p = RES / "raw" / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


# ----------------------------------------------------------------------------
# Steps
# ----------------------------------------------------------------------------


def step_done(name):
    return (RES / f"{name}.json").exists() and not FORCE


def save_step(name, data):
    (RES / f"{name}.json").write_text(json.dumps(data, indent=1, default=str))


def load_step(name):
    p = RES / f"{name}.json"
    return json.loads(p.read_text()) if p.exists() else None


def n_gpus():
    return len(gpu_query())


def step_env():
    info = {"fix_sha": FIX_SHA, "main_sha": MAIN_SHA, "gpus": gpu_query()}
    if not DRY:
        info["nvidia_smi"] = run(["nvidia-smi"], timeout=30).stdout
        info["topo"] = run(["nvidia-smi", "topo", "-m"], timeout=30).stdout
    info["diff_stat"] = run(
        ["git", "-C", str(REPO), "diff", "--stat", MAIN_SHA, FIX_SHA]
    ).stdout
    info["python"] = run(
        [
            PY,
            "-c",
            "import sys, importlib.metadata as m\n"
            "def v(n):\n"
            "    try: return m.version(n)\n"
            "    except Exception: return '-'\n"
            "import torch\n"
            "print('python', sys.version.split()[0], 'torch', torch.__version__, 'cuda', torch.version.cuda,"
            " *[f'{n} {v(n)}' for n in ('transformers', 'sglang', 'flashinfer-python', 'sglang-kernel', 'triton', 'peft')])",
        ],
        timeout=120,
    ).stdout.strip()
    info["fix_commits"] = (
        run(["git", "-C", str(REPO), "log", "--oneline", f"{MAIN_SHA}..{FIX_SHA}"])
        .stdout.strip()
        .splitlines()
    )
    return info


def calibrated_main(step, tp, request_fn, start_mf=None):
    """Launch main until free memory after start-up is ~TARGET_FREE, then send
    the request that should crash it. Returns the step record."""
    total = gpu_total_gib()
    rec = {"tp": tp, "total_gib": round(total, 2), "launches": []}
    mf = start_mf
    for attempt in range(1, MAX_CAL_LAUNCHES + 1):
        args = list(QWEN_ARGS)
        if mf is not None:
            args += ["--mem-fraction-static", f"{mf:.3f}"]
        srv = Server(f"{step}_try{attempt}", MAIN_SHA, QWEN, args, tp=tp)
        try:
            if not srv.start():
                rec["launches"].append(srv.record)
                if mf is None:
                    mf = 0.85
                else:
                    mf = round(mf - 0.03, 3)
                continue
            free = srv.record["avail_gib"]
            used_mf = (
                mf
                if mf is not None
                else srv.record["server_info"].get("mem_fraction_static")
            )
            last = attempt == MAX_CAL_LAUNCHES
            in_accept = free is not None and ACCEPT_FREE[0] <= free <= ACCEPT_FREE[1]
            in_valid = free is not None and VALID_FREE[0] <= free <= VALID_FREE[1]
            if in_accept or (last and in_valid):
                rec["mem_fraction_static"] = used_mf
                rec["avail_gib"] = free
                rec["valid"] = True
                srv.record["requests"] = request_fn(srv)
                rec["launches"].append(srv.record)
                return rec
            rec["launches"].append(srv.record)
            if free is None or used_mf is None:
                rec["error"] = "could not read free memory or mem_fraction_static"
                break
            mf = round(float(used_mf) + (free - TARGET_FREE) / total, 3)
            mf = min(max(mf, 0.5), 0.95)
            say(
                f"{step}: free {free} GiB is outside {ACCEPT_FREE}; next mem_fraction_static {mf}"
            )
        finally:
            srv.stop()
    rec["valid"] = False
    rec["mem_fraction_static"] = mf
    return rec


def crash_request_issue(srv):
    prompt, n = issue_prompt()
    resp = completions_echo(QWEN, prompt)
    r = summarize_response(resp)
    r["kind"] = "issue /v1/completions echo+logprobs=5"
    r["prompt_tokens_client"] = n
    if resp["status"] != 200:
        r.update(after_failure(srv))
    else:
        r["health_generate"] = health_generate()
    return [r]


def crash_request_tp2(srv):
    ids = ids_of_length(QWEN, 4096)
    out = []
    resp = generate_ids(ids, top=0, max_new=1)
    r = summarize_response(resp, expect_prompt_tokens=len(ids))
    r["kind"] = "/generate 4096 input_ids, return_logprob, logprob_start_len=0"
    if resp["status"] != 200:
        r.update(after_failure(srv))
        out.append(r)
        return out
    r["health_generate"] = health_generate()
    out.append(r)
    # It survived the first request: also try the issue's request.
    out += crash_request_issue(srv)
    return out


def verdict_crash(rec):
    reqs = [r for l in rec.get("launches", []) for r in l.get("requests", [])]
    crashed = any(r.get("server_exited") and r.get("oom_lines") for r in reqs)
    return "CRASH (OOM)" if crashed else ("survived" if reqs else "no request sent")


def step_tp1_default():
    srv = Server("tp1_default", MAIN_SHA, QWEN, QWEN_ARGS, tp=1)
    try:
        if not srv.start():
            return {"server": srv.record, "verdict": "launch failed"}
        srv.record["requests"] = crash_request_issue(srv)
    finally:
        srv.stop()
    rec = {"server": srv.record}
    rec["verdict"] = verdict_crash({"launches": [srv.record]})
    return rec


def step_tp1_issue_main():
    """main at the fraction that leaves the reporter's free memory."""
    args = QWEN_ARGS + ["--mem-fraction-static", f"{ISSUE_MF:.3f}"]
    srv = Server("tp1_issue_main", MAIN_SHA, QWEN, args, tp=1)
    try:
        if not srv.start():
            return {"server": srv.record, "verdict": "launch failed"}
        srv.record["requests"] = crash_request_issue(srv)
    finally:
        srv.stop()
    rec = {
        "server": srv.record,
        "mem_fraction_static": ISSUE_MF,
        "avail_gib": srv.record.get("avail_gib"),
    }
    rec["verdict"] = verdict_crash({"launches": [srv.record]})
    return rec


def step_tp1_issue_fix():
    return fix_at("tp1_issue_fix", 1, "tp1_issue_main", fix_requests_tp1)


def step_tp1_main():
    start = None
    d = load_step("tp1_default")
    if d and d["server"].get("avail_gib") is not None:
        info = d["server"].get("server_info", {})
        mf0 = info.get("mem_fraction_static")
        if mf0:
            start = round(
                float(mf0) + (d["server"]["avail_gib"] - TARGET_FREE) / gpu_total_gib(),
                3,
            )
    rec = calibrated_main("tp1_main", 1, crash_request_issue, start_mf=start or 0.85)
    rec["verdict"] = verdict_crash(rec)
    return rec


def fix_requests_tp1(srv):
    out = []
    prompt, n = issue_prompt()
    for i in range(3):
        resp = completions_echo(QWEN, prompt)
        r = summarize_response(resp)
        r["kind"] = f"issue /v1/completions echo+logprobs=5 (#{i + 1})"
        r["prompt_tokens_client"] = n
        if resp["status"] != 200:
            r.update(after_failure(srv))
            out.append(r)
            return out
        r["health_generate"] = health_generate()
        out.append(r)
    for n_ids in (4096, 6000):
        ids = ids_of_length(QWEN, n_ids)
        resp = generate_ids(ids, top=5, max_new=8)
        r = summarize_response(resp, expect_prompt_tokens=len(ids))
        r["kind"] = f"/generate {n_ids} input_ids, return_logprob, top_logprobs_num=5"
        if resp["status"] != 200:
            r.update(after_failure(srv))
            out.append(r)
            return out
        r["health_generate"] = health_generate()
        out.append(r)
    return out


def fix_requests_tp2(srv):
    out = []
    ids = ids_of_length(QWEN, 4096)
    resp = generate_ids(ids, top=0, max_new=1)
    r = summarize_response(resp, expect_prompt_tokens=len(ids))
    r["kind"] = "/generate 4096 input_ids, return_logprob, logprob_start_len=0"
    if resp["status"] != 200:
        r.update(after_failure(srv))
        return [r]
    r["health_generate"] = health_generate()
    out.append(r)
    prompt, n = issue_prompt()
    for i in range(2):
        resp = completions_echo(QWEN, prompt)
        r = summarize_response(resp)
        r["kind"] = f"issue /v1/completions echo+logprobs=5 (#{i + 1})"
        if resp["status"] != 200:
            r.update(after_failure(srv))
            out.append(r)
            return out
        r["health_generate"] = health_generate()
        out.append(r)
    return out


def verdict_pass(reqs, srv_alive):
    ok = (
        reqs
        and all(r.get("status") == 200 for r in reqs)
        and all(r.get("health_generate") == 200 for r in reqs)
    )
    if not (ok and srv_alive):
        return "FAIL"
    counts = all(r.get("count_ok") is True for r in reqs)
    return (
        "PASS"
        if counts
        else "PASS (server up, but a logprob count differs from the expected one)"
    )


def fix_at(step, tp, main_step, request_fn):
    m = load_step(main_step)
    if not m or m.get("mem_fraction_static") is None:
        return {
            "verdict": "skipped: no calibrated mem_fraction_static",
            "main_step": main_step,
        }
    mf = float(m["mem_fraction_static"])
    args = QWEN_ARGS + ["--mem-fraction-static", f"{mf:.3f}"]
    srv = Server(step, FIX_SHA, QWEN, args, tp=tp)
    try:
        if not srv.start():
            return {"server": srv.record, "verdict": "launch failed"}
        srv.record["requests"] = request_fn(srv)
        alive = srv.alive()
    finally:
        srv.stop()
    free = srv.record.get("avail_gib")
    rec = {
        "server": srv.record,
        "mem_fraction_static": mf,
        "main_avail_gib": m.get("avail_gib"),
        "valid": free is not None and VALID_FREE[0] <= free <= VALID_FREE[1],
        "shrink_logged": srv.shrink_logged(),
    }
    rec["verdict"] = verdict_pass(srv.record["requests"], alive)
    return rec


def step_tp1_fix():
    return fix_at("tp1_fix", 1, "tp1_main", fix_requests_tp1)


def step_tp2_main():
    if n_gpus() < 2:
        return {"verdict": "skipped: fewer than 2 GPUs"}
    t1 = load_step("tp1_main") or {}
    rec = calibrated_main(
        "tp2_main", 2, crash_request_tp2, start_mf=t1.get("mem_fraction_static") or 0.85
    )
    rec["verdict"] = verdict_crash(rec)
    return rec


def step_tp2_fix():
    if n_gpus() < 2:
        return {"verdict": "skipped: fewer than 2 GPUs"}
    return fix_at("tp2_fix", 2, "tp2_main", fix_requests_tp2)


def step_tp1_low_fix():
    """Probe, not for the PR table: the fix with less free memory than the issue."""
    m = load_step("tp1_main") or {}
    mf0, free0 = m.get("mem_fraction_static"), m.get("avail_gib")
    if mf0 is None or free0 is None:
        return {"verdict": "skipped: no calibrated tp1_main"}
    out = {}
    for target in (1.5, 1.0):
        mf = round(float(mf0) + (float(free0) - target) / gpu_total_gib(), 3)
        name = f"tp1_low_fix_{target}"
        args = QWEN_ARGS + ["--mem-fraction-static", f"{mf:.3f}"]
        srv = Server(name, FIX_SHA, QWEN, args, tp=1)
        rec = {"target_free_gib": target, "mem_fraction_static": mf}
        try:
            if not srv.start():
                rec["verdict"] = "launch failed"
            else:
                srv.record["requests"] = fix_requests_tp1(srv)
                rec["verdict"] = verdict_pass(srv.record["requests"], srv.alive())
                rec["shrink_logged"] = srv.shrink_logged()
        finally:
            srv.stop()
        rec["server"] = srv.record
        out[name] = rec
    return out


def ample_mf():
    m = load_step("tp1_main") or {}
    if m.get("mem_fraction_static") is None or m.get("avail_gib") is None:
        return 0.70
    mf = (
        float(m["mem_fraction_static"])
        - (AMPLE_FREE - float(m["avail_gib"])) / gpu_total_gib()
    )
    return round(min(max(mf, 0.5), 0.9), 3)


def ample_server_run(name, sha, env):
    """Equivalence request twice, 20 timed echo+logprobs, 10 timed plain requests."""
    mf = ample_mf()
    args = QWEN_ARGS + ["--mem-fraction-static", f"{mf:.3f}"]
    srv = Server(name, sha, QWEN, args, tp=1, env=env)
    rec = {"mem_fraction_static": mf}
    try:
        if not srv.start():
            rec["server"] = srv.record
            rec["verdict"] = "launch failed"
            return rec
        before = {g["index"]: g["used_mib"] for g in gpu_query() if g["index"] == 0}
        sampler = GpuSampler({0})
        sampler.start()
        ids = ids_of_length(QWEN, 6000)
        views = []
        reqs = []
        for i in range(2):
            flush_cache()
            resp = generate_ids(ids, top=5, max_new=8)
            r = summarize_response(resp, expect_prompt_tokens=len(ids))
            r["kind"] = f"/generate 6000 ids top5 (#{i + 1})"
            reqs.append(r)
            if resp["status"] != 200:
                r.update(after_failure(srv))
                break
            views.append(logprob_view(resp))
        peak = sampler.finish()
        rec["gpu_used_before_mib"] = before
        rec["gpu_peak_during_logprob_mib"] = peak
        if views:
            save_view(name, views[0])
            if len(views) == 2:
                rec["repeat_identical"] = compare(views[0], views[1])["identical"]
        timing = {"echo_logprobs": [], "plain": []}
        if srv.alive() and views:
            prompt, n = text_of_tokens(QWEN, 6000)
            rec["timed_prompt_tokens"] = n
            for kind, lp, count in (("echo_logprobs", 5, 20), ("plain", None, 10)):
                for _ in range(count):
                    flush_cache()
                    resp = completions_echo(QWEN, prompt, logprobs=lp)
                    if resp["status"] != 200:
                        reqs.append(summarize_response(resp))
                        break
                    timing[kind].append(resp["elapsed_s"])
        rec["timing_s"] = {
            k: {
                "n": len(v),
                "median": round(statistics.median(v), 3) if v else None,
                "p90": round(sorted(v)[max(0, int(len(v) * 0.9) - 1)], 3)
                if v
                else None,
            }
            for k, v in timing.items()
        }
        rec["requests"] = reqs
        rec["alive_at_end"] = srv.alive()
        rec["shrink_logged"] = srv.shrink_logged()
    finally:
        srv.stop()
    rec["server"] = srv.record
    return rec


def step_ample():
    """Default 2048-row chunks fit: the fix must not shrink and must match main."""
    out = {}
    for name, sha in (("ample_main", MAIN_SHA), ("ample_fix", FIX_SHA)):
        out[name] = ample_server_run(name, sha, {})
    a, b = load_view("ample_main"), load_view("ample_fix")
    if a and b:
        out["main_vs_fix"] = compare(a, b)
    return out


def make_lora():
    if (LORA_DIR / "adapter_config.json").exists():
        return {"adapter": str(LORA_DIR), "reused": True}
    if DRY:
        LORA_DIR.mkdir(parents=True, exist_ok=True)
        (LORA_DIR / "adapter_config.json").write_text("{}")
        return {"adapter": str(LORA_DIR), "dry": True}
    checkout(FIX_SHA)
    r = run(
        [PY, str(Path(__file__).with_name("make_lora.py")), LORA_BASE, str(LORA_DIR)],
        timeout=900,
    )
    return {
        "adapter": str(LORA_DIR),
        "rc": r.returncode,
        "out": (r.stdout + r.stderr)[-3000:],
    }


def step_lora():
    out = {"make": make_lora()}
    if not (LORA_DIR / "adapter_config.json").exists():
        out["verdict"] = "skipped: adapter creation failed"
        return out
    # 3000 rows in one forward: two lm_head LoRA passes of 2048 and 952 rows.
    ids = ids_of_length(LORA_BASE, 3000)
    args = [
        "--lora-paths",
        f"synth={LORA_DIR}",
        "--max-loras-per-batch",
        "1",
        "--chunked-prefill-size",
        "8192",
        *SMALL_MODEL_ARGS,
    ]
    (RES / "raw").mkdir(exist_ok=True)
    for old in (RES / "raw").glob("lora_*.json"):
        old.unlink()
    for name, sha, env in (
        ("lora_main", MAIN_SHA, {}),
        ("lora_fix", FIX_SHA, {}),
    ):
        srv = Server(name, sha, LORA_BASE, args, tp=1, env=env)
        rec = {}
        try:
            if not srv.start():
                rec["verdict"] = "launch failed"
            else:
                reqs = []
                for lora in ("synth", "synth", None):
                    flush_cache()
                    resp = generate_ids(ids, top=5, max_new=4, lora=lora)
                    r = summarize_response(resp, expect_prompt_tokens=len(ids))
                    r["kind"] = f"/generate {len(ids)} ids top5"
                    r["lora"] = lora
                    reqs.append(r)
                    if resp["status"] != 200:
                        r.update(after_failure(srv))
                        r["lora_mismatch_error"] = any(
                            "lm_head LoRA input token count mismatch" in l
                            for l in srv.log_text().splitlines()
                        )
                        break
                    tag = f"{name}_{lora or 'base'}"
                    if lora == "synth" and load_view(tag) is not None:
                        rec["repeat_identical"] = compare(
                            load_view(tag), logprob_view(resp)
                        )["identical"]
                    else:
                        save_view(tag, logprob_view(resp))
                rec["requests"] = reqs
                rec["alive_at_end"] = srv.alive()
                rec["shrink_logged"] = srv.shrink_logged()
                rec["lm_head_lora_log"] = [
                    l.strip()[:200]
                    for l in srv.log_text().splitlines()
                    if "lm_head" in l and "LoRA" in l
                ][:3]
        finally:
            srv.stop()
        rec["server"] = srv.record
        out[name] = rec
    v = {
        n: load_view(n)
        for n in ("lora_main_synth", "lora_fix_synth", "lora_fix_base")
    }
    if v["lora_main_synth"] and v["lora_fix_synth"]:
        out["main_vs_fix"] = compare(v["lora_main_synth"], v["lora_fix_synth"])
    if v["lora_fix_synth"] and v["lora_fix_base"]:
        out["lora_changes_output"] = not compare(
            v["lora_fix_synth"], v["lora_fix_base"]
        )["identical"]
    return out


def bench_client(tag, conc, n):
    out_file = RES / "bench" / f"{tag}.jsonl"
    out_file.parent.mkdir(exist_ok=True)
    out_file.unlink(missing_ok=True)
    cmd = [
        PY,
        "-m",
        "sglang.benchmark.server_traffic",
        "--backend",
        "sglang",
        "--host",
        "127.0.0.1",
        "--port",
        str(PORT),
        "--model",
        QWEN,
        "--dataset-name",
        "random",
        "--random-input-len",
        str(BENCH_INPUT),
        "--random-output-len",
        str(BENCH_OUTPUT),
        "--random-range-ratio",
        "1.0",
        "--num-prompts",
        str(n),
        "--max-concurrency",
        str(conc),
        "--seed",
        "0",
        "--return-logprob",
        "--logprob-start-len",
        "0",
        "--warmup-requests",
        "2",
        "--flush-cache",
        "--disable-tqdm",
        "--output-file",
        str(out_file),
    ]
    t0 = time.time()
    if DRY:
        cmd = [
            PY,
            "-c",
            "import json, sys; open(sys.argv[1], 'w').write(json.dumps({'completed': int(sys.argv[2])}))",
            str(out_file),
            str(n),
        ]
    try:
        r = run(cmd, timeout=3600, cwd=str(LOGS))
        text, rc = r.stdout + r.stderr, r.returncode
    except subprocess.TimeoutExpired:
        text, rc = "TIMEOUT", -1
    (LOGS / f"bench_{tag}.log").write_text(text)
    rec = {"tag": tag, "rc": rc, "cmd": " ".join(cmd)}
    rec["wall_s"] = round(time.time() - t0, 1)
    lines = out_file.read_text().splitlines() if out_file.exists() else []
    lines = [l for l in lines if l.strip()]
    if lines:
        j = json.loads(lines[-1])
        rec.update({k: j.get(k) for k in BENCH_KEYS})
    else:
        rec["log_tail"] = text.strip().splitlines()[-15:]
    say(f"bench {tag}: rc={rc} {rec.get('request_throughput')} req/s")
    return rec


def bench_server(name, sha, args):
    srv = Server(name, sha, QWEN, args, tp=1)
    rec = {}
    try:
        if not srv.start():
            rec["verdict"] = "launch failed"
        else:
            rec["runs"] = [bench_client(f"{name}_{c}", conc, n) for c, conc, n in BENCH_CASES]
            rec["alive_at_end"] = srv.alive()
            rec["shrink_logged"] = srv.shrink_logged()
    finally:
        srv.stop()
    rec["server"] = srv.record
    return rec


def step_bench():
    """The bot's request: base vs head, streaming with prompt logprobs, c1 and c128.

    Default flags, where 2048-row chunks fit: both must run the same chunks. The
    order alternates between rounds so drift does not favour one side."""
    out = {"rounds": []}
    for rnd in range(1, BENCH_ROUNDS + 1):
        order = (("main", MAIN_SHA), ("fix", FIX_SHA))
        if rnd % 2 == 0:
            order = order[::-1]
        for code, sha in order:
            rec = bench_server(f"bench_{code}_r{rnd}", sha, QWEN_ARGS)
            rec.update(code=code, round=rnd)
            out["rounds"].append(rec)
    # Fix only at the issue's fraction, where main crashes: the cost of shrinking.
    tight = QWEN_ARGS + ["--mem-fraction-static", f"{ISSUE_MF:.3f}"]
    out["tight_fix"] = bench_server("bench_fix_tight", FIX_SHA, tight)
    return out


TESTS_1GPU = [
    "test/registered/unit/layers/test_logprob_chunk_stitching.py",
    "test/registered/unit/layers/test_logprob_fast_input.py",
    "test/registered/unit/layers/test_input_candidate_selector.py",
    "test/registered/unit/layers/test_token_id_rows_logprobs.py",
    "test/registered/unit/entrypoints/openai/test_serving_completions.py",
    "test/registered/unit/model_executor/runner_utils/test_graph_pool_borrow.py",
    "test/registered/unit/lora/test_lora_spec_verify_batch_info.py",
    "test/registered/unit/lora/test_triton_dp_attention_unit.py",
    "test/registered/kernels/ops/lora/test_dense_lora_backend.py",
]
TESTS_2GPU = ["test/registered/e2e/layers/test_logprob_memory_distributed.py"]


def pytest_file(path, gpus, timeout=1200):
    env = dict(os.environ)
    env.pop("SGLANG_LOGPROB_CHUNK_SIZE", None)
    env["CUDA_VISIBLE_DEVICES"] = gpus
    t0 = time.time()
    try:
        r = run(
            [PY, "-m", "pytest", "-q", "-p", "no:cacheprovider", path],
            timeout=timeout,
            env=env,
            cwd=str(REPO),
        )
        tail = (r.stdout + r.stderr).strip().splitlines()
        rc = r.returncode
    except subprocess.TimeoutExpired:
        tail, rc = ["TIMEOUT"], -1
    name = path.replace("/", "_")
    (LOGS / f"pytest_{name}.log").write_text("\n".join(tail))
    return {
        "file": path,
        "rc": rc,
        "summary": tail[-1] if tail else "",
        "elapsed_s": round(time.time() - t0, 1),
    }


def step_pytest():
    if os.environ.get("E2E_DRY_PYTEST_FILES"):
        files = [(f, "0") for f in os.environ["E2E_DRY_PYTEST_FILES"].split(",")]
    else:
        files = [(f, "0") for f in TESTS_1GPU]
        if n_gpus() >= 2:
            files += [(f, "0,1") for f in TESTS_2GPU]
    out = {"fix": []}
    checkout(FIX_SHA)
    wait_gpus_idle()
    for f, gpus in files:
        out["fix"].append(pytest_file(f, gpus))
        say(f"pytest fix {f}: {out['fix'][-1]['summary']}")
    failed = [r["file"] for r in out["fix"] if r["rc"] != 0]
    if failed:
        out["main_rerun_of_failures"] = []
        checkout(MAIN_SHA)
        for f, gpus in files:
            if f in failed:
                out["main_rerun_of_failures"].append(pytest_file(f, gpus))
        checkout(FIX_SHA)
    return out


STEPS = [
    ("env", step_env),
    ("tp1_default", step_tp1_default),
    ("tp1_issue_main", step_tp1_issue_main),
    ("tp1_issue_fix", step_tp1_issue_fix),
    ("tp1_main", step_tp1_main),
    ("tp1_fix", step_tp1_fix),
    ("tp2_main", step_tp2_main),
    ("tp2_fix", step_tp2_fix),
    ("ample", step_ample),
    ("lora", step_lora),
    ("bench", step_bench),
    ("pytest", step_pytest),
    ("tp1_low_fix", step_tp1_low_fix),
]


# ----------------------------------------------------------------------------
# Summary
# ----------------------------------------------------------------------------


def _req_line(r):
    bits = [r.get("kind", "")]
    if r.get("status") == 200:
        n = r.get("token_logprobs") or r.get("input_token_logprobs")
        bits.append(
            f"HTTP 200 in {r.get('elapsed_s')}s, {n} logprobs, count_ok={r.get('count_ok')}"
        )
        if "health_generate" in r:
            bits.append(f"health_generate={r['health_generate']}")
    else:
        bits.append(f"no response ({r.get('error') or r.get('status')})")
        if r.get("server_exited") is not None:
            bits.append(f"server_exited={r['server_exited']}")
        if r.get("oom_lines"):
            bits.append(f"OOM: {r['oom_lines'][0][:160]}")
    return " | ".join(str(b) for b in bits)


def _yes(v):
    return "-" if v is None else ("yes" if v else "no")


def _cmp_line(name, c):
    return (
        f"- {name}: identical={c['identical']}, max_abs_diff={c['max_abs_diff']:.3e}, "
        f"values differing={c['n_diff']}/{c['n_values']}, token mismatches={c['token_mismatch']}"
    )


def _num(v, fmt=".1f"):
    return "-" if v is None else format(v, fmt)


def write_summary():
    L = ["# GPU results: PR 57404 v3 (shrink a chunk once at start-up when it does not fit)", ""]
    env = load_step("env") or {}
    L += [f"- main: `{MAIN_SHA}`", f"- fix: `{FIX_SHA}`"]
    if env:
        L.append(
            f"- GPUs: {', '.join(str(g['total_mib']) + ' MiB' for g in env.get('gpus', []))}"
        )
        L.append(f"- versions: {env.get('python')}")
        L.append(f"- fix commits since main: {len(env.get('fix_commits') or [])}")
    L.append("")

    # 1. Low memory: the issue.
    L += [
        "## Low memory, Qwen3.5-4B, the issue's echo+logprobs request",
        "",
        "| case | TP | mem_fraction_static | free after start-up, main / fix GiB | main | fix | fix shrank |",
        "|---|---|---|---|---|---|---|",
    ]
    for title, tp, ms, fs in (
        ("issue fraction", 1, "tp1_issue_main", "tp1_issue_fix"),
        ("calibrated", 1, "tp1_main", "tp1_fix"),
        ("calibrated", 2, "tp2_main", "tp2_fix"),
    ):
        m, f = load_step(ms), load_step(fs)
        if not m and not f:
            continue
        m, f = m or {}, f or {}
        L.append(
            f"| {title} | {tp} | {m.get('mem_fraction_static')} | {m.get('avail_gib')} / "
            f"{(f.get('server') or {}).get('avail_gib')} | {m.get('verdict')} | "
            f"{f.get('verdict')} | {_yes(f.get('shrink_logged'))} |"
        )
    L.append("")

    # 2. Ample memory: identical to main, no shrink.
    amp = load_step("ample")
    if amp:
        L += [
            "## Ample memory, default chunks fit (Qwen3.5-4B, TP1, 6000-token prompt)",
            "",
            "| server | free after start-up | peak GPU used during logprob requests | fix shrank | echo+logprobs median / p90 s | plain median / p90 s |",
            "|---|---|---|---|---|---|",
        ]
        for n in ("ample_main", "ample_fix"):
            r = amp.get(n) or {}
            sv = r.get("server") or {}
            t = r.get("timing_s") or {}
            e, pl = t.get("echo_logprobs") or {}, t.get("plain") or {}
            L.append(
                f"| {n} | {sv.get('avail_gib')} GiB | before {r.get('gpu_used_before_mib')} / "
                f"peak {r.get('gpu_peak_during_logprob_mib')} MiB | {_yes(r.get('shrink_logged'))} | "
                f"{e.get('median')} / {e.get('p90')} | {pl.get('median')} / {pl.get('p90')} |"
            )
        if "main_vs_fix" in amp:
            L.append(_cmp_line("main vs fix", amp["main_vs_fix"]))
        L.append("")

    # 3. LoRA lm_head passes.
    lora = load_step("lora")
    if lora:
        L.append(
            "## LoRA on lm_head (Qwen2.5-0.5B, synthetic adapter, 3000 rows = two lm_head passes)"
        )
        if "verdict" in lora:
            L.append(f"**{lora['verdict']}**")
        for n in ("lora_main", "lora_fix"):
            r = lora.get(n)
            if not r:
                continue
            sv = r.get("server") or {}
            L.append(
                f"- `{n}` ({sv.get('code')}): ready={sv.get('ready')}, alive_at_end={r.get('alive_at_end')}, "
                f"repeat_identical={r.get('repeat_identical')}, shrank={_yes(r.get('shrink_logged'))}"
            )
            for q in r.get("requests", []):
                L.append(f"  - lora={q.get('lora')}: {_req_line(q)}")
        if "main_vs_fix" in lora:
            L.append(_cmp_line("main vs fix", lora["main_vs_fix"]))
        if "lora_changes_output" in lora:
            L.append(f"- adapter changes the logprobs: {lora['lora_changes_output']}")
        L.append("")

    # 4. Benchmark.
    b = load_step("bench")
    if b:
        L += [
            f"## Serving benchmark: sglang.benchmark.server_traffic, random {BENCH_INPUT} in / "
            f"{BENCH_OUTPUT} out, streaming, return_logprob with logprob_start_len 0",
            "",
            "| server | round | case | done | req/s | input tok/s | output tok/s | median TTFT ms | p99 TTFT ms | median ITL ms | p99 ITL ms | shrank |",
            "|---|---|---|---|---|---|---|---|---|---|---|---|",
        ]
        rows = list(b.get("rounds", []))
        if b.get("tight_fix"):
            rows.append(dict(b["tight_fix"], code="fix, mf 0.80", round="-"))
        means = {}
        for r in rows:
            if r.get("verdict"):
                L.append(f"| {r.get('code')} | {r.get('round')} | {r['verdict']} |")
                continue
            for x in r.get("runs", []):
                case = x["tag"].rsplit("_", 1)[-1]
                L.append(
                    f"| {r.get('code')} | {r.get('round')} | {case} | {x.get('completed')} | "
                    f"{_num(x.get('request_throughput'), '.3f')} | {_num(x.get('input_throughput'))} | "
                    f"{_num(x.get('output_throughput'))} | {_num(x.get('median_ttft_ms'))} | "
                    f"{_num(x.get('p99_ttft_ms'))} | {_num(x.get('median_itl_ms'), '.2f')} | "
                    f"{_num(x.get('p99_itl_ms'), '.2f')} | {_yes(r.get('shrink_logged'))} |"
                )
                if r.get("round") != "-" and x.get("request_throughput") is not None:
                    means.setdefault((case, r["code"]), []).append(x)
        L.append("")
        for case, _, _ in BENCH_CASES:
            m, f = means.get((case, "main")), means.get((case, "fix"))
            if not (m and f):
                continue

            def avg(xs, k):
                v = [x[k] for x in xs if x.get(k) is not None]
                return sum(v) / len(v) if v else None

            parts = []
            for k in ("request_throughput", "median_ttft_ms", "median_itl_ms"):
                a, c = avg(m, k), avg(f, k)
                if a and c:
                    parts.append(f"{k} fix/main = {c / a:.3f}")
            L.append(f"- {case}, mean of rounds: " + ", ".join(parts))
        L.append("")

    # 5. Server logs per low-memory run.
    for title, step in (
        ("TP1 main, default flags (record only)", "tp1_default"),
        ("TP1 main, issue fraction", "tp1_issue_main"),
        ("TP1 fix, issue fraction", "tp1_issue_fix"),
        ("TP1 main, calibrated", "tp1_main"),
        ("TP1 fix, same fraction", "tp1_fix"),
        ("TP2 main, calibrated", "tp2_main"),
        ("TP2 fix, same fraction", "tp2_fix"),
    ):
        rec = load_step(step)
        if not rec:
            continue
        L.append(f"## {title}")
        if "verdict" in rec:
            L.append(f"**Verdict: {rec['verdict']}**")
        launches = rec.get("launches") or ([rec["server"]] if rec.get("server") else [])
        for sv in launches:
            info = sv.get("server_info") or {}
            L.append(
                f"- `{sv.get('name')}` ({sv.get('code')}, tp={sv.get('tp')}): ready={sv.get('ready')}, "
                f"free after start-up={sv.get('avail_gib')} GiB {sv.get('avail_gib_per_rank')}, "
                f"mem_fraction_static={info.get('mem_fraction_static')}, "
                f"chunked_prefill_size={info.get('chunked_prefill_size')}"
            )
            for g in sv.get("graph_pool_log") or []:
                L.append(f"  - log: `{g}`")
            if sv.get("launch_error"):
                L.append(f"  - launch error: {sv['launch_error']}")
                for t in (sv.get("log_tail") or [])[-4:]:
                    L.append(f"    - `{t.strip()[:200]}`")
            for r in sv.get("requests", []):
                L.append(f"  - {_req_line(r)}")
                for fr in r.get("frames", [])[-3:]:
                    L.append(f"    - `{fr}`")
        L.append("")

    low = load_step("tp1_low_fix")
    if low:
        L.append("## Probe: the fix below the issue's free memory (TP1)")
        for n, r in low.items():
            if not isinstance(r, dict) or "server" not in r:
                continue
            sv = r["server"]
            L.append(
                f"- `{n}`: target {r.get('target_free_gib')} GiB, free after start-up "
                f"{sv.get('avail_gib')} GiB, mf {r.get('mem_fraction_static')}: "
                f"{r.get('verdict')}, shrank={_yes(r.get('shrink_logged'))}"
            )
            for q in sv.get("requests", []):
                L.append(f"  - {_req_line(q)}")
        L.append("")

    # 6. Tests.
    pt = load_step("pytest")
    if pt:
        L.append("## Repository tests on the GPU (fix)")
        for r in pt.get("fix", []):
            L.append(f"- `{r['file']}`: rc={r['rc']}, {r['summary']}")
        for r in pt.get("main_rerun_of_failures", []):
            L.append(f"- same file on main: `{r['file']}`: rc={r['rc']}, {r['summary']}")
        L.append("")
    (RES / "SUMMARY.md").write_text("\n".join(L) + "\n")


def pack():
    out = WORK / "results.tgz"
    with tarfile.open(out, "w:gz") as t:
        t.add(RES, arcname="results")
        t.add(LOGS, arcname="logs")
    return out


def main():
    RES.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    wanted = sys.argv[1:] or ["all"]
    names = [n for n, _ in STEPS] if wanted == ["all"] else wanted
    fns = dict(STEPS)
    for name in names:
        if name not in fns:
            raise SystemExit(f"unknown step {name}; steps: {[n for n, _ in STEPS]}")
        if step_done(name):
            say(f"step {name}: already done, skipped")
            continue
        say(f"step {name}: start")
        t0 = time.time()
        try:
            data = fns[name]()
        except Exception:
            data = {"verdict": "driver error", "traceback": traceback.format_exc()}
            say(f"step {name}: driver error\n{data['traceback']}")
        if isinstance(data, dict):
            data["elapsed_s"] = round(time.time() - t0, 1)
        save_step(name, data)
        write_summary()
        say(f"step {name}: done in {round(time.time() - t0)}s")
    write_summary()
    say(f"all steps finished; summary {RES / 'SUMMARY.md'}, archive {pack()}")


if __name__ == "__main__":
    main()
