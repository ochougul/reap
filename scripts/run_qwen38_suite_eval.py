"""Evaluate one checkpoint on the MATH, TOOL and GEN suites with ONE vLLM server.

    .venv/eval/bin/python scripts/run_qwen38_suite_eval.py CHECKPOINT OUTPUT_DIR \
        --suites math,tool,gen [--limit N]

The server is started exactly like scripts/run_qwen38_variant_eval.py (reap.eval.start_server:
TP4, expert parallel, spawn, max_model_len 32768, gpu_mem 0.90, seed 42).  Benchmark clients run
from .venv/suite via scripts/qwen38_suite_client.py.  The CODE suite is NOT handled here (its
runner owns its own server); run scripts/run_qwen38_variant_eval.py separately with
QWEN38_LCB_TIMEOUT_SECONDS=300.

A suite is skipped when OUTPUT_DIR/<suite>/validated.json already exists, matches the requested
--limit and has numeric values for all its keys.  OUTPUT_DIR/scores.json is rewritten from all
validated suites on exit.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
PORT = 8010

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["REAP_VLLM_ENABLE_EXPERT_PARALLEL"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

SUITE_KEYS = {
    "math": ["gsm8k", "math500"],
    "tool": ["bfcl_non_live", "bfcl_live", "bfcl_multi_turn", "bfcl_overall"],
    # Separate suite dir/keys so prompt-mode (tool/) results are never overwritten.
    "tool_fc": ["bfcl_fc_non_live", "bfcl_fc_live", "bfcl_fc_multi_turn", "bfcl_fc_overall"],
    "gen": ["arc_challenge", "arc_easy", "boolq", "hellaswag", "mmlu", "openbookqa",
            "rte", "winogrande", "ifeval", "bbh"],
}
CLIENT_SUITE = {"math": "math", "tool": "bfcl", "tool_fc": "bfcl", "gen": "gen"}
DEFAULT_TOOL_PARSER = "qwen3_coder"  # Qwen3.8 template emits <tool_call><function=..><parameter=..>
ALL_KEYS = sum(SUITE_KEYS.values(), [])


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2) + "\n")
    tmp.replace(path)


def validated(suite_dir: Path, suite: str, limit, categories=None) -> dict | None:
    path = suite_dir / "validated.json"
    if not path.is_file():
        return None
    try:
        v = json.loads(path.read_text())
        if v.get("limit") != limit or v.get("categories") != categories:
            return None
        partial = bool(v["results"].get("partial"))
        for k in SUITE_KEYS[suite]:
            s = v["results"][k]["score"]
            if partial and s is None:  # category slice: groups without selected categories
                continue
            if not isinstance(s, (int, float)) or not 0.0 <= s <= 1.0 or v["results"][k]["n"] <= 0:
                return None
        return v
    except (OSError, KeyError, TypeError, json.JSONDecodeError):
        return None


def stop_server(server) -> None:
    """SIGTERM the server, then kill any surviving descendants so GPUs are freed."""
    import psutil

    # All descendants of this runner (covers a server whose start-up never finished).
    children = psutil.Process().children(recursive=True)
    if server is not None and server.poll() is None:
        server.send_signal(signal.SIGTERM)
        try:
            server.wait(timeout=90)
        except subprocess.TimeoutExpired:
            server.kill()
            server.wait()
    gone, alive = psutil.wait_procs(children, timeout=20)
    for p in alive:
        try:
            p.kill()
        except psutil.Error:
            pass
    psutil.wait_procs(alive, timeout=20)


def write_scores(output: Path, checkpoint: Path, limit, suites_done: dict, categories=None) -> None:
    scores: dict = {k: None for k in ALL_KEYS}
    n: dict = {}
    raw: dict = {}
    extra: dict = {}
    for suite, v in suites_done.items():
        for k in SUITE_KEYS[suite]:
            scores[k] = v["results"][k]["score"]
            n[k] = v["results"][k]["n"]
            raw[k] = v["results"][k].get("raw")
        extra[suite] = {x: v["results"][x] for x in v["results"] if x not in SUITE_KEYS[suite]}
        extra[suite]["log"] = v.get("log")
    dump_json(output / "scores.json", {
        **scores,
        "n_evaluated": {k: n.get(k) for k in ALL_KEYS},
        "raw_outputs": {k: raw.get(k) for k in ALL_KEYS},
        "meta": {"checkpoint": str(checkpoint), "limit": limit, "bfcl_categories": categories, "updated_at": now(),
                 "suites_completed": sorted(suites_done), "details": extra},
    })


def dry_run_server_command(checkpoint: Path, extra: list[str]) -> list[str]:
    """Build the exact command start_server would Popen, with torch/vllm stubbed so that no GPU
    is touched and nothing is launched (GPU count assumed 4 = CUDA_VISIBLE_DEVICES)."""
    import ast
    import json as _json
    import logging
    import pathlib
    import types

    # reap.eval imports torch/vllm at module level, so extract just the two pure functions from
    # its source and exec them with a fake torch (device_count -> 4).  Nothing is imported/launched.
    src = (ROOT / "src" / "reap" / "eval.py").read_text()
    wanted = {"get_original_model_name", "start_server"}
    fns = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name in wanted]
    captured: dict = {}

    def fake_popen(cmd, *a, **kw):
        captured["cmd"] = list(cmd)
        raise SystemExit  # never launch

    from typing import Tuple
    from reap.args import EvalArgs, ModelArgs

    ns = {
        "torch": types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 4)),
        "json": _json, "os": os, "sys": sys, "pathlib": pathlib, "Tuple": Tuple,
        "logger": logging.getLogger("dry_run"),
        "subprocess": types.SimpleNamespace(Popen=fake_popen, STDOUT=-2),
        "wait_for_server": lambda *a, **k: None,
    }
    exec(compile(ast.Module(body=fns, type_ignores=[]), "reap/eval.py", "exec"), ns)
    log = "/dev/null"
    try:
        ns["start_server"](str(checkpoint), ModelArgs(model_name=str(checkpoint)),
                           EvalArgs(greedy=True, vllm_port=PORT, server_log_file_name=log), 42, log, PORT)
    except SystemExit:
        pass
    return captured.get("cmd", ["<not captured>"]) + extra


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--suites", default="math,tool,gen")
    ap.add_argument("--limit", type=int, default=None,
                    help="smoke-test cap: per task (MATH/GEN) or per BFCL category")
    ap.add_argument("--bfcl-mode", choices=["prompt", "fc"], default="prompt",
                    help="TOOL suite: prompt (default; completions, hand-built ChatML) or fc (native "
                         "function calling via chat.completions + vLLM tool parser; results in OUT/tool_fc/)")
    ap.add_argument("--bfcl-categories", default=None,
                    help="BFCL category slice, e.g. multi_turn_base:50,simple:50,live_simple:50 "
                         "(entry ':N' = first N; bare name uses --limit/all)")
    ap.add_argument("--tool-parser", default=DEFAULT_TOOL_PARSER,
                    help="vLLM --tool-call-parser used in fc mode (server gets --enable-auto-tool-choice)")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the vLLM command that would be launched and the client commands; "
                         "start nothing, touch no GPU")
    args = ap.parse_args()
    suites = [s.strip() for s in args.suites.split(",") if s.strip()]
    fc = args.bfcl_mode == "fc"
    if fc:
        suites = ["tool_fc" if s == "tool" else s for s in suites]
    elif args.bfcl_categories:
        sys.exit("--bfcl-categories requires --bfcl-mode fc (prompt-mode results stay full-suite)")
    for s in suites:
        if s not in SUITE_KEYS:
            sys.exit(f"unsupported suite {s!r} (supported: math,tool,gen; CODE is run via "
                     "scripts/run_qwen38_variant_eval.py)")
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)

    done = {s: v for s in SUITE_KEYS if (v := validated(output / s, s, args.limit, args.bfcl_categories if s == "tool_fc" else None))}
    pending = [s for s in suites if s not in done]
    for s in suites:
        if s in done:
            print(f"SKIP {s}: validated result exists", flush=True)
    extra_server_args = (["--enable-auto-tool-choice", "--tool-call-parser", args.tool_parser]
                         if "tool_fc" in pending or (args.dry_run and fc) else [])
    client_cmds = {}
    for suite in pending:
        c = [str(ROOT / ".venv" / "suite" / "bin" / "python"), str(ROOT / "scripts" / "qwen38_suite_client.py"),
             CLIENT_SUITE[suite], str(checkpoint), str(output / suite), "--port", str(PORT)]
        if args.limit is not None:
            c += ["--limit", str(args.limit)]
        if suite == "tool_fc":
            c += ["--bfcl-mode", "fc"]
            if args.bfcl_categories:
                c += ["--bfcl-categories", args.bfcl_categories]
        client_cmds[suite] = c
    if args.dry_run:
        print("DRY-RUN vLLM command:", " ".join(dry_run_server_command(checkpoint, extra_server_args)))
        for suite, c in client_cmds.items():
            print(f"DRY-RUN client {suite}:", " ".join(c))
        return
    if not pending:
        write_scores(output, checkpoint, args.limit, done, args.bfcl_categories)
        return

    # Imports vllm/torch; deferred so that a fully-resumed run needs no GPU stack.
    from reap.args import EvalArgs, ModelArgs
    from reap.eval import start_server
    import reap.eval as reap_eval

    if extra_server_args:
        # start_server has no hook for extra args and is shared with other callers, so wrap the
        # subprocess.Popen it uses (only in this process, only when fc mode is pending).
        real_popen = reap_eval.subprocess.Popen

        class _Popen(real_popen):
            def __init__(self, cmd, *a, **kw):
                super().__init__(list(cmd) + extra_server_args, *a, **kw)

        import types

        reap_eval.subprocess = types.SimpleNamespace(**{**vars(subprocess), "Popen": _Popen})

    server_log = output / "logs" / "vllm_server.log"
    server = None
    failure = None
    try:
        print("START vLLM: TP=4, EP enabled, seed=42, max_model_len=32768, gpu_mem=0.90", flush=True)
        eval_args = EvalArgs(greedy=True, vllm_port=PORT, server_log_file_name=str(server_log))
        model_args = ModelArgs(model_name=str(checkpoint))
        _, server = start_server(str(checkpoint), model_args, eval_args, 42, str(server_log), PORT)
        for suite in pending:
            sdir = output / suite
            sdir.mkdir(exist_ok=True)
            (sdir / "validated.json").unlink(missing_ok=True)
            log = output / "logs" / f"{suite}.log"
            cmd = client_cmds[suite]
            print(f"RUN {suite}: {' '.join(cmd)}", flush=True)
            t0 = time.time()
            with open(log, "w") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT).returncode
            if rc != 0:
                failure = f"suite {suite} exited {rc}; see {log}"
                print("FAIL " + failure, flush=True)
                continue  # keep going so other suites still produce results
            results = json.loads((sdir / "suite_result.json").read_text())
            record = {"suite": suite, "limit": args.limit,
                      "categories": args.bfcl_categories if suite == "tool_fc" else None, "results": results, "log": str(log),
                      "seconds": round(time.time() - t0, 1), "validated_at": now()}
            dump_json(sdir / "validated.json", record)
            if validated(sdir, suite, args.limit, record["categories"]) is None:
                (sdir / "validated.json").rename(sdir / "invalid.json")
                failure = f"suite {suite} produced non-numeric / empty results"
                print("FAIL " + failure, flush=True)
                continue
            done[suite] = record
            write_scores(output, checkpoint, args.limit, done, args.bfcl_categories)
            print(f"FINISH {suite} in {record['seconds']}s", flush=True)
    finally:
        print("STOP vLLM server", flush=True)
        stop_server(server)
        write_scores(output, checkpoint, args.limit, done, args.bfcl_categories)
    if failure:
        sys.exit(failure)


if __name__ == "__main__":
    main()
