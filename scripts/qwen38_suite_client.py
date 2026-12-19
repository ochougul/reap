"""Benchmark clients (MATH / TOOL / GEN) run inside .venv/suite against a running
vLLM OpenAI server.  Invoked by scripts/run_qwen38_suite_eval.py; each
subcommand writes one validated JSON result file and nothing else is shared.

    .venv/suite/bin/python scripts/qwen38_suite_client.py math  CKPT OUT --port 8010 [--limit N]
    .venv/suite/bin/python scripts/qwen38_suite_client.py bfcl  CKPT OUT --port 8010 [--limit N]
    .venv/suite/bin/python scripts/qwen38_suite_client.py gen   CKPT OUT --port 8010 [--limit N]
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
from pathlib import Path

SEED = 42
BFCL_HANDLER_MODEL = "Qwen/Qwen3-8B"  # BFCL prompt-mode Qwen3 handler (QwenHandler)
# FC mode: BFCL has no handler for "local vLLM OpenAI chat + tools" so we register a model key
# (below) backed by OpenAIHandler (chat.completions with `tools`, is_fc_model=True), subclassed
# to talk to the local server.  The key contains "FC" and a "/" (BFCL maps "/" <-> "_" in paths).
BFCL_FC_MODEL_KEY = "Qwen/Qwen3.8-Flash-Next-vLLM-FC"
BFCL_FC_MAX_TOKENS = 4096
NO_THINK_SUFFIX = "<think>\n\n</think>\n\n"  # == chat template with enable_thinking=false

LEGACY_DATASET_IDS = {
    "super_glue": "aps/super_glue",
    "openbookqa": "allenai/openbookqa",
    "winogrande": "allenai/winogrande",
}

MC8 = [
    ("arc_challenge", "acc_norm,none"),
    ("arc_easy", "acc_norm,none"),
    ("boolq", "acc,none"),
    ("hellaswag", "acc_norm,none"),
    ("mmlu", "acc,none"),
    ("openbookqa", "acc_norm,none"),
    ("rte", "acc,none"),
    ("winogrande", "acc,none"),
]


def dump(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, default=str) + "\n")
    tmp.replace(path)


# --------------------------------------------------------------------- MATH
def run_math(a) -> dict:
    from evalscope.run import run_task
    from evalscope.config import TaskConfig

    work = Path(a.output) / "evalscope_results"
    cfg = TaskConfig(
        model=a.checkpoint,
        generation_config={
            "max_tokens": 16384,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": SEED,
            "chat_template_kwargs": {"enable_thinking": False},
        },
        datasets=["gsm8k", "math_500"],
        dataset_args={"gsm8k": {"few_shot_num": 0}},
        api_url=f"http://127.0.0.1:{a.port}/v1",
        api_key="EMPTY",
        timeout=3600,
        work_dir=str(work),
        eval_batch_size=32,
        eval_type="service",
        limit=a.limit,
        seed=SEED,
    )
    dump(Path(a.output) / "resolved_task_config.json", cfg.__dict__)
    run_task(cfg)

    out = {}
    for ds, key in (("gsm8k", "gsm8k"), ("math_500", "math500")):
        reports = sorted(glob.glob(str(work / "**" / "reports" / "**" / f"{ds}.json"), recursive=True))
        if not reports:
            raise RuntimeError(f"no evalscope report for {ds} under {work}")
        report = json.load(open(reports[-1]))
        score = report.get("score")
        n = sum(
            sub.get("num", 0)
            for cat in report.get("metrics", [{}])[0].get("categories", [])
            for sub in cat.get("subsets", [])
        )
        if score is None or n == 0:
            raise RuntimeError(f"unparseable evalscope report {reports[-1]}")
        out[key] = {"score": float(score), "n": int(n), "raw": reports[-1]}
    return out


# --------------------------------------------------------------------- BFCL
BFCL_CATEGORIES = {
    "non_live": ["simple", "multiple", "parallel", "parallel_multiple", "java", "javascript", "irrelevance"],
    "live": ["live_simple", "live_multiple", "live_parallel", "live_parallel_multiple", "live_irrelevance", "live_relevance"],
    "multi_turn": ["multi_turn_base", "multi_turn_miss_func", "multi_turn_miss_param", "multi_turn_long_context"],
}


def parse_bfcl_categories(spec, default_limit):
    """'multi_turn_base:50,simple:50,live_simple' -> {category: limit_or_None}; None spec = all."""
    all_cats = sum(BFCL_CATEGORIES.values(), [])
    if not spec:
        return {c: default_limit for c in all_cats}
    out = {}
    for item in (x.strip() for x in spec.split(",") if x.strip()):
        name, _, lim = item.partition(":")
        if name not in all_cats:
            raise ValueError(f"unknown BFCL category {name!r}; valid: {all_cats}")
        out[name] = int(lim) if lim else default_limit
    return out


def register_fc_handler(port, served_model):
    """Register BFCL_FC_MODEL_KEY -> OpenAI-style FC handler bound to the local vLLM server.
    Imports bfcl_eval only (no network, no GPU).  Returns the handler class."""
    import dataclasses

    os.environ.setdefault("OPENAI_API_KEY", "EMPTY")  # parent __init__ builds a client from it
    from bfcl_eval.constants.model_config import MODEL_CONFIG_MAPPING
    from bfcl_eval.model_handler.api_inference.openai import OpenAIHandler
    from openai import OpenAI

    class LocalVLLMFCHandler(OpenAIHandler):
        def __init__(self, model_name, temperature) -> None:
            super().__init__(model_name, temperature)
            self.client = OpenAI(base_url=f"http://127.0.0.1:{port}/v1", api_key="EMPTY",
                                 timeout=3600, max_retries=2)

        def _query_FC(self, inference_data: dict):
            message = inference_data["message"]
            tools = inference_data["tools"]
            inference_data["inference_input_log"] = {"message": repr(message), "tools": tools}
            kwargs = dict(
                messages=message,
                model=served_model,
                temperature=0.0,
                max_tokens=BFCL_FC_MAX_TOKENS,
                extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            )
            if len(tools) > 0:
                kwargs["tools"] = tools
            return self.generate_with_backoff(**kwargs)

    base = MODEL_CONFIG_MAPPING["gpt-4o-2024-11-20-FC"]  # OpenAIHandler, is_fc_model, underscore_to_dot
    MODEL_CONFIG_MAPPING[BFCL_FC_MODEL_KEY] = dataclasses.replace(
        base, model_name=BFCL_FC_MODEL_KEY, display_name="Qwen3.8-Flash-Next (vLLM FC)",
        url="", org="Qwen", license="apache-2.0", model_handler=LocalVLLMFCHandler,
        input_price=None, output_price=None, is_fc_model=True)
    return LocalVLLMFCHandler


def run_bfcl(a) -> dict:
    root = Path(a.output).resolve() / "bfcl_root"
    root.mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(root)
    os.environ["VLLM_ENDPOINT"] = "127.0.0.1"
    os.environ["VLLM_PORT"] = str(a.port)

    import bfcl_eval
    from bfcl_eval import _llm_response_generation as gen
    from bfcl_eval.constants import category_mapping as cm
    from bfcl_eval.eval_checker import eval_runner, eval_runner_helper as helper
    from bfcl_eval.model_handler.local_inference.qwen import QwenHandler
    from bfcl_eval.utils import load_file
    from importlib.metadata import version

    fc = getattr(a, "bfcl_mode", "prompt") == "fc"
    prefix = "bfcl_fc_" if fc else "bfcl_"

    # Thinking off: the BFCL handler builds the ChatML prompt by hand and ends it
    # with "<|im_start|>assistant\n"; Qwen3.8's template with enable_thinking=false
    # appends "<think>\n\n</think>\n\n" after that.  Do the same.
    orig_format = QwenHandler._format_prompt

    def no_think_format(self, messages, function):
        return orig_format(self, messages, function) + NO_THINK_SUFFIX

    if fc:
        handler_model = BFCL_FC_MODEL_KEY
        register_fc_handler(a.port, a.checkpoint)
    else:
        handler_model = BFCL_HANDLER_MODEL
        QwenHandler._format_prompt = no_think_format
    # temperature 0 (BFCL default is 0.001).
    categories = BFCL_CATEGORIES
    cat_limits = parse_bfcl_categories(getattr(a, "bfcl_categories", None), a.limit)
    all_cats = list(cat_limits)
    partial = set(all_cats) != set(sum(categories.values(), []))
    result_dir = root / "result"
    score_dir = root / "score"

    ids_file = root / "test_case_ids_to_generate.json"
    use_ids = any(v is not None for v in cat_limits.values())
    selected_ids: set[str] = set()
    if use_ids:
        sel = {}
        for c in all_cats:
            entries = load_file(gen.PROMPT_PATH / cm.TEST_FILE_MAPPING[c])
            sel[c] = [e["id"] for e in entries[: cat_limits[c]]]
            selected_ids.update(sel[c])
        dump(ids_file, sel)

    argv = [
        "--model", handler_model,
        "--temperature", "0",
        "--num-threads", "32",
        "--skip-server-setup",
        "--local-model-path", a.checkpoint,
        "--result-dir", str(result_dir),
        "--allow-overwrite",
    ]
    if use_ids:
        argv += ["--test-category", "all", "--run-ids"]
    else:
        argv += ["--test-category"] + all_cats
    sys.argv = ["bfcl-generate"] + argv
    args = gen.get_args()
    args.result_dir = Path(args.result_dir)
    gen.main(args)

    # Evaluate.  With --limit the shipped prompt / answer files are filtered to the
    # generated ids (BFCL otherwise requires result/prompt/answer to be same length).
    orig_load = eval_runner.load_file

    def filtered_load(path, sort_by_id=False):
        rows = orig_load(path, sort_by_id=sort_by_id)
        if use_ids and str(path).startswith(str(gen.PROMPT_PATH)):
            rows = [r for r in rows if r["id"] in selected_ids]
        return rows

    eval_runner.load_file = filtered_load
    eval_runner.main([handler_model], all_cats, str(result_dir), str(score_dir))

    # Aggregate exactly as BFCL v3 generate_leaderboard_csv does, but with full
    # float precision instead of the rounded percentage CSV.
    table: dict = {}
    helper.update_leaderboard_table_with_local_score_file(table, score_dir)
    model_key = handler_model.replace("/", "_")
    value = table[model_key]
    g = lambda c: helper.get_category_score(value, c)
    missing = [c for c in all_cats if c not in value]
    if missing:
        raise RuntimeError(f"BFCL categories missing from scores: {missing}")
    if not partial:
        simple = helper.calculate_unweighted_accuracy([g("simple"), g("java"), g("javascript")])
        non_live = helper.calculate_unweighted_accuracy(
            [simple, g("multiple"), g("parallel"), g("parallel_multiple"), g("irrelevance")],
            display_na_if_category_missing=False,
        )
        live = helper.calculate_weighted_accuracy(
            [g(c) for c in categories["live"]], display_na_if_category_missing=False
        )
        multi = helper.calculate_unweighted_accuracy(
            [g(c) for c in categories["multi_turn"]], display_na_if_category_missing=False
        )
        overall = helper.calculate_unweighted_accuracy([live, non_live, multi], display_na_if_category_missing=False)
        groups = {"non_live": non_live, "live": live, "multi_turn": multi, "overall": overall}
    else:
        # Category slice (smoke / A-B test): group aggregates use only the selected categories
        # (same weighting as above); a group with no selected category is None.  Not comparable
        # to full-run numbers; "partial" is recorded in the result.
        def agg(cats, weighted):
            cats = [c for c in cats if c in all_cats]
            if not cats:
                return None
            f = helper.calculate_weighted_accuracy if weighted else helper.calculate_unweighted_accuracy
            return f([g(c) for c in cats], display_na_if_category_missing=False)

        groups = {"non_live": agg(categories["non_live"], False), "live": agg(categories["live"], True),
                  "multi_turn": agg(categories["multi_turn"], False)}
        present = [v for v in groups.values() if v is not None]
        groups["overall"] = helper.calculate_unweighted_accuracy(present, display_na_if_category_missing=False)

    per_cat = {c: {"accuracy": value[c]["accuracy"], "n": value[c]["total_count"]} for c in all_cats}
    return {
        **{prefix + k: ({"score": v["accuracy"], "n": v["total_count"]} if v is not None
                        else {"score": None, "n": 0}) for k, v in groups.items()},
        "partial": partial,
        "categories": cat_limits,
        "per_category": per_cat,
        "bfcl_eval_version": version("bfcl-eval"),
        "handler": (f"{BFCL_FC_MODEL_KEY} -> OpenAIHandler subclass (FC mode, chat.completions with tools against "
                    f"vLLM, temperature 0, max_tokens {BFCL_FC_MAX_TOKENS}, chat_template_kwargs enable_thinking=false)"
                    if fc else
                    f"{BFCL_HANDLER_MODEL} -> bfcl_eval.model_handler.local_inference.qwen.QwenHandler "
                    "(prompt mode, completions endpoint, thinking disabled via '<think>\\n\\n</think>\\n\\n' suffix)"),
        "aggregation": "BFCL v3 generate_leaderboard_csv: non_live = unweighted mean of [simple(mean py/java/js), multiple, "
                       "parallel, parallel_multiple, irrelevance]; live = count-weighted mean of 6 live categories; "
                       "multi_turn = unweighted mean of 4 categories; overall = unweighted mean of (live, non_live, multi_turn).",
        "raw": str(root),
    }


# --------------------------------------------------------------------- GEN
def _lm_eval(a, model, model_args, tasks, apply_chat_template, gen_kwargs, out_name):
    # lm-eval 0.4.9.1 references transformers.AutoModelForVision2Seq at import time; it was
    # renamed in transformers 5 (needed here for the Qwen3.8 tokenizer/config).  Only the
    # API-client models are used, so aliasing is behaviour-neutral.
    import transformers

    if not hasattr(transformers, "AutoModelForVision2Seq"):
        lazy_cls = type(transformers)
        orig_getattr = lazy_cls.__getattr__

        def _getattr(self, name, _orig=orig_getattr):
            if name == "AutoModelForVision2Seq":
                return _orig(self, "AutoModelForImageTextToText")
            return _orig(self, name)

        lazy_cls.__getattr__ = _getattr
    import datasets

    # boolq / rte / openbookqa / winogrande point at legacy canonical dataset ids, which the
    # current huggingface_hub (required by transformers 5) rejects.  Map them to their
    # namespaced hub repos (same data).
    if not getattr(datasets.load_dataset, "_reap_patched", False):
        _orig_load = datasets.load_dataset

        def _load(path, *args, **kwargs):
            if path == "google/IFEval":
                # The hub card declares a 'Json' feature type unknown to datasets 3.6;
                # read the raw jsonl (identical rows) instead.
                from huggingface_hub import hf_hub_download

                f = hf_hub_download("google/IFEval", "ifeval_input_data.jsonl", repo_type="dataset")
                return _orig_load("json", data_files={"train": f})
            return _orig_load(LEGACY_DATASET_IDS.get(path, path), *args, **kwargs)

        _load._reap_patched = True
        datasets.load_dataset = _load
    import lm_eval
    from lm_eval.tasks import TaskManager

    res = lm_eval.simple_evaluate(
        model=model,
        model_args=model_args,
        tasks=tasks,
        num_fewshot=0,
        limit=a.limit,
        batch_size=1,
        apply_chat_template=apply_chat_template,
        fewshot_as_multiturn=False,
        gen_kwargs=gen_kwargs,
        log_samples=True,
        random_seed=SEED,
        numpy_random_seed=SEED,
        torch_random_seed=SEED,
        fewshot_random_seed=SEED,
        task_manager=TaskManager(),
    )
    samples = res.pop("samples", {})
    dump(Path(a.output) / f"{out_name}_results.json", res)
    sdir = Path(a.output) / f"{out_name}_samples"
    sdir.mkdir(parents=True, exist_ok=True)
    for t, rows in samples.items():
        with open(sdir / f"{t}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r, default=str) + "\n")
    dump(Path(a.output) / f"{out_name}_resolved_task_configs.json", res.get("configs", {}))
    return res


def _count(res, task):
    ns = res.get("n-samples", {})
    if task in ns:
        return ns[task]["effective"]
    # group: sum over subtasks
    subs = res.get("group_subtasks", {}).get(task, [])
    return sum(_count(res, s) for s in subs)


def run_gen(a) -> dict:
    base = f"http://127.0.0.1:{a.port}/v1"
    out = {}

    mc_args = dict(
        model=a.checkpoint, base_url=f"{base}/completions", tokenizer=a.checkpoint,
        tokenizer_backend="huggingface", num_concurrent=32, max_retries=5, timeout=1200,
        trust_remote_code=True, seed=SEED,
    )
    res = _lm_eval(a, "local-completions", mc_args, [t for t, _ in MC8], False, None, "mc8")
    for task, metric in MC8:
        out[task] = {"score": float(res["results"][task][metric]), "n": int(_count(res, task)),
                     "metric": metric.split(",")[0], "raw": str(Path(a.output) / "mc8_results.json")}

    chat_args = dict(
        model=a.checkpoint, base_url=f"{base}/chat/completions", tokenizer=a.checkpoint,
        tokenizer_backend="huggingface", num_concurrent=32, max_retries=5, timeout=3600,
        trust_remote_code=True, seed=SEED,
    )
    gk = {"temperature": 0.0, "max_gen_toks": 2048, "do_sample": False,
          "chat_template_kwargs": {"enable_thinking": False}}
    res = _lm_eval(a, "local-chat-completions", chat_args, ["ifeval", "bbh_cot_zeroshot"], True, gk, "chat")
    out["ifeval"] = {"score": float(res["results"]["ifeval"]["prompt_level_strict_acc,none"]),
                     "n": int(_count(res, "ifeval")), "metric": "prompt_level_strict_acc",
                     "raw": str(Path(a.output) / "chat_results.json")}
    out["bbh"] = {"score": float(res["results"]["bbh_cot_zeroshot"]["exact_match,flexible-extract"]
                                 if "exact_match,flexible-extract" in res["results"]["bbh_cot_zeroshot"]
                                 else res["results"]["bbh_cot_zeroshot"]["exact_match,none"]),
                  "n": int(_count(res, "bbh_cot_zeroshot")), "metric": "exact_match (flexible-extract, lm-eval group headline)",
                  "raw": str(Path(a.output) / "chat_results.json")}
    return out


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("suite", choices=["math", "bfcl", "gen"])
    p.add_argument("checkpoint")
    p.add_argument("output")
    p.add_argument("--port", type=int, default=8010)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--bfcl-mode", choices=["prompt", "fc"], default="prompt")
    p.add_argument("--bfcl-categories", default=None,
                   help="comma list of BFCL categories, each optionally ':N' (first N entries), "
                        "e.g. multi_turn_base:50,simple:50,live_simple:50; default all (--limit applies)")
    a = p.parse_args()
    a.output = str(Path(a.output).resolve())
    Path(a.output).mkdir(parents=True, exist_ok=True)
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    result = {"math": run_math, "bfcl": run_bfcl, "gen": run_gen}[a.suite](a)
    dump(Path(a.output) / "suite_result.json", result)
    print("SUITE_RESULT " + json.dumps({k: (v.get("score") if isinstance(v, dict) else None) for k, v in result.items()}))


if __name__ == "__main__":
    main()
