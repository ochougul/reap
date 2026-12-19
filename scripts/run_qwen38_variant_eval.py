"""Evaluate one materialized Qwen3.8 checkpoint on the campaign benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PORT = 8010
BASE_URL = f"http://127.0.0.1:{PORT}/v1"

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"
os.environ["REAP_VLLM_ENABLE_EXPERT_PARALLEL"] = "true"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
sys.path.insert(0, str(ROOT / "third-party" / "evalplus"))
sys.path.insert(0, str(ROOT / "third-party" / "LiveCodeBench"))

from evalplus.data import get_human_eval_plus, get_mbpp_plus
from evalplus.evaluate import evaluate as evalplus_evaluate
from evalplus.gen.util import openai_request
from lcb_runner.runner.main import get_args_dict, main as lcb_main
from reap.args import EvalArgs, ModelArgs
from reap.eval import _set_livecodebench_request_seed, start_server


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def render_campaign_report() -> None:
    if os.environ.get("QWEN38_SKIP_CAMPAIGN_REPORT") == "1":
        return
    subprocess.run(
        [
            str(ROOT / ".venv" / "calib" / "bin" / "python"),
            str(ROOT / "scripts" / "render_qwen38_campaign_report.py"),
        ],
        cwd=ROOT,
        check=True,
    )


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def dump_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prior_evaluation_roots(output_root: Path) -> list[Path]:
    experiment_dir = output_root.parent.parent
    current_attempt = output_root.parent
    roots = [
        path / "evaluation"
        for path in experiment_dir.glob("attempt_*")
        if path.is_dir() and path != current_attempt
    ]
    return sorted(
        (path for path in roots if path.is_dir()),
        key=lambda path: int(path.parent.name.removeprefix("attempt_")),
    )


def _safe_artifact(root: Path, relative_path: str) -> Path:
    path = (root / relative_path).resolve()
    if root.resolve() not in path.parents:
        raise RuntimeError(f"Refusing artifact path outside evaluation root: {relative_path}")
    return path


def reuse_compatible_settings(previous: dict, current: dict) -> bool:
    """Allow reuse across timeout/retry-policy changes when model settings match."""
    transient = {
        "evalplus_request_timeout_seconds",
        "evalplus_request_attempts",
        "livecodebench_timeout_seconds",
    }
    previous_core = {key: value for key, value in previous.items() if key not in transient}
    current_core = {key: value for key, value in current.items() if key not in transient}
    return previous_core == current_core


def reuse_prior_evaluation_data(
    checkpoint: Path, output_root: Path, settings: dict
) -> dict:
    """Reuse verified benchmark artifacts and resumable EvalPlus samples."""
    experiment_dir = output_root.parent.parent
    sources = []
    for source_root in prior_evaluation_roots(output_root):
        summary_path = source_root / "summary.json"
        if not summary_path.is_file():
            continue
        try:
            summary = load_json(summary_path)
        except (OSError, json.JSONDecodeError):
            continue
        if summary.get("checkpoint") != str(checkpoint) or not reuse_compatible_settings(
            summary.get("settings", {}), settings
        ):
            continue
        sources.append((source_root, summary))

    reused = {"validated_benchmarks": {}, "partial_samples": {}}
    expected = {
        "livecodebench": 182,
        "humaneval_plus": 164,
        "mbpp_plus": 378,
    }

    # Continue LiveCodeBench from the best saved generation set. These rows are
    # never accepted directly: the current runner regenerates missing entries,
    # grades all questions, and writes a newly validated score artifact.
    lcb_candidates = []
    for source_root, _ in sources:
        generation_files = sorted(
            (source_root / "livecodebench").glob("*codegeneration_1_0.0.json")
        )
        for generation_path in generation_files:
            try:
                generated = load_json(generation_path)
                if not isinstance(generated, list) or len(generated) != expected["livecodebench"]:
                    continue
                coverage = sum(
                    isinstance(item, dict)
                    and isinstance(item.get("output_list"), list)
                    and len(item["output_list"]) == 1
                    and bool(item["output_list"][0])
                    for item in generated
                )
                lcb_candidates.append(
                    (coverage, source_root, generation_path, generated)
                )
            except (OSError, json.JSONDecodeError):
                continue
    if lcb_candidates:
        merged_by_id = {}
        for _, source_root, _, generated in sorted(lcb_candidates, key=lambda item: item[1].name):
            for item in generated:
                question_id = item.get("question_id")
                if question_id is None:
                    continue
                prior = merged_by_id.get(question_id)
                has_output = (
                    isinstance(item.get("output_list"), list)
                    and len(item["output_list"]) == 1
                    and bool(item["output_list"][0])
                )
                prior_has_output = (
                    prior is not None
                    and isinstance(prior.get("output_list"), list)
                    and len(prior["output_list"]) == 1
                    and bool(prior["output_list"][0])
                )
                if has_output or not prior_has_output:
                    merged_by_id[question_id] = item
        best = max(lcb_candidates, key=lambda item: item[0])
        _, _, source_generation, _ = best
        merged = [merged_by_id.get(item.get("question_id"), item) for item in best[3]]
        destination = output_root / "livecodebench" / source_generation.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        dump_json(destination, merged)
        reused["partial_livecodebench_generation"] = {
            "from_attempts": sorted(
                {str(item[1].relative_to(experiment_dir)) for item in lcb_candidates}
            ),
            "rows": len(merged),
            "nonempty_outputs": sum(
                isinstance(item.get("output_list"), list)
                and len(item["output_list"]) == 1
                and bool(item["output_list"][0])
                for item in merged
            ),
            "destination": str(destination.relative_to(output_root)),
        }

    # Copy only files whose hashes are recorded in a prior validated score.
    for label in ("livecodebench", "humaneval_plus", "mbpp_plus"):
        for source_root, _ in reversed(sources):
            source_score_path = source_root / label / "validated_score.json"
            if not source_score_path.is_file():
                continue
            try:
                score = load_json(source_score_path)
                if label == "livecodebench":
                    if (
                        score.get("benchmark") != "LiveCodeBench"
                        or score.get("total") != expected[label]
                        or score.get("generated_items") != expected[label]
                        or score.get("graded_items") != expected[label]
                        or abs(float(score["pass_at_1"]) - score["passed"] / expected[label]) > 1e-12
                    ):
                        continue
                    artifacts = score["sha256"]
                else:
                    if (
                        score.get("task") != label
                        or score.get("evaluated_tasks") != expected[label]
                        or abs(
                            float(score["pass_at_1_plus"])
                            - score["correct_tasks"] / expected[label]
                        ) > 1e-12
                    ):
                        continue
                    artifacts = {score["output"]: score["output_sha256"]}

                verified = {}
                for relative_path, expected_hash in artifacts.items():
                    source_file = _safe_artifact(source_root, relative_path)
                    if not source_file.is_file() or sha256(source_file) != expected_hash:
                        raise RuntimeError(f"Prior artifact failed hash validation: {source_file}")
                    verified[relative_path] = expected_hash
            except (KeyError, TypeError, ValueError, OSError, RuntimeError, json.JSONDecodeError):
                continue

            for relative_path in verified:
                source_file = _safe_artifact(source_root, relative_path)
                destination = output_root / relative_path
                destination.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source_file, destination)
            score["reused_from"] = str(source_root.relative_to(experiment_dir))
            score["reused_artifact_hashes"] = verified
            destination_score = output_root / label / "validated_score.json"
            destination_score.parent.mkdir(parents=True, exist_ok=True)
            dump_json(destination_score, score)
            reused["validated_benchmarks"][label] = {
                "from": str(source_root.relative_to(experiment_dir)),
                "artifact_hashes": verified,
            }
            break

    # EvalPlus resumes from its existing JSONL samples. Merge unique task rows,
    # preferring the most recent compatible attempt, and keep raw/sanitized pairs.
    dataset_names = {"humaneval_plus": "humaneval", "mbpp_plus": "mbpp"}
    for label, dataset in dataset_names.items():
        if label in reused["validated_benchmarks"]:
            continue
        merged: dict[str, tuple[dict, dict]] = {}
        source_names = []
        for source_root, _ in sources:
            sample_root = source_root / label / "samples" / dataset
            sanitized_paths = [
                path for path in sample_root.glob("*.jsonl")
                if not path.name.endswith(".raw.jsonl")
            ]
            for sanitized_path in sanitized_paths:
                raw_path = sanitized_path.with_name(
                    sanitized_path.name.removesuffix(".jsonl") + ".raw.jsonl"
                )
                if not raw_path.is_file():
                    continue
                try:
                    sanitized = [json.loads(line) for line in sanitized_path.read_text().splitlines() if line.strip()]
                    raw = [json.loads(line) for line in raw_path.read_text().splitlines() if line.strip()]
                    raw_by_task = {item["task_id"]: item for item in raw}
                    for item in sanitized:
                        task_id = item["task_id"]
                        if task_id in raw_by_task:
                            merged[task_id] = (item, raw_by_task[task_id])
                except (KeyError, OSError, json.JSONDecodeError):
                    continue
                if sanitized:
                    source_names.append(str(source_root.relative_to(experiment_dir)))

        if not merged:
            continue
        # Filenames encode the same model/checkpoint and decoding settings.
        sample_dirs = [
            source_root / label / "samples" / dataset
            for source_root, _ in sources
            if (source_root / label / "samples" / dataset).is_dir()
        ]
        if not sample_dirs:
            continue
        sample_files = [
            path for path in sample_dirs[-1].glob("*.jsonl")
            if not path.name.endswith(".raw.jsonl")
        ]
        if not sample_files:
            continue
        sanitized_name = sample_files[0].name
        raw_name = sanitized_name.removesuffix(".jsonl") + ".raw.jsonl"
        target_dir = output_root / label / "samples" / dataset
        target_dir.mkdir(parents=True, exist_ok=True)
        sanitized_target = target_dir / sanitized_name
        raw_target = target_dir / raw_name
        with sanitized_target.open("w") as sanitized_out, raw_target.open("w") as raw_out:
            for sanitized, raw in merged.values():
                sanitized_out.write(json.dumps(sanitized) + "\n")
                raw_out.write(json.dumps(raw) + "\n")
        reused["partial_samples"][label] = {
            "from_attempts": sorted(set(source_names)),
            "task_rows": len(merged),
            "sanitized_samples": str(sanitized_target.relative_to(output_root)),
            "raw_samples": str(raw_target.relative_to(output_root)),
        }
    return reused


def load_validated_livecodebench_score(output_root: Path) -> dict | None:
    score_path = output_root / "livecodebench" / "validated_score.json"
    if not score_path.is_file():
        return None
    try:
        score = load_json(score_path)
        expected = 182
        if (
            score.get("benchmark") != "LiveCodeBench"
            or score.get("total") != expected
            or score.get("generated_items") != expected
            or score.get("graded_items") != expected
            or abs(float(score["pass_at_1"]) - score["passed"] / expected) > 1e-12
        ):
            return None
        artifacts = score["sha256"]
        for relative_path, expected_hash in artifacts.items():
            path = _safe_artifact(output_root, relative_path)
            if not path.is_file() or sha256(path) != expected_hash:
                return None
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError, RuntimeError):
        return None
    return score


def load_validated_evalplus_score(
    output_root: Path, label: str, expected_tasks: int
) -> dict | None:
    score_path = output_root / label / "validated_score.json"
    if not score_path.is_file():
        return None
    try:
        score = load_json(score_path)
        if (
            score.get("task") != label
            or score.get("evaluated_tasks") != expected_tasks
            or abs(
                float(score["pass_at_1_plus"])
                - score["correct_tasks"] / expected_tasks
            )
            > 1e-12
        ):
            return None
        artifact = _safe_artifact(output_root, score["output"])
        if not artifact.is_file() or sha256(artifact) != score["output_sha256"]:
            return None
    except (KeyError, TypeError, ValueError, OSError, json.JSONDecodeError, RuntimeError):
        return None
    return score


def resolve_lcb_file(output_dir: Path, suffix: str) -> Path:
    candidates = [
        output_dir / f"Scenario.codegeneration_1_0.0{suffix}.json",
        output_dir / f"codegeneration_1_0.0{suffix}.json",
    ]
    existing = [path for path in candidates if path.is_file()]
    if len(existing) != 1:
        raise RuntimeError(
            f"Expected exactly one LiveCodeBench {suffix or 'generation'} file; "
            f"found {[str(path) for path in existing]}"
        )
    return existing[0]


def run_livecodebench(checkpoint: Path, output_root: Path) -> dict:
    output_dir = output_root / "livecodebench"
    output_dir.mkdir(parents=True, exist_ok=True)
    reused_score = load_validated_livecodebench_score(output_root)
    if reused_score is not None:
        print(
            "REUSE LiveCodeBench: "
            f"pass@1={reused_score['pass_at_1']:.12f} "
            f"({reused_score['passed']}/{reused_score['total']})",
            flush=True,
        )
        return reused_score
    request_timeout = int(os.environ.get("QWEN38_LCB_TIMEOUT_SECONDS", "120"))
    _set_livecodebench_request_seed(42)
    arguments = get_args_dict(
        model="Qwen/Qwen3.8-Flash-Next-FP8",
        local_model_path=str(checkpoint),
        n=1,
        codegen_n=1,
        temperature=0.0,
        top_p=1.0,
        max_tokens=16_384,
        evaluate=True,
        continue_existing=True,
        continue_existing_with_eval=True,
        timeout=request_timeout,
        openai_timeout=request_timeout,
        tensor_parallel_size=4,
        output_path=str(output_dir),
        start_date="2025-01-01",
        end_date="2025-04-30",
        enable_thinking=False,
        base_url=BASE_URL,
    )
    print("START LiveCodeBench 2025-01-01..2025-04-30", flush=True)
    expected = 182
    generation_passes = []
    for pass_number in range(1, 4):
        lcb_main(arguments)
        generated_path = resolve_lcb_file(output_dir, "")
        generated = load_json(generated_path)
        missing = [
            index
            for index, item in enumerate(generated)
            if len(item.get("output_list", [])) != 1
        ]
        generation_passes.append(
            {
                "pass": pass_number,
                "generated_items": len(generated),
                "missing_indices": missing,
                "missing_question_ids": [generated[index].get("question_id") for index in missing],
            }
        )
        if len(generated) == expected and not missing:
            break
        if pass_number == 3:
            raise RuntimeError(
                "LiveCodeBench generation remained incomplete after 3 passes: "
                f"generated={len(generated)}, expected={expected}, missing_indices={missing}"
            )

        # LiveCodeBench's continue_existing path filters empty generations and
        # regenerates only those problems. Remove prior grading outputs so the
        # next pass grades the full, updated generation set.
        for suffix in ("_eval", "_eval_all"):
            for name in (
                f"Scenario.codegeneration_1_0.0{suffix}.json",
                f"codegeneration_1_0.0{suffix}.json",
            ):
                (output_dir / name).unlink(missing_ok=True)
        print(
            f"LiveCodeBench continuation {pass_number + 1}/3: "
            f"retrying {len(missing)} empty responses",
            flush=True,
        )

    metrics_path = resolve_lcb_file(output_dir, "_eval")
    graded_path = resolve_lcb_file(output_dir, "_eval_all")
    metrics = load_json(metrics_path)
    graded = load_json(graded_path)
    if len(generated) != expected or len(graded) != expected:
        raise RuntimeError(
            f"LiveCodeBench incomplete: generated={len(generated)}, "
            f"graded={len(graded)}, expected={expected}"
        )
    if not metrics or "pass@1" not in metrics[0]:
        raise RuntimeError("LiveCodeBench aggregate metrics are missing pass@1")
    for index, (raw, item) in enumerate(zip(generated, graded)):
        if raw.get("question_id") != item.get("question_id"):
            raise RuntimeError(f"LiveCodeBench item order mismatch at {index}")
        if len(raw.get("output_list", [])) != 1:
            raise RuntimeError(f"LiveCodeBench generation {index} is incomplete")
        if len(item.get("output_list", [])) != 1 or len(item.get("graded_list", [])) != 1:
            raise RuntimeError(f"LiveCodeBench grade {index} is incomplete")
    passed = sum(bool(item["graded_list"][0]) for item in graded)
    score = float(metrics[0]["pass@1"])
    if abs(score - passed / expected) > 1e-12:
        raise RuntimeError(
            f"LiveCodeBench aggregate mismatch: pass@1={score}, items={passed}/{expected}"
        )
    result = {
        "benchmark": "LiveCodeBench",
        "passed": passed,
        "total": expected,
        "pass_at_1": score,
        "generated_items": len(generated),
        "graded_items": len(graded),
        "generation_passes": generation_passes,
        "empty_output_indices": [
            index
            for index, item in enumerate(generated)
            if len(item.get("output_list", [])) == 1 and not item["output_list"][0]
        ],
        "empty_output_question_ids": [
            generated[index].get("question_id")
            for index, item in enumerate(generated)
            if len(item.get("output_list", [])) == 1 and not item["output_list"][0]
        ],
        "empty_outputs_counted_as_incorrect": True,
        "raw_outputs": str(generated_path.relative_to(output_root)),
        "aggregate_metrics": str(metrics_path.relative_to(output_root)),
        "graded_items_path": str(graded_path.relative_to(output_root)),
        "sha256": {
            str(generated_path.relative_to(output_root)): sha256(generated_path),
            str(metrics_path.relative_to(output_root)): sha256(metrics_path),
            str(graded_path.relative_to(output_root)): sha256(graded_path),
        },
        "validated_at": now(),
    }
    dump_json(output_dir / "validated_score.json", result)
    print(f"FINISH LiveCodeBench: pass@1={score:.12f} ({passed}/{expected})", flush=True)
    return result


def patch_evalplus_request_settings() -> None:
    from openai import APIConnectionError, APITimeoutError, InternalServerError, RateLimitError

    retryable_errors = (
        APIConnectionError,
        APITimeoutError,
        InternalServerError,
        RateLimitError,
    )
    request_timeout = 300
    request_attempts = 3

    def make_request(
        client,
        message,
        model,
        max_tokens=512,
        temperature=1,
        n=1,
        enable_thinking=False,
        **kwargs,
    ):
        # Keep transient failures bounded per task. The campaign runner retains
        # its separate three-attempt policy for failures that outlast these tries.
        client = client.with_options(timeout=request_timeout, max_retries=0)
        kwargs["top_p"] = 1.0
        kwargs["max_completion_tokens"] = max_tokens
        kwargs["seed"] = 42
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(request_attempts):
            try:
                return client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": message}],
                    temperature=temperature,
                    n=n,
                    **kwargs,
                )
            except retryable_errors:
                if attempt + 1 == request_attempts:
                    raise
                time.sleep(2**attempt)

    async def async_make_request(
        client,
        message,
        model,
        max_tokens=512,
        temperature=1,
        n=1,
        enable_thinking=False,
        **kwargs,
    ):
        # Keep transient failures bounded per task. The campaign runner retains
        # its separate three-attempt policy for failures that outlast these tries.
        client = client.with_options(timeout=request_timeout, max_retries=0)
        kwargs["top_p"] = 1.0
        kwargs["max_completion_tokens"] = max_tokens
        kwargs["seed"] = 42
        if not enable_thinking:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": False}}
        for attempt in range(request_attempts):
            try:
                return await client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": message}],
                    temperature=temperature,
                    n=n,
                    **kwargs,
                )
            except retryable_errors:
                if attempt + 1 == request_attempts:
                    raise
                await asyncio.sleep(2**attempt)

    def make_auto_request(*args, **kwargs):
        return make_request(*args, **kwargs)

    async def async_make_auto_request(*args, **kwargs):
        return await async_make_request(*args, **kwargs)

    openai_request.make_request = make_request
    openai_request.async_make_request = async_make_request
    openai_request.make_auto_request = make_auto_request
    openai_request.async_make_auto_request = async_make_auto_request


def run_evalplus(
    checkpoint: Path, output_root: Path, dataset: str, label: str, expected_tasks: int
) -> dict:
    reused_score = load_validated_evalplus_score(output_root, label, expected_tasks)
    if reused_score is not None:
        print(
            f"REUSE {label}: pass@1+={reused_score['pass_at_1_plus']:.12f} "
            f"({reused_score['correct_tasks']}/{reused_score['evaluated_tasks']})",
            flush=True,
        )
        return reused_score
    patch_evalplus_request_settings()
    output_dir = output_root / label
    output_dir.mkdir(parents=True, exist_ok=True)
    output_file = output_dir / f"{dataset}_plus_results.json"
    print(f"START {label}", flush=True)
    evalplus_evaluate(
        dataset=dataset,
        root=str(output_dir / "samples"),
        output_file=str(output_file),
        parallel=32,
        model=str(checkpoint),
        backend="openai",
        base_url=BASE_URL,
        greedy=True,
        temperature=0.0,
        n_samples=1,
        parallel_tasks=32,
        enable_thinking=False,
        trust_remote_code=True,
    )
    results = load_json(output_file)
    evaluated = results.get("eval", {})
    if len(evaluated) != expected_tasks:
        raise RuntimeError(
            f"{label} incomplete: evaluated={len(evaluated)}, expected={expected_tasks}"
        )
    plus = results.get("pass_at_k", {}).get("plus", {})
    if "pass@1" not in plus:
        raise RuntimeError(f"{label} is missing its pass@1+ aggregate")
    correct = 0
    for task_id, samples in evaluated.items():
        if len(samples) != 1 or "plus_status" not in samples[0] or "base_status" not in samples[0]:
            raise RuntimeError(f"{label} item {task_id} is incomplete")
        correct += samples[0]["base_status"] == samples[0]["plus_status"] == "pass"
    score = float(plus["pass@1"])
    if abs(score - correct / expected_tasks) > 1e-12:
        raise RuntimeError(
            f"{label} aggregate mismatch: pass@1+={score}, items={correct}/{expected_tasks}"
        )
    result = {
        "task": label,
        "pass_at_1_plus": score,
        "correct_tasks": correct,
        "evaluated_tasks": len(evaluated),
        "output": str(output_file.relative_to(output_root)),
        "output_sha256": sha256(output_file),
        "validated_at": now(),
    }
    dump_json(output_dir / "validated_score.json", result)
    print(f"FINISH {label}: pass@1+={score:.12f} ({correct}/{expected_tasks})", flush=True)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    if not checkpoint.is_dir():
        raise FileNotFoundError(checkpoint)
    output.mkdir(parents=True, exist_ok=True)
    server_log = output / "logs" / "vllm_server.log"
    server_log.parent.mkdir(parents=True, exist_ok=True)
    eval_args = EvalArgs(greedy=True, vllm_port=PORT, server_log_file_name=str(server_log))
    model_args = ModelArgs(model_name=str(checkpoint))
    server = None
    summary = {
        "checkpoint": str(checkpoint),
        "settings": {
            "gpus": 4,
            "tensor_parallel_size": 4,
            "expert_parallel": True,
            "seed": 42,
            "greedy": True,
            "temperature": 0.0,
            "top_p": 1.0,
            "n": 1,
            "max_model_len": 32_768,
            "gpu_memory_utilization": 0.90,
            "evalplus_parallel_tasks": 32,
            "evalplus_request_timeout_seconds": 300,
            "evalplus_request_attempts": 3,
            "evalplus_thinking": False,
            "livecodebench_start_date": "2025-01-01",
            "livecodebench_end_date": "2025-04-30",
            "livecodebench_max_tokens": 16_384,
            "livecodebench_timeout_seconds": int(
                os.environ.get("QWEN38_LCB_TIMEOUT_SECONDS", "120")
            ),
        },
        "benchmark_order": [],
        "started_at": now(),
    }
    try:
        reuse = reuse_prior_evaluation_data(checkpoint, output, summary["settings"])
        summary["reused_evaluation_data"] = reuse
        dump_json(output / "reuse_manifest.json", reuse)
        required_benchmarks = {"livecodebench", "humaneval_plus", "mbpp_plus"}
        reused_benchmarks = set(reuse.get("validated_benchmarks", {}))
        if required_benchmarks.issubset(reused_benchmarks):
            print(
                "SKIP vLLM: all validated benchmark results were reused.",
                flush=True,
            )
        else:
            print(
                "START vLLM: TP=4, EP enabled, seed=42, max_model_len=32768, "
                "gpu_memory_utilization=0.90",
                flush=True,
            )
            _, server = start_server(
                str(checkpoint), model_args, eval_args, 42, str(server_log), PORT
            )
        summary["livecodebench"] = run_livecodebench(checkpoint, output)
        summary["benchmark_order"].append("LiveCodeBench")
        render_campaign_report()
        summary["humaneval_plus"] = run_evalplus(
            checkpoint, output, "humaneval", "humaneval_plus", len(get_human_eval_plus())
        )
        summary["benchmark_order"].append("HumanEval+")
        render_campaign_report()
        summary["mbpp_plus"] = run_evalplus(
            checkpoint, output, "mbpp", "mbpp_plus", len(get_mbpp_plus())
        )
        summary["benchmark_order"].append("MBPP+")
        render_campaign_report()
        summary["status"] = "completed"
        summary["completed_at"] = now()
        dump_json(output / "summary.json", summary)
        print("VARIANT_EVALUATION_VALIDATED " + json.dumps(summary, sort_keys=True), flush=True)
    except BaseException as exc:
        summary["status"] = "failed"
        summary["failed_at"] = now()
        summary["error"] = repr(exc)
        dump_json(output / "summary.json", summary)
        raise
    finally:
        if server is not None:
            print("STOP vLLM server", flush=True)
            server.send_signal(signal.SIGTERM)
            try:
                server.wait(timeout=60)
            except Exception:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
