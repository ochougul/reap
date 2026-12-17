"""Render the auditable Markdown report and result tables for the campaign."""

from __future__ import annotations

import csv
import json
from datetime import datetime
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts" / "qwen3.8_flash_next_rp_exp"


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def attempt_error(campaign: Path, attempt: dict) -> str:
    """Prefer the evaluator's root error over the runner's generic exit code."""
    error = attempt.get("error")
    output = attempt.get("output")
    if output:
        summary_path = campaign / output / "summary.json"
        if summary_path.is_file():
            try:
                error = load_json(summary_path).get("error") or error
            except (OSError, json.JSONDecodeError):
                pass
    return error or "—"


def display_score(value: str, count: str = "", total: str = "") -> str:
    if value in {"", None}:
        return "—"
    # Keep the exact float representation emitted by the evaluator in the report.
    score = str(value)
    if count and total:
        return f"{score} ({count}/{total})"
    return score


def result_table(
    rows: list[dict], ratio: str, dense: dict, experiments: list[dict]
) -> list[str]:
    selected = [row for row in rows if row["variant"] == "Dense" or row["pruning_ratio"] == ratio]
    experiment_status = {
        (
            item["variant"],
            f"{item['pruning_ratio']:.2f}",
            "" if item.get("lambda") is None else f"{item['lambda']:.2f}",
        ): item.get("status", "not_started").replace("_", " ")
        for item in experiments
    }
    experiment_by_key = {
        (
            item["variant"],
            f"{item['pruning_ratio']:.2f}",
            "" if item.get("lambda") is None else f"{item['lambda']:.2f}",
        ): item
        for item in experiments
    }
    lines = [
        "| Variant | LiveCodeBench pass@1 | HumanEval+ pass@1 | MBPP+ pass@1 | Status |",
        "|---|---:|---:|---:|---|",
    ]
    for row in selected:
        name = row["variant"]
        record = experiment_by_key.get(
            (row["variant"], row["pruning_ratio"], row["lambda"]), {}
        )
        scores = record.get("scores", {})
        humaneval = scores.get("humaneval_plus", {})
        mbpp = scores.get("mbpp_plus", {})
        if name == "Dense":
            humaneval = dense.get("humaneval_plus", {})
            mbpp = dense.get("mbpp_plus", {})
        if row["variant"] == "RSEP":
            name += f" λ={row['lambda']}"
        lines.append(
            "| "
            + " | ".join(
                [
                    name,
                    display_score(
                        row["livecodebench_score"],
                        row["livecodebench_passed"],
                        row["livecodebench_total"],
                    ),
                    display_score(
                        row["humaneval_plus"],
                        str(humaneval.get("correct_tasks", "")),
                        str(humaneval.get("evaluated_tasks", "")),
                    ),
                    display_score(
                        row["mbpp_plus"],
                        str(mbpp.get("correct_tasks", "")),
                        str(mbpp.get("evaluated_tasks", "")),
                    ),
                    (
                        row["status"].replace("_", " ")
                        if row["variant"] == "Dense"
                        else experiment_status.get(
                            (row["variant"], row["pruning_ratio"], row["lambda"]),
                            row["status"].replace("_", " "),
                        )
                    ),
                ]
            )
            + " |"
        )
    return lines


def numbered_result_table(
    rows: list[dict], dense: dict, experiments: list[dict]
) -> list[str]:
    """Render every planned experiment, retaining its number and full score coverage."""
    by_key = {
        (
            item["variant"],
            f"{item['pruning_ratio']:.2f}",
            "" if item.get("lambda") is None else f"{item['lambda']:.2f}",
        ): item
        for item in experiments
    }
    lines = [
        "| # | Method | Pruning | λ | LiveCodeBench pass@1 (correct/182) | HumanEval+ pass@1 (correct/164) | MBPP+ pass@1 (correct/378) | Status |",
        "|---:|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        if row["variant"] == "Dense":
            number = "1"
            ratio = "—"
            lambda_value = "—"
            humaneval = dense.get("humaneval_plus", {})
            mbpp = dense.get("mbpp_plus", {})
            status = "completed" if dense.get("status") == "dense_completed" else dense.get("status", "unknown").replace("_", " ")
        else:
            record = by_key.get(
                (row["variant"], row["pruning_ratio"], row["lambda"]), {}
            )
            number = str(record.get("number", "—"))
            ratio = f"{float(row['pruning_ratio']) * 100:.0f}%"
            lambda_value = row["lambda"] or "—"
            scores = record.get("scores", {})
            humaneval = scores.get("humaneval_plus", {})
            mbpp = scores.get("mbpp_plus", {})
            status = record.get("status", row["status"]).replace("_", " ")
        lines.append(
            "| "
            + " | ".join(
                [
                    number,
                    row["variant"],
                    ratio,
                    lambda_value,
                    display_score(row["livecodebench_score"], row["livecodebench_passed"], row["livecodebench_total"]),
                    display_score(row["humaneval_plus"], str(humaneval.get("correct_tasks", "")), str(humaneval.get("evaluated_tasks", ""))),
                    display_score(row["mbpp_plus"], str(mbpp.get("correct_tasks", "")), str(mbpp.get("evaluated_tasks", ""))),
                    status,
                ]
            )
            + " |"
        )
    return lines


def smoke_table(campaign: Path, smoke: dict, history: list[dict]) -> list[str]:
    smoke_records = [*history, smoke] if smoke else list(history)
    manifests = []
    seen = set()
    for record in smoke_records:
        manifest_name = record.get("manifest")
        if not manifest_name or manifest_name in seen:
            continue
        manifest_path = campaign / manifest_name
        if manifest_path.is_file():
            manifests.append((manifest_name, load_json(manifest_path)))
            seen.add(manifest_name)
    if not manifests:
        return []
    population = manifests[0][1]["population"]
    lines = [
        "## Calibration batch-size smoke results",
        "",
        f"Population: {population['selection']} ({population['examples']} examples, "
        f"{population['tokens']:,} valid tokens). Packing and truncation were disabled; "
        "the 100 longest approved examples were used to stress memory.",
        "",
        "Each row is a separate trial. Higher batch sizes were retried sequentially after the initial failures.",
        "",
        "| Trial | Batch | Status / failure | Requested / retained examples | Forward passes | Valid tokens | Wall / calibration (s) | Tokens / sec | Peak GPU memory | Runtime override | Log |",
        "|---|---:|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for manifest_name, manifest in manifests:
        for run in manifest.get("runs", []):
            size = int(run["batch_size"])
            output = ROOT / run.get(
                "output_dir", str(Path(manifest_name).parent / f"batch_{size:02d}")
            )
            metadata_path = output / "metadata.json"
            metadata = load_json(metadata_path) if metadata_path.is_file() else {}
            seconds = metadata.get("calibration_seconds")
            tokens_per_second = metadata.get("tokens_per_second")
            elapsed = run.get("elapsed_seconds")
            if elapsed is None and run.get("started_at") and run.get("completed_at"):
                elapsed = (
                    datetime.fromisoformat(run["completed_at"])
                    - datetime.fromisoformat(run["started_at"])
                ).total_seconds()
            peak_memory = "—"
            memory_path = ROOT / run.get("gpu_memory_samples", "")
            if memory_path.is_file():
                peaks: dict[int, int] = {}
                with memory_path.open(newline="") as handle:
                    for record in csv.reader(handle):
                        if len(record) < 5:
                            continue
                        try:
                            gpu = int(record[1].strip())
                            used_mib = int(record[2].strip().split()[0])
                        except ValueError:
                            continue
                        peaks[gpu] = max(peaks.get(gpu, 0), used_mib)
                if peaks:
                    peak_memory = ", ".join(
                        f"GPU {gpu}: {mib / 1024:.1f} GiB" for gpu, mib in sorted(peaks.items())
                    )
            requested_passes = run.get("forward_passes_requested", run.get("forward_passes"))
            completed_passes = run.get("forward_passes_completed")
            if completed_passes is not None and requested_passes is not None:
                forward_passes = f"{completed_passes}/{requested_passes}"
            elif metadata.get("retained_examples"):
                forward_passes = str(
                    (int(metadata["retained_examples"]) + size - 1) // size
                )
            else:
                forward_passes = "—"
            run_status = run.get("status", "unknown").replace("_", " ")
            if run.get("failure_reason"):
                run_status += f": {run['failure_reason']}"
            retained = metadata.get("retained_examples", run.get("retained_examples", "—"))
            requested = run.get("requested_examples", "—")
            elapsed_text = f"{elapsed:.1f}" if isinstance(elapsed, (int, float)) else "—"
            calibration_text = f"{seconds:.1f}" if isinstance(seconds, (int, float)) else "—"
            override = ", ".join(
                f"{key}={value}"
                for key, value in run.get("runtime_environment_overrides", {}).items()
            ) or "default"
            cells = [
                f"`{Path(manifest_name).parent.name}`",
                str(size),
                run_status,
                f"{requested} / {retained}",
                forward_passes,
                str(metadata.get("total_tokens", run.get("total_tokens", "—"))),
                f"{elapsed_text} / {calibration_text}",
                f"{tokens_per_second:.1f}" if isinstance(tokens_per_second, (int, float)) else "—",
                peak_memory,
                override,
                f"`{run.get('log', '—')}`",
            ]
            lines.append("| " + " | ".join(cells) + " |")
    lines.extend(
        [
            "",
            "Trial manifests: " + ", ".join(f"`{name}`" for name, _ in manifests) + ".",
            f"Configured maximum sequence length: {manifests[0][1]['settings']['model_maximum_sequence_length']:,}; "
            f"maximum padded tokens per forward: {manifests[0][1]['settings'].get('maximum_padded_tokens') or 'uncapped'}.",
            "",
        ]
    )
    size_runs: dict[int, list[dict]] = {}
    for _, manifest in manifests:
        for run in manifest.get("runs", []):
            size_runs.setdefault(int(run["batch_size"]), []).append(run)
    batch8_passed = any(
        run.get("status") == "passed" for run in size_runs.get(8, [])
    )
    if batch8_passed:
        lines.extend(
            [
                "Decision: Batch size 8 was used for the full calibration because it was the only tested size that completed its smoke run. "
                "Batch sizes 16 and 32 each failed in three isolated trials; launch blocking did not resolve the 16-batch Triton FP8 access error, and expandable allocator segments did not resolve the 32-batch OOM.",
                "",
            ]
        )
    return lines


def calibration_runtime_lines(shared: dict) -> list[str]:
    artifacts = shared.get("artifacts", {})
    settings = shared.get("settings", {})
    batch_size = settings.get("batch_size")
    calibration_seconds = artifacts.get("seconds")
    total_seconds = artifacts.get("total_seconds")
    if batch_size == 8 and isinstance(calibration_seconds, (int, float)):
        batch8_time = (
            f"Measured: {total_seconds / 3600:.2f} h total process time"
            if isinstance(total_seconds, (int, float))
            else f"Measured: {calibration_seconds / 3600:.2f} h calibration time"
        )
        batch8_basis = (
            f"Attempt {shared.get('attempt')} processed all 12,228 examples and "
            f"7,845,565 tokens; calibration phase {calibration_seconds / 3600:.2f} h."
        )
    else:
        batch8_time = "About 9.4–9.6 h projected from smoke throughput"
        batch8_basis = "100 longest-example smoke: 227 tokens/sec."
    return [
        "## Full-population calibration runtime by batch size",
        "",
        "| Batch size | Full-run time | Evidence |",
        "|---:|---:|---|",
        "| 1 | About 11.2 h projected | Earlier phase processed 2.61M tokens in 13,478 seconds. |",
        f"| 8 | {batch8_time} | {batch8_basis} |",
        "| 16 | No valid estimate | Three trials, including a CUDA launch-blocking diagnostic, completed 0/4 forwards; illegal memory access recurred. |",
        "| 32 | No valid estimate | Three trials, including an expandable-segments allocator retry, completed 0/4 forwards; CUDA out of memory recurred. |",
        "",
    ]


def calibration_recovery_lines(shared: dict) -> list[str]:
    recovery = shared.get("validation_recovery")
    if not recovery:
        return []
    return [
        "## Calibration validation recovery",
        "",
        "The calibration forward pass completed before the initial validator rejected the saved "
        "48-layer router accumulator against a hard-coded 64-layer expectation. The validator "
        "now derives dimensions from router metadata. The preserved attempt was validated and "
        "its score states rebuilt without repeating calibration.",
        "",
        f"- Recovered at: {recovery.get('recovered_at', '—')}.",
        f"- Reused attempt: {recovery.get('reused_calibration_attempt', '—')}.",
        f"- Examples and tokens validated: {recovery.get('validated_examples', '—'):,} / "
        f"{recovery.get('validated_tokens', '—'):,}.",
        f"- Calibration forward pass repeated: {recovery.get('calibration_forward_pass_repeated', '—')}.",
        "",
    ]


def validated_benchmark_lines(experiments: list[dict]) -> list[str]:
    benchmarks = [
        ("LiveCodeBench", "livecodebench", "pass_at_1", "passed", "total"),
        ("HumanEval+", "humaneval_plus", "pass_at_1_plus", "correct_tasks", "evaluated_tasks"),
        ("MBPP+", "mbpp_plus", "pass_at_1_plus", "correct_tasks", "evaluated_tasks"),
    ]
    rows = []
    for experiment in experiments:
        for attempt in experiment.get("attempts", []):
            if attempt.get("kind") != "evaluation" or not attempt.get("output"):
                continue
            output_dir = CAMPAIGN / attempt["output"]
            for label, folder, score_key, count_key, total_key in benchmarks:
                score_path = output_dir / folder / "validated_score.json"
                if not score_path.is_file():
                    continue
                score = load_json(score_path)
                coverage = "—"
                if score.get(count_key) is not None and score.get(total_key) is not None:
                    coverage = f"{score[count_key]}/{score[total_key]}"
                rows.append(
                    "| "
                    + " | ".join(
                        [
                            str(experiment["number"]),
                            str(experiment["variant"]),
                            str(attempt["attempt"]),
                            label,
                            str(score.get(score_key, "—")),
                            coverage,
                            f"`{score_path.relative_to(CAMPAIGN)}`",
                            f"`{score['reused_from']}`" if score.get("reused_from") else "current attempt",
                        ]
                    )
                    + " |"
                )
    if not rows:
        return []
    empty_output_notes = []
    for experiment in experiments:
        score = experiment.get("scores", {}).get("livecodebench", {})
        question_ids = score.get("empty_output_question_ids", [])
        if question_ids:
            empty_output_notes.append(
                f"Experiment #{experiment['number']} received explicit empty LiveCodeBench "
                f"responses for question IDs {', '.join(map(str, question_ids))}; these were "
                "graded as incorrect predictions, not treated as missing records."
            )
    return [
        "",
        "## Validated benchmark components",
        "",
        "These per-benchmark outputs have passed their component validators. They do not "
        "constitute a completed experiment until all three benchmarks pass validation.",
        "",
        "| # | Experiment | Attempt | Benchmark | pass@1 | Correct / evaluated | Validated score artifact | Reuse source |",
        "|---:|---|---:|---|---:|---:|---|---|",
        *rows,
        *( ["", *empty_output_notes] if empty_output_notes else [] ),
    ]


def main() -> None:
    status = load_json(CAMPAIGN / "status.json")
    with (CAMPAIGN / "results.csv").open(newline="") as handle:
        rows = list(csv.DictReader(handle))

    population = status["calibration_population"]
    shared = status.get("shared_calibration", {})
    experiments = status.get("pruned_experiments", [])
    dense_attempts = status.get("dense_attempts", [])
    dense = dense_attempts[-1] if dense_attempts else {}
    terminal_failures = [
        experiment
        for experiment in experiments
        if str(experiment.get("status", "")).startswith(
            ("evaluation_failed_after_", "materialization_failed_after_")
        )
    ]

    lines = [
        "# Qwen3.8-Flash-Next Pruning Campaign Report",
        "",
        "## Campaign status",
        "",
        "| Field | Value |",
        "|---|---|",
        "| Model | `Qwen/Qwen3.8-Flash-Next-FP8` |",
        f"| Campaign status | {status.get('status', 'unknown').replace('_', ' ')} |",
        f"| Current stage | `{status.get('stage', 'unknown')}` |",
        f"| Experiments planned | 15 |",
        f"| Experiments successfully completed | {status.get('experiments_completed', 0)} |",
        f"| Experiments finalized (success or terminal failure) | {status.get('experiments_finalized', 0)} |",
        *(
            [
                f"| Artifact audit | {status['artifact_audit'].get('status', 'unknown')}: "
                f"{status['artifact_audit'].get('checks_passed', 0)} checks, "
                f"{status['artifact_audit'].get('checks_failed', 0)} failures |"
            ]
            if status.get("artifact_audit")
            else []
        ),
        f"| Next action | {status.get('next_action', '—')} |",
        "",
        "## Current outcome summary",
        "",
        "| Planned | Completed | Terminal failures | Finalized |",
        "|---:|---:|---:|---:|",
        f"| 15 | {status.get('experiments_completed', 0)} | "
        f"{len(terminal_failures)} ({', '.join('#' + str(item['number']) for item in terminal_failures) or 'none'}) | "
        f"{status.get('experiments_finalized', 0)}/15 |",
        "",
        "## Calibration population and shared pass",
        "",
        "| Setting | Recorded value |",
        "|---|---|",
        f"| Dataset | `{population['dataset']}` (`{population['split']}`) |",
        f"| Dataset fingerprint | `{population['dataset_fingerprint']}` |",
        f"| Sampling | Random without replacement, seed {population['seed']} |",
        f"| Selected source rows | {population['selected_source_rows']:,} |",
        f"| Approved retained examples | {population['approved_retained_examples']:,} |",
        f"| Filtered overlength examples | {population['filtered_examples']:,} |",
        f"| Maximum sequence length | {population['maximum_tokens']:,} |",
        f"| Packing / truncation | {population['packing']} / {population['truncation']} |",
        f"| Tokenized artifact SHA-256 | `{population['tokenized_examples_sha256']}` |",
        f"| Shared calibration status | {shared.get('status', 'not started').replace('_', ' ')} |",
    ]
    if shared.get("attempt"):
        lines.extend(
            [
                f"| Current attempt | {shared['attempt']} |",
                f"| Calibration started at | {shared.get('started_at', '—')} |",
                f"| Calibration log | `{shared.get('log', '—')}` |",
            ]
        )
    artifacts = shared.get("artifacts", {})
    calibration_settings = shared.get("settings", {})
    if artifacts:
        lines.extend(
            [
                f"| Calibrated examples / tokens | {artifacts['examples']:,} / {artifacts['tokens']:,} |",
                f"| Calibration wall time | {artifacts['seconds']:.1f} seconds |",
                f"| Observer state | `{artifacts['calibration_state']}` |",
                f"| Observer state SHA-256 | `{artifacts['calibration_state_sha256']}` |",
                f"| Router accumulators | `{artifacts['router_accumulators']}` |",
                f"| Router accumulators SHA-256 | `{artifacts['router_accumulators_sha256']}` |",
            ]
        )
    if calibration_settings:
        lines.extend(
            [
                f"| Calibration batch size cap | {calibration_settings.get('batch_size', '—')} |",
                f"| Forward batch size cap | {calibration_settings.get('forward_batch_size', '—')} |",
                f"| Maximum padded tokens per forward | {calibration_settings.get('max_batch_tokens') or 'uncapped'} |",
                f"| Remaining examples sorted by length | {calibration_settings.get('sort_by_length', False)} |",
                f"| Resumed checkpoint | `{calibration_settings.get('resumed_from_checkpoint') or '—'}` |",
            ]
        )
    smoke = shared.get("batch_size_smoke", {})
    smoke_lines = smoke_table(
        CAMPAIGN, smoke, shared.get("batch_size_smoke_history", [])
    )
    if smoke_lines:
        lines.extend(["", *smoke_lines])
    lines.extend(["", *calibration_runtime_lines(shared)])
    lines.extend(calibration_recovery_lines(shared))
    lines.extend(
        [
            "",
            "The specification originally expected 12,000 retained examples after filtering. "
            "All 12,228 sampled examples were within the length limit, and the user explicitly "
            "approved retaining all 12,228. The immutable manifest and approval record remain "
            "under `calibration/`.",
            "Detailed calibration phases, batching invariants, runtime changes, and sequential "
            "task handoffs are recorded in `calibration/EXPERIMENT_LOG.md`.",
            "",
            "## Experiment ledger",
            "",
            "| # | Experiment | Ratio | λ | Status | Attempts | Checkpoint validation | Checkpoint storage | Evaluation artifact |",
            "|---:|---|---:|---:|---|---:|---|---|---|",
        ]
    )
    dense_status = dense_attempts[-1].get("status", "not_started") if dense_attempts else "not_started"
    dense_eval = dense_attempts[-1].get("summary", "—") if dense_attempts else "—"
    lines.append(
            f"| 1 | Dense | — | — | {dense_status.replace('_', ' ')} | {len(dense_attempts)} | Base checkpoint | Reused base model | `{dense_eval}` |"
    )
    for experiment in experiments:
        ratio = f"{100 * experiment['pruning_ratio']:.0f}%"
        lambda_value = "—" if experiment.get("lambda") is None else f"{experiment['lambda']:.2f}"
        validation = experiment.get("checkpoint_validation", "—")
        cleanup = experiment.get("checkpoint_cleanup", {})
        if cleanup.get("status") == "deleted" and not (CAMPAIGN / experiment.get("checkpoint", "__missing__")).is_dir():
            storage = f"deleted ({cleanup.get('bytes', 0) / (1024**3):.1f} GiB)"
        elif cleanup.get("status") == "deleting":
            storage = f"cleanup pending ({cleanup.get('bytes', 0) / (1024**3):.1f} GiB)"
        elif experiment.get("checkpoint"):
            storage = "retained for active/retry use"
        else:
            storage = "not materialized"
        evaluation = experiment.get("accepted_evaluation", "—")
        lines.append(
            f"| {experiment['number']} | {experiment['variant']} | {ratio} | {lambda_value} | "
            f"{experiment.get('status', 'not_started').replace('_', ' ')} | "
            f"{len(experiment.get('attempts', []))} | `{validation}` | {storage} | `{evaluation}` |"
        )

    lines.extend(
        [
            "",
            "## Evaluation configuration",
            "",
            "Every accepted result uses four-GPU vLLM tensor parallelism, expert parallelism, "
            "seed 42, greedy decoding, temperature 0.0, top-p 1.0, one generation, maximum "
            "model length 32,768, and GPU memory utilization 0.90. EvalPlus disables thinking "
            "and uses 32 parallel tasks. LiveCodeBench covers 2025-01-01 through 2025-04-30, "
            "with 16,384 maximum generated tokens and a 120-second timeout.",
            "The EvalPlus request timeout increased from 120 to 300 seconds starting with "
            "experiment #9 after repeated API timeouts in #8. Per-attempt summaries record the "
            "timeout used for each evaluation. Recovery attempts for the previously failed "
            "25% experiments also raise the LiveCodeBench per-request limit from 120 to 300 "
            "seconds; each attempt summary records its effective limit.",
            "",
            "## Final results by experiment number",
            "",
            "Pass@1 values retain full evaluator precision; counts show correct tasks over the validated benchmark population.",
            "",
            *numbered_result_table(rows, dense, experiments),
            "",
            "## 25% pruning results",
            "",
            *result_table(rows, "0.25", dense, experiments),
            "",
            "## 50% pruning results",
            "",
            *result_table(rows, "0.50", dense, experiments),
            *validated_benchmark_lines(experiments),
            "",
            "## Attempt history and audit evidence",
            "",
            "Pruned checkpoints are reused across retries for the same experiment. Retries also "
            "reuse earlier benchmark results only after their recorded artifact hashes and score "
            "coverage validate; interrupted EvalPlus runs resume from compatible saved samples. "
            "Reuse provenance is recorded in each evaluation summary and below. After an "
            "experiment reaches a terminal state, the model files are removed to reclaim disk "
            "space; `status.json` retains the validated structure, file sizes, cleanup time, and "
            "evaluation artifacts.",
            "",
            "Shared calibration attempts:",
            "",
        ]
    )
    calibration_attempts = list(shared.get("attempts", []))
    if shared.get("attempt"):
        current = next(
            (item for item in calibration_attempts if item.get("attempt") == shared["attempt"]),
            None,
        )
        current_fields = (
            "status",
            "started_at",
            "completed_at",
            "failed_at",
            "log",
            "error",
            "settings",
            "artifacts",
            "score_states",
            "validation_recovery",
        )
        if current is None:
            calibration_attempts.append(shared)
        else:
            current.update(
                {key: shared[key] for key in current_fields if key in shared}
            )
    for attempt in calibration_attempts:
        lines.append(
            f"- Attempt {attempt['attempt']}: `{attempt.get('status', 'unknown')}`; "
            f"log `{attempt.get('log', '—')}`; error `{attempt.get('error', '—')}`."
        )
    lines.extend(
        [
            "",
            "Dense attempts:",
            "",
        ]
    )
    for attempt in dense_attempts:
        attempt_path = attempt.get("path", f"dense/attempt_{attempt['attempt']}")
        lines.append(
            f"- Attempt {attempt['attempt']}: `{attempt.get('status', 'unknown')}`; "
            f"path `{attempt_path}`; "
            f"failure stage `{attempt.get('failure_stage', '—')}`."
        )
    lines.extend(["", "Pruned experiment attempts:", ""])
    for experiment in experiments:
        if not experiment.get("attempts"):
            continue
        for attempt in experiment["attempts"]:
            reuse_note = ""
            output = attempt.get("output")
            if output:
                summary_path = CAMPAIGN / output / "summary.json"
                if summary_path.is_file():
                    try:
                        summary = load_json(summary_path)
                        reuse = summary.get("reused_evaluation_data", {})
                        benchmark_reuse = reuse.get("validated_benchmarks", {})
                        partial_reuse = reuse.get("partial_samples", {})
                        details = [
                            f"{name} from {value['from']}"
                            for name, value in benchmark_reuse.items()
                        ]
                        details.extend(
                            f"{name}: {value['task_rows']} prior sample rows from "
                            f"{', '.join(value['from_attempts'])}"
                            for name, value in partial_reuse.items()
                        )
                        if details:
                            reuse_note = "; reuse: " + ", ".join(details)
                    except (OSError, KeyError, TypeError, json.JSONDecodeError):
                        pass
            lines.append(
                f"- #{experiment['number']} {experiment['variant']} attempt {attempt['attempt']}: "
                f"`{attempt.get('status', 'unknown')}`; log `{attempt.get('log', '—')}`; "
                f"error `{attempt_error(CAMPAIGN, attempt)}`{reuse_note}."
            )
    lines.extend(
        [
            "",
            "## Acceptance rules",
            "",
            "- Each pruned checkpoint must contain all 48 layers and exactly 384 experts per "
            "layer at 25% pruning or 256 at 50% pruning.",
            "- Expert weights, FP8 inverse scales, router dimensions, and saved configuration "
            "must agree before evaluation begins.",
            "- A score is accepted only when all 182 LiveCodeBench items, all 164 HumanEval+ "
            "tasks, and all 378 MBPP+ tasks are present, parseable, and internally consistent.",
            "- Full-precision pass@1 values, passed/total counts, hashes, logs, and failed "
            "attempts are preserved; missing scores are never inferred.",
            "",
        ]
    )
    (CAMPAIGN / "REPORT.md").write_text("\n".join(lines))


if __name__ == "__main__":
    main()
