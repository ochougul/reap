"""Run all 14 pruned Qwen3.8 experiments strictly sequentially."""

from __future__ import annotations

import argparse
import csv
import fcntl
import json
import os
import shutil
import signal
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts" / "qwen3.8_flash_next_rp_exp"
STATUS = CAMPAIGN / "status.json"
RESULTS = CAMPAIGN / "results.csv"
MODEL = Path(
    "/home/ubuntu/hf_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/"
    "snapshots/236dfdf285828023ca3bcd3f37366c58a3469b13"
)
CALIB_PYTHON = ROOT / ".venv" / "calib" / "bin" / "python"
EVAL_PYTHON = ROOT / ".venv" / "eval" / "bin" / "python"
CSV_FIELDS = [
    "variant",
    "pruning_ratio",
    "lambda",
    "livecodebench_passed",
    "livecodebench_total",
    "livecodebench_score",
    "humaneval_plus",
    "mbpp_plus",
    "checkpoint_path",
    "evaluation_path",
    "status",
]


def definitions() -> list[dict]:
    values = []
    number = 2
    for ratio in (0.25, 0.50):
        entries = [
            ("REAP-only", None, "reap", "reap", "reap"),
            ("RSEP", 0.00, "seap", "rsep_0.00", "rsep-lambda-0.00"),
            ("RSEP", 0.25, "seap", "rsep_0.25", "rsep-lambda-0.25"),
            ("RSEP", 0.50, "seap", "rsep_0.50", "rsep-lambda-0.50"),
            ("RSEP", 0.75, "seap", "rsep_0.75", "rsep-lambda-0.75"),
            ("EAN-mean", None, "ean_mean", "observer", "ean-mean"),
            ("Frequency", None, "frequency", "observer", "frequency"),
        ]
        for variant, lambda_, method, state_key, slug in entries:
            values.append(
                {
                    "number": number,
                    "variant": variant,
                    "pruning_ratio": ratio,
                    "lambda": lambda_,
                    "method": method,
                    "state_key": state_key,
                    "slug": f"{number:02d}_{slug}_{int(ratio * 100)}",
                }
            )
            number += 1
    return values


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def is_terminal(record: dict) -> bool:
    status = str(record.get("status", ""))
    return status == "completed" or (
        status.startswith(("evaluation_failed_after_", "materialization_failed_after_"))
        and status.endswith("_attempts")
    )


def load_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def dump_json(path: Path, value) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def load_status() -> dict:
    return load_json(STATUS)


def save_status(value: dict) -> None:
    dump_json(STATUS, value)


def experiment_record(state: dict, definition: dict) -> dict:
    records = state.setdefault("pruned_experiments", [])
    for record in records:
        if record["number"] == definition["number"]:
            return record
    record = {
        **definition,
        "status": "not_started",
        "attempts": [],
    }
    records.append(record)
    records.sort(key=lambda item: item["number"])
    return record


def render_report() -> None:
    subprocess.run(
        [str(CALIB_PYTHON), "scripts/render_qwen38_campaign_report.py"],
        cwd=ROOT,
        check=True,
    )


def read_rows() -> list[dict]:
    with RESULTS.open(newline="") as handle:
        return list(csv.DictReader(handle))


def write_rows(rows: list[dict]) -> None:
    temporary = RESULTS.with_suffix(".csv.tmp")
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(RESULTS)


def row_matches(row: dict, definition: dict) -> bool:
    expected_lambda = "" if definition["lambda"] is None else f"{definition['lambda']:.2f}"
    return (
        row["variant"] == definition["variant"]
        and row["pruning_ratio"] == f"{definition['pruning_ratio']:.2f}"
        and row["lambda"] == expected_lambda
    )


def update_result(definition: dict, **values) -> None:
    rows = read_rows()
    for row in rows:
        if row_matches(row, definition):
            row.update({key: str(value) for key, value in values.items()})
            write_rows(rows)
            return
    raise RuntimeError(f"Could not find results.csv row for {definition}")


def update_dense_result() -> None:
    state = load_status()
    attempts = state.get("dense_attempts", [])
    if not attempts:
        return
    accepted = attempts[-1]
    rows = read_rows()
    dense = next(row for row in rows if row["variant"] == "Dense")
    if accepted.get("status") == "dense_completed":
        lcb = accepted["livecodebench"]
        he = accepted["humaneval_plus"]
        mbpp = accepted["mbpp_plus"]
        dense.update(
            livecodebench_passed=str(lcb["passed"]),
            livecodebench_total=str(lcb["total"]),
            livecodebench_score=str(lcb["pass_at_1"]),
            humaneval_plus=str(he["pass_at_1_plus"]),
            mbpp_plus=str(mbpp["pass_at_1_plus"]),
            evaluation_path="dense/attempt_3",
            status="completed",
        )
        state["experiments_completed"] = max(1, state.get("experiments_completed", 0))
        state["experiments_finalized"] = max(1, state.get("experiments_finalized", 0))
    elif state.get("status") == "evalplus_recovery_failed":
        dense["status"] = "failed_after_3_attempts"
        state["experiments_finalized"] = max(1, state.get("experiments_finalized", 0))
    write_rows(rows)
    save_status(state)


def state_path(definition: dict) -> Path:
    score_states = CAMPAIGN / "calibration" / "score_states"
    paths = {
        "reap": score_states / "reap" / "state.pt",
        "rsep_0.00": score_states / "rsep" / "delta-2" / "lambda-0.00" / "state.pt",
        "rsep_0.25": score_states / "rsep" / "delta-2" / "lambda-0.25" / "state.pt",
        "rsep_0.50": score_states / "rsep" / "delta-2" / "lambda-0.50" / "state.pt",
        "rsep_0.75": score_states / "rsep" / "delta-2" / "lambda-0.75" / "state.pt",
        "observer": CAMPAIGN / "calibration" / "observer" / "calibration_state.pt",
    }
    path = paths[definition["state_key"]]
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run_logged(command: list[str], environment: dict[str, str], log_path: Path) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", buffering=1) as log:
        log.write(f"\n[{now()}] COMMAND {json.dumps(command)}\n")
        result = subprocess.run(
            command,
            cwd=ROOT,
            env=environment,
            stdout=log,
            stderr=subprocess.STDOUT,
            check=False,
        )
        log.write(f"[{now()}] EXIT {result.returncode}\n")
    return result.returncode


def safe_remove_staging(path: Path, experiment_dir: Path) -> None:
    resolved = path.resolve()
    if resolved.parent != experiment_dir.resolve() or not resolved.name.startswith(
        ".checkpoint_staging_attempt_"
    ):
        raise RuntimeError(f"Refusing to remove unexpected staging path {resolved}")
    if resolved.exists():
        shutil.rmtree(resolved)


def cleanup_terminal_checkpoint(record: dict, experiment_dir: Path) -> None:
    """Remove a checkpoint only after its experiment has reached a terminal state."""
    checkpoint = experiment_dir / "checkpoint"
    validation = experiment_dir / "checkpoint_validation.json"
    if not checkpoint.is_dir():
        prior = record.get("checkpoint_cleanup", {})
        if prior.get("status") == "deleting":
            prior.update(status="deleted", deleted_at=now())
        else:
            record.setdefault(
                "checkpoint_cleanup",
                {"status": "already_absent", "recorded_at": now()},
            )
        state = load_status()
        current = experiment_record(state, record)
        current.update(record)
        save_status(state)
        render_report()
        return

    resolved = checkpoint.resolve()
    if resolved.parent != experiment_dir.resolve() or resolved.name != "checkpoint":
        raise RuntimeError(f"Refusing to remove unexpected checkpoint path {resolved}")

    files = []
    total_bytes = 0
    for path in sorted(checkpoint.rglob("*")):
        if path.is_file():
            size = path.stat().st_size
            total_bytes += size
            files.append({"path": str(path.relative_to(CAMPAIGN)), "bytes": size})

    previous_cleanup = record.get("checkpoint_cleanup")
    if previous_cleanup and previous_cleanup.get("status") == "deleted":
        history = record.setdefault("checkpoint_cleanup_history", [])
        if previous_cleanup not in history:
            history.append(previous_cleanup)

    cleanup = {
        "status": "deleting",
        "path": str(checkpoint.relative_to(CAMPAIGN)),
        "recorded_at": now(),
        "reason": "Experiment is terminal; validated evaluation outputs and checkpoint validation metadata are retained.",
        "file_count": len(files),
        "bytes": total_bytes,
        "files": files,
        "validation_metadata": str(validation.relative_to(CAMPAIGN)) if validation.is_file() else None,
    }
    record["checkpoint_cleanup"] = cleanup
    # Persist intent and the exact files being removed so an interrupted cleanup is auditable.
    state = load_status()
    current = experiment_record(state, record)
    current.update(record)
    save_status(state)

    shutil.rmtree(checkpoint)
    cleanup.update(status="deleted", deleted_at=now())
    state = load_status()
    current = experiment_record(state, record)
    current.update(record)
    save_status(state)
    render_report()


def cleanup_prior_terminal_checkpoints() -> None:
    """Reclaim checkpoints left by an older runner version before the next run."""
    state = load_status()
    definitions_by_number = {item["number"]: item for item in definitions()}
    for record in state.get("pruned_experiments", []):
        if not is_terminal(record):
            continue
        definition = definitions_by_number.get(record.get("number"))
        if definition is None:
            continue
        experiment_dir = CAMPAIGN / "experiments" / definition["slug"]
        if (experiment_dir / "checkpoint").is_dir() or record.get("checkpoint_cleanup", {}).get(
            "status"
        ) == "deleting":
            cleanup_terminal_checkpoint(record, experiment_dir)


def materialize(definition: dict, record: dict, experiment_dir: Path) -> Path | None:
    checkpoint = experiment_dir / "checkpoint"
    expected = 384 if definition["pruning_ratio"] == 0.25 else 256
    validation = experiment_dir / "checkpoint_validation.json"
    if checkpoint.is_dir():
        code = subprocess.run(
            [
                str(CALIB_PYTHON),
                "scripts/validate_qwen38_pruned_checkpoint.py",
                str(checkpoint),
                "--expected-experts",
                str(expected),
                "--output",
                str(validation),
            ],
            cwd=ROOT,
            check=False,
        ).returncode
        if code == 0:
            record["checkpoint"] = str(checkpoint.relative_to(CAMPAIGN))
            record["checkpoint_validation"] = str(validation.relative_to(CAMPAIGN))
            return checkpoint
        raise RuntimeError(f"Existing checkpoint failed validation: {checkpoint}")

    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(ROOT / "src")
    previous_attempts = [
        attempt for attempt in record["attempts"] if attempt.get("kind") == "materialization"
    ]
    first_attempt = len(previous_attempts) + 1
    last_attempt = first_attempt + 2
    for attempt_number in range(first_attempt, last_attempt + 1):
        staging = experiment_dir / f".checkpoint_staging_attempt_{attempt_number}"
        log = experiment_dir / "logs" / f"materialization_attempt_{attempt_number}.log"
        safe_remove_staging(staging, experiment_dir)
        attempt = {
            "attempt": attempt_number,
            "kind": "materialization",
            "status": "running",
            "started_at": now(),
            "log": str(log.relative_to(CAMPAIGN)),
        }
        record["attempts"].append(attempt)
        record["status"] = "materializing"
        state = load_status()
        current = experiment_record(state, definition)
        current.update(record)
        state.update(
            current_experiment=f"#{definition['number']} {definition['variant']}",
            current_attempt=attempt_number,
            stage="pruned_checkpoint_materialization",
            status="materializing_checkpoint",
            next_action=f"Materialize and validate experiment #{definition['number']}.",
        )
        save_status(state)
        render_report()
        command = [
            str(CALIB_PYTHON),
            "scripts/materialize_qwen38_pruned.py",
            str(MODEL),
            str(state_path(definition)),
            str(staging),
            "--method",
            definition["method"],
            "--compression-ratio",
            str(definition["pruning_ratio"]),
        ]
        code = run_logged(command, environment, log)
        if code == 0:
            code = subprocess.run(
                [
                    str(CALIB_PYTHON),
                    "scripts/validate_qwen38_pruned_checkpoint.py",
                    str(staging),
                    "--expected-experts",
                    str(expected),
                ],
                cwd=ROOT,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.STDOUT,
                check=False,
            ).returncode
        if code == 0:
            staging.rename(checkpoint)
            subprocess.run(
                [
                    str(CALIB_PYTHON),
                    "scripts/validate_qwen38_pruned_checkpoint.py",
                    str(checkpoint),
                    "--expected-experts",
                    str(expected),
                    "--output",
                    str(validation),
                ],
                cwd=ROOT,
                check=True,
                stdout=subprocess.DEVNULL,
            )
            attempt.update(status="completed", completed_at=now())
            record.update(
                status="checkpoint_validated",
                checkpoint=str(checkpoint.relative_to(CAMPAIGN)),
                checkpoint_validation=str(validation.relative_to(CAMPAIGN)),
            )
            return checkpoint
        attempt.update(status="failed", failed_at=now(), error=f"exit_code={code}")
        safe_remove_staging(staging, experiment_dir)
    record["status"] = f"materialization_failed_after_{last_attempt}_attempts"
    return None


def terminate_variant_vllm(checkpoint: Path) -> None:
    targets = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (FileNotFoundError, PermissionError, ProcessLookupError, UnicodeDecodeError):
            continue
        if "vllm serve" in command and str(checkpoint) in command and "--port 8010" in command:
            targets.append(int(entry.name))
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    deadline = time.time() + 30
    while targets and time.time() < deadline:
        targets = [pid for pid in targets if Path(f"/proc/{pid}").exists()]
        if targets:
            time.sleep(1)
    for pid in targets:
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def validate_summary(path: Path) -> dict:
    summary = load_json(path)
    if summary.get("status") != "completed":
        raise RuntimeError(f"Evaluation summary is not completed: {summary}")
    if summary.get("benchmark_order") != ["LiveCodeBench", "HumanEval+", "MBPP+"]:
        raise RuntimeError(f"Unexpected benchmark order: {summary.get('benchmark_order')}")
    lcb = summary["livecodebench"]
    he = summary["humaneval_plus"]
    mbpp = summary["mbpp_plus"]
    if lcb["total"] != 182 or lcb["generated_items"] != 182 or lcb["graded_items"] != 182:
        raise RuntimeError(f"Incomplete LiveCodeBench summary: {lcb}")
    if he["evaluated_tasks"] != 164 or mbpp["evaluated_tasks"] != 378:
        raise RuntimeError(f"Incomplete EvalPlus summary: HE={he}, MBPP={mbpp}")
    return summary


def evaluate(
    definition: dict,
    record: dict,
    experiment_dir: Path,
    checkpoint: Path,
    max_attempts: int = 3,
) -> tuple[dict | None, Path | None]:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = ":".join(
        [
            str(ROOT / "src"),
            str(ROOT / "third-party" / "evalplus"),
            str(ROOT / "third-party" / "LiveCodeBench"),
        ]
    )
    # The original campaign's 120-second LiveCodeBench request limit caused
    # repeatable blank responses in the three failed experiments. Preserve the
    # original setting for ordinary runs and use a documented 300-second limit
    # only for this explicitly authorized recovery campaign.
    environment["QWEN38_LCB_TIMEOUT_SECONDS"] = "300" if max_attempts > 3 else "120"
    evaluation_attempts = [
        attempt for attempt in record["attempts"] if attempt.get("kind") == "evaluation"
    ]
    for old_attempt in evaluation_attempts:
        output = experiment_dir / f"attempt_{old_attempt['attempt']}" / "evaluation"
        summary_path = output / "summary.json"
        if summary_path.is_file():
            try:
                return validate_summary(summary_path), output
            except Exception:
                pass
    for attempt_number in range(len(evaluation_attempts) + 1, max_attempts + 1):
        output = experiment_dir / f"attempt_{attempt_number}" / "evaluation"
        log = experiment_dir / f"attempt_{attempt_number}" / "logs" / "orchestrator.log"
        attempt = {
            "attempt": attempt_number,
            "kind": "evaluation",
            "status": "running",
            "started_at": now(),
            "log": str(log.relative_to(CAMPAIGN)),
            "output": str(output.relative_to(CAMPAIGN)),
        }
        record["attempts"].append(attempt)
        record["status"] = "evaluation_running"
        state = load_status()
        current = experiment_record(state, definition)
        current.update(record)
        state.update(
            current_experiment=f"#{definition['number']} {definition['variant']}",
            current_attempt=attempt_number,
            stage="pruned_evaluation",
            status="evaluation_running",
            next_action=f"Complete all three benchmarks for experiment #{definition['number']}.",
        )
        save_status(state)
        render_report()
        command = [
            str(EVAL_PYTHON),
            "scripts/run_qwen38_variant_eval.py",
            str(checkpoint),
            str(output),
        ]
        code = run_logged(command, environment, log)
        terminate_variant_vllm(checkpoint)
        summary_path = output / "summary.json"
        try:
            if code:
                raise RuntimeError(f"evaluation exit_code={code}")
            summary = validate_summary(summary_path)
        except Exception as exc:
            attempt.update(status="failed", failed_at=now(), error=repr(exc))
            continue
        attempt.update(status="completed", completed_at=now())
        return summary, output
    record["status"] = f"evaluation_failed_after_{max_attempts}_attempts"
    return None, None


def finalize_experiment(
    definition: dict, record: dict, summary: dict | None, output: Path | None
) -> None:
    state = load_status()
    current = experiment_record(state, definition)
    current.update(record)
    if summary is None or output is None:
        current["status"] = record["status"]
        update_result(definition, status=record["status"])
    else:
        lcb = summary["livecodebench"]
        he = summary["humaneval_plus"]
        mbpp = summary["mbpp_plus"]
        current.update(
            status="completed",
            accepted_evaluation=str(output.relative_to(CAMPAIGN)),
            completed_at=now(),
            scores={
                "livecodebench": lcb,
                "humaneval_plus": he,
                "mbpp_plus": mbpp,
            },
        )
        update_result(
            definition,
            livecodebench_passed=lcb["passed"],
            livecodebench_total=lcb["total"],
            livecodebench_score=lcb["pass_at_1"],
            humaneval_plus=he["pass_at_1_plus"],
            mbpp_plus=mbpp["pass_at_1_plus"],
            checkpoint_path=current["checkpoint"],
            evaluation_path=current["accepted_evaluation"],
            status="completed",
        )
    state["experiments_completed"] = 1 + sum(
        item.get("status") == "completed" for item in state.get("pruned_experiments", [])
    )
    state["experiments_finalized"] = 1 + sum(
        is_terminal(item) for item in state.get("pruned_experiments", [])
    )
    state.update(
        stage="experiment_finalized",
        status="experiment_completed" if summary else "experiment_failed",
        next_action="Advance to the next experiment in the fixed sequential order.",
    )
    save_status(state)
    render_report()
    cleanup_terminal_checkpoint(current, CAMPAIGN / "experiments" / definition["slug"])


def wait_for_calibration() -> None:
    while True:
        state = load_status()
        status = state.get("status")
        shared = state.get("shared_calibration", {})
        if shared.get("status") == "completed":
            return
        if shared.get("status") == "calibration_failed":
            attempt = int(shared.get("attempt", 0))
            if attempt >= 3:
                raise RuntimeError("Shared calibration failed all three attempts")
        print(
            f"WAIT shared calibration: calibration_status={shared.get('status')} "
            f"campaign_status={status} stage={state.get('stage')}",
            flush=True,
        )
        time.sleep(60)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--only-number", type=int, choices=range(2, 16))
    parser.add_argument(
        "--retry-terminal",
        action="store_true",
        help="Reopen terminal failures and retry them, preserving prior attempt history.",
    )
    parser.add_argument("--max-evaluation-attempts", type=int, default=3)
    args = parser.parse_args()
    if args.max_evaluation_attempts < 1:
        parser.error("--max-evaluation-attempts must be positive")
    if args.retry_terminal and args.max_evaluation_attempts <= 3:
        parser.error("--retry-terminal requires --max-evaluation-attempts greater than 3")

    lock_path = CAMPAIGN / "pruned_campaign.lock"
    lock_handle = lock_path.open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another pruned campaign runner already holds the lock") from exc

    wait_for_calibration()
    cleanup_prior_terminal_checkpoints()
    update_dense_result()
    state = load_status()
    selected_definitions = [
        definition
        for definition in definitions()
        if args.only_number is None or definition["number"] == args.only_number
    ]
    for definition in definitions():
        record = experiment_record(state, definition)
    save_status(state)
    render_report()

    for definition in selected_definitions:
        state = load_status()
        record = experiment_record(state, definition)
        if record.get("status") == "completed":
            continue
        if is_terminal(record):
            if not args.retry_terminal:
                continue
            record.setdefault("status_history", []).append(
                {"status": record["status"], "reopened_at": now()}
            )
            record["status"] = "retry_scheduled"
            current = experiment_record(state, definition)
            current.update(record)
            if state.get("artifact_audit"):
                state.setdefault("artifact_audit_history", []).append(
                    state.pop("artifact_audit")
                )
            state["experiments_finalized"] = 1 + sum(
                is_terminal(item) for item in state.get("pruned_experiments", [])
            )
            state.update(
                status="campaign_resuming",
                stage="retry_preparation",
                current_experiment=f"#{definition['number']} {definition['variant']}",
                next_action=f"Resume failed experiment #{definition['number']} using retained calibration and prior outputs.",
            )
            save_status(state)
            render_report()
        experiment_dir = CAMPAIGN / "experiments" / definition["slug"]
        experiment_dir.mkdir(parents=True, exist_ok=True)
        checkpoint = materialize(definition, record, experiment_dir)
        if checkpoint is None:
            finalize_experiment(definition, record, None, None)
            continue
        summary, output = evaluate(
            definition,
            record,
            experiment_dir,
            checkpoint,
            max_attempts=args.max_evaluation_attempts,
        )
        finalize_experiment(definition, record, summary, output)

    if args.only_number is not None:
        state = load_status()
        record = experiment_record(
            state,
            next(item for item in definitions() if item["number"] == args.only_number),
        )
        if not is_terminal(record):
            raise RuntimeError(f"Experiment #{args.only_number} did not reach a terminal state")
        print(
            "EXPERIMENT_FINALIZED "
            + json.dumps(
                {
                    "number": args.only_number,
                    "status": record["status"],
                    "accepted_evaluation": record.get("accepted_evaluation"),
                },
                sort_keys=True,
            ),
            flush=True,
        )
        return

    state = load_status()
    all_records = state.get("pruned_experiments", [])
    if len(all_records) != 14 or any(
        not is_terminal(record)
        for record in all_records
    ):
        raise RuntimeError("Campaign runner exited before all 14 pruned experiments finalized")
    failures = [record for record in all_records if record.get("status") != "completed"]
    dense_failed = state.get("dense_attempts", [{}])[-1].get("status") != "dense_completed"
    state.update(
        stage="campaign_completed",
        status="completed_with_failures" if failures or dense_failed else "completed",
        next_action="Audit all artifacts, CSV rows, and Markdown result tables.",
        campaign_completed_at=now(),
    )
    save_status(state)
    render_report()
    print(
        "PRUNED_CAMPAIGN_FINALIZED "
        + json.dumps(
            {
                "successful": sum(record["status"] == "completed" for record in all_records),
                "failed": len(failures),
                "dense_failed": dense_failed,
            },
            sort_keys=True,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
