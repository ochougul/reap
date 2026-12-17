"""Run and validate the campaign's single shared Qwen3.8 calibration pass."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts" / "qwen3.8_flash_next_rp_exp"
CALIBRATION = CAMPAIGN / "calibration"
OBSERVER = CALIBRATION / "observer"
STATUS = CAMPAIGN / "status.json"
LOG = CAMPAIGN / "logs" / "shared_calibration_attempt_1.log"
MODEL = Path(
    "/home/ubuntu/hf_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/"
    "snapshots/236dfdf285828023ca3bcd3f37366c58a3469b13"
)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_json(path: Path) -> dict:
    with path.open() as handle:
        return json.load(handle)


def dump_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def process_exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def dense_vllm_exists() -> bool:
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode()
        except (FileNotFoundError, PermissionError, ProcessLookupError, UnicodeDecodeError):
            continue
        if "vllm serve" in command and "--port 8010" in command:
            return True
    return False


def update_status(stage: str, status: str, next_action: str, **fields) -> None:
    state = load_json(STATUS)
    state.update(stage=stage, status=status, next_action=next_action)
    calibration_run = state.setdefault("shared_calibration", {})
    if status == "calibration_running":
        for stale in ("failed_at", "error", "completed_at", "artifacts", "score_states"):
            calibration_run.pop(stale, None)
    calibration_run.update(fields)
    calibration_run["status"] = status
    dump_json(STATUS, state)


def wait_for_dense(pid: int | None) -> None:
    if pid is not None:
        while process_exists(pid):
            print(f"WAIT dense orchestrator pid={pid}", flush=True)
            time.sleep(30)

    state = load_json(STATUS)
    dense_attempts = state.get("dense_attempts", [])
    dense_status = dense_attempts[-1].get("status") if dense_attempts else None
    if dense_status not in {"dense_completed", "evalplus_recovery_failed"}:
        raise RuntimeError(
            "Dense attempt did not record a terminal state: "
            f"dense_status={dense_status!r}, campaign_status={state.get('status')!r}, "
            f"stage={state.get('stage')!r}"
        )

    while dense_vllm_exists():
        print("WAIT dense vLLM process on port 8010", flush=True)
        time.sleep(10)


def verify_population() -> tuple[Path, dict]:
    decision = load_json(CALIBRATION / "population_decision.json")
    manifest = load_json(CALIBRATION / "calibration_manifest.json")
    tokenized = CALIBRATION / "tokenized_examples.pt"
    if decision.get("approved_retained_examples") != 12_228:
        raise RuntimeError(f"Unexpected population decision: {decision}")
    if manifest.get("retained_count") != 12_228 or manifest.get("filtered_count") != 0:
        raise RuntimeError(
            "Calibration manifest no longer describes the approved 12,228-example population"
        )
    expected_hash = load_json(STATUS)["calibration_population"]["tokenized_examples_sha256"]
    observed_hash = sha256(tokenized)
    if observed_hash != expected_hash:
        raise RuntimeError(
            f"Tokenized calibration artifact hash changed: {observed_hash} != {expected_hash}"
        )
    return tokenized.resolve(), manifest


def run_logged(command: list[str], environment: dict[str, str], log_path: Path) -> None:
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
    if result.returncode:
        raise subprocess.CalledProcessError(result.returncode, command)


def validate_router_accumulator_shapes(
    arrays: dict[str, np.ndarray],
    *,
    num_layers: int,
    num_experts: int,
    num_variance_multipliers: int,
) -> None:
    expected_shapes = {
        "original_selected_count": (num_layers, num_experts),
        "selection_lost_count": (
            num_variance_multipliers,
            num_layers,
            num_experts,
        ),
    }
    for key, expected in expected_shapes.items():
        if key not in arrays or arrays[key].shape != expected:
            observed = arrays[key].shape if key in arrays else None
            raise RuntimeError(
                f"Router accumulator {key} has shape {observed}; expected {expected}"
            )


def validate_observer_state() -> dict:
    state_path = OBSERVER / "calibration_state.pt"
    accumulators_path = OBSERVER / "router_stability" / "router_stability_accumulators.npz"
    metadata_path = OBSERVER / "metadata.json"
    router_metadata_path = OBSERVER / "router_stability" / "metadata.json"
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    metadata = load_json(metadata_path)
    router_metadata = load_json(router_metadata_path)
    num_layers = int(router_metadata.get("num_layers", -1))
    num_experts = int(router_metadata.get("num_experts", -1))
    variance_multipliers = router_metadata.get("variance_multipliers", [])
    if num_layers < 1 or sorted(state) != list(range(num_layers)):
        raise RuntimeError(
            f"Calibration state layers are incomplete: {sorted(state)}; "
            f"router metadata reports {num_layers} layers"
        )
    if num_experts < 1 or not variance_multipliers:
        raise RuntimeError(f"Invalid router stability metadata: {router_metadata}")
    required = {"expert_frequency", "ean_mean", "reap"}
    for layer, values in state.items():
        missing = required - values.keys()
        if missing:
            raise RuntimeError(f"Layer {layer} is missing observer fields {sorted(missing)}")
        for key in required:
            value = values[key]
            if not torch.is_tensor(value) or value.shape != (num_experts,):
                raise RuntimeError(
                    f"Layer {layer} field {key} has invalid shape/type: {type(value)}, "
                    f"{getattr(value, 'shape', None)}"
                )
            if not torch.isfinite(value.float()).all():
                raise RuntimeError(f"Layer {layer} field {key} contains non-finite values")
    if metadata.get("retained_examples") != 12_228:
        raise RuntimeError(f"Calibration metadata has wrong example count: {metadata}")
    manifest = load_json(CALIBRATION / "calibration_manifest.json")
    expected_tokens = sum(manifest["token_lengths"])
    if metadata.get("total_tokens") != expected_tokens:
        raise RuntimeError(
            "Prepared population token total changed: "
            f"{metadata.get('total_tokens')} != {expected_tokens}"
        )
    arrays = np.load(accumulators_path)
    if router_metadata.get("total_tokens") != expected_tokens:
        raise RuntimeError(
            "Router stability token total changed: "
            f"{router_metadata.get('total_tokens')} != {expected_tokens}"
        )
    validate_router_accumulator_shapes(
        arrays,
        num_layers=num_layers,
        num_experts=num_experts,
        num_variance_multipliers=len(variance_multipliers),
    )
    return {
        "calibration_state": str(state_path.relative_to(CAMPAIGN)),
        "calibration_state_sha256": sha256(state_path),
        "router_accumulators": str(accumulators_path.relative_to(CAMPAIGN)),
        "router_accumulators_sha256": sha256(accumulators_path),
        "metadata": str(metadata_path.relative_to(CAMPAIGN)),
        "metadata_sha256": sha256(metadata_path),
        "examples": metadata["retained_examples"],
        "tokens": metadata["total_tokens"],
        "seconds": metadata["calibration_seconds"],
        "total_seconds": metadata["total_seconds"],
    }


def build_and_validate_states(environment: dict[str, str]) -> dict:
    output = CALIBRATION / "score_states"
    python = str(ROOT / ".venv" / "calib" / "bin" / "python")
    run_logged(
        [
            python,
            "scripts/build_qwen38_eval_states.py",
            str(OBSERVER / "calibration_state.pt"),
            str(OBSERVER / "router_stability" / "router_stability_accumulators.npz"),
            str(output),
        ],
        environment,
        LOG,
    )
    run_logged(
        [
            python,
            "scripts/build_seap_states.py",
            str(output / "selection-stability" / "state.pt"),
            "--output-dir",
            str(output / "rsep"),
            "--deltas",
            "2",
            "--lambdas",
            "0",
            "0.25",
            "0.5",
            "0.75",
        ],
        environment,
        LOG,
    )
    paths = {
        "reap": output / "reap" / "state.pt",
        "selection_stability": output / "selection-stability" / "state.pt",
        "rsep_0.00": output / "rsep" / "delta-2" / "lambda-0.00" / "state.pt",
        "rsep_0.25": output / "rsep" / "delta-2" / "lambda-0.25" / "state.pt",
        "rsep_0.50": output / "rsep" / "delta-2" / "lambda-0.50" / "state.pt",
        "rsep_0.75": output / "rsep" / "delta-2" / "lambda-0.75" / "state.pt",
    }
    records = {}
    for name, path in paths.items():
        derived = torch.load(path, map_location="cpu", weights_only=False)
        if sorted(derived) != list(range(48)):
            raise RuntimeError(f"Derived state {name} has incomplete layers")
        score_key = "reap_score" if name == "reap" else "seap_score"
        if any(derived[layer][score_key].shape != (512,) for layer in derived):
            raise RuntimeError(f"Derived state {name} has invalid expert score shapes")
        records[name] = {
            "path": str(path.relative_to(CAMPAIGN)),
            "sha256": sha256(path),
            "score_key": score_key,
        }
    return records


def main() -> None:
    global LOG
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-pid", type=int)
    parser.add_argument("--attempt", type=int)
    args = parser.parse_args()

    CALIBRATION.mkdir(parents=True, exist_ok=True)
    lock_handle = (CALIBRATION / "shared_calibration.lock").open("w")
    try:
        fcntl.flock(lock_handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError("Another shared-calibration launcher already holds the lock") from exc

    wait_for_dense(args.wait_for_pid)
    existing_state = load_json(STATUS)
    existing = existing_state.setdefault("shared_calibration", {})
    history = existing.setdefault("attempts", [])
    if existing.get("attempt") and not any(
        item.get("attempt") == existing["attempt"] for item in history
    ):
        history.append(
            {
                key: value
                for key, value in existing.items()
                if key not in {"attempts", "artifacts", "score_states"}
            }
        )
    attempt_number = args.attempt or int(existing.get("attempt", 0)) + 1
    if attempt_number < 1:
        raise RuntimeError(f"Calibration attempt must be positive, got {attempt_number}")
    LOG = CAMPAIGN / "logs" / f"shared_calibration_attempt_{attempt_number}.log"
    dump_json(STATUS, existing_state)
    tokenized, manifest = verify_population()
    started = now()
    update_status(
        "shared_calibration_running",
        "calibration_running",
        "Complete the single shared calibration, validate it, and derive all score states.",
        attempt=attempt_number,
        started_at=started,
        log=str(LOG.relative_to(CAMPAIGN)),
        approved_examples=12_228,
        population_manifest=str((CALIBRATION / "calibration_manifest.json").relative_to(CAMPAIGN)),
        population_manifest_sha256=sha256(CALIBRATION / "calibration_manifest.json"),
        tokenized_examples=str(tokenized.relative_to(ROOT)),
        tokenized_examples_sha256=sha256(tokenized),
    )

    environment = os.environ.copy()
    environment.update(
        PYTHONPATH=str(ROOT / "src"),
        QWEN4_MODEL_PATH=str(MODEL),
        QWEN4_OUTPUT_DIR=str(OBSERVER),
        QWEN4_CALIBRATION_DATA=str(tokenized),
        QWEN4_MAX_SAMPLES="12228",
        QWEN4_SEED="42",
        QWEN4_MODEL_MAX_LENGTH="16384",
        QWEN4_PACK_SAMPLES="0",
        QWEN4_BATCH_SIZE=os.environ.get("QWEN4_BATCH_SIZE", "1"),
        QWEN4_FORWARD_BATCH_SIZE=os.environ.get("QWEN4_FORWARD_BATCH_SIZE", "1"),
        QWEN4_MAX_BATCH_TOKENS=os.environ.get("QWEN4_MAX_BATCH_TOKENS", "0"),
        QWEN4_SORT_BY_LENGTH=os.environ.get("QWEN4_SORT_BY_LENGTH", "0"),
        QWEN4_RESUME_CHECKPOINT=os.environ.get("QWEN4_RESUME_CHECKPOINT", ""),
        QWEN4_VARIANCE_MULTIPLIERS="1.0",
        QWEN4_SAVE_ROUTING_EVENTS="0",
        QWEN4_CHECKPOINT_EVERY="1024",
        QWEN4_DISABLE_CUDNN_SDP="1",
        QWEN4_EXPERT_PARALLEL="0",
        QWEN4_EXPERTS_IMPLEMENTATION="grouped_mm",
    )
    python = str(ROOT / ".venv" / "calib" / "bin" / "python")
    command = [python, "experiments/qwen4_calibrate.py"]
    try:
        run_logged(command, environment, LOG)
        artifacts = validate_observer_state()
        score_states = build_and_validate_states(environment)
    except BaseException as exc:
        update_status(
            "shared_calibration_failed",
            "calibration_failed",
            f"Diagnose shared calibration attempt {attempt_number} from its preserved log and artifacts.",
            attempt=attempt_number,
            started_at=started,
            failed_at=now(),
            error=repr(exc),
            log=str(LOG.relative_to(CAMPAIGN)),
        )
        raise

    completed = now()
    record = {
        "status": "completed",
        "attempt": attempt_number,
        "started_at": started,
        "completed_at": completed,
        "settings": {
            "dataset": manifest["dataset"],
            "split": manifest["split"],
            "seed": 42,
            "examples": 12_228,
            "maximum_sequence_length": 16_384,
            "packing": False,
            "truncation": False,
            "batch_size": int(environment["QWEN4_BATCH_SIZE"]),
            "forward_batch_size": int(environment["QWEN4_FORWARD_BATCH_SIZE"]),
            "max_batch_tokens": int(environment["QWEN4_MAX_BATCH_TOKENS"]) or None,
            "sort_by_length": environment["QWEN4_SORT_BY_LENGTH"].lower() in {"1", "true", "yes"},
            "resumed_from_checkpoint": environment["QWEN4_RESUME_CHECKPOINT"] or None,
            "variance_multiplier": 1.0,
            "experts_implementation": "grouped_mm",
        },
        "artifacts": artifacts,
        "score_states": score_states,
        "log": str(LOG.relative_to(CAMPAIGN)),
    }
    dump_json(CALIBRATION / "shared_calibration_record.json", record)
    update_status(
        "shared_calibration_completed",
        "calibration_completed",
        "Materialize and validate the 25% REAP-only checkpoint, then evaluate it.",
        **record,
    )
    print("SHARED_CALIBRATION_VALIDATED " + json.dumps(record, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
