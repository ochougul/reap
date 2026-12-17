"""Run sequential 100-example Qwen3.8 calibration batch-size smoke tests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts" / "qwen3.8_flash_next_rp_exp"
CALIBRATION = CAMPAIGN / "calibration"
SOURCE = CALIBRATION / "tokenized_examples.pt"
MODEL = Path(
    "/home/ubuntu/hf_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/"
    "snapshots/236dfdf285828023ca3bcd3f37366c58a3469b13"
)
SIZES = (8, 16, 32)


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_manifest(path: Path, value: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def update_campaign_status(status: str, run_dir: Path, manifest_path: Path) -> None:
    status_path = CAMPAIGN / "status.json"
    state = json.loads(status_path.read_text())
    campaign_was_complete = bool(state.get("campaign_completed_at"))
    if campaign_was_complete:
        if status == "running":
            if state.get("artifact_audit"):
                state.setdefault("artifact_audit_history", []).append(
                    state.pop("artifact_audit")
                )
            state.update(
                status="additional_calibration_smoke_running",
                stage="additional_calibration_smoke",
                next_action="Complete the requested calibration batch-size smoke tests sequentially, then refresh the artifact audit and report.",
            )
        else:
            state.update(
                status="completed",
                stage="campaign_completed",
                next_action="Refresh the artifact audit and report after the additional calibration smoke tests.",
            )
    else:
        state.update(
            status=f"calibration_batch_smoke_{status}",
            stage=f"calibration_batch_smoke_{status}",
            next_action="After the sequential batch-size smoke tests, run the full 12,228-example calibration at the largest passing batch size.",
        )
    shared = state.setdefault("shared_calibration", {})
    if campaign_was_complete and status == "running":
        previous = shared.get("batch_size_smoke")
        previous_manifest = (previous or {}).get("manifest")
        current_manifest = str(manifest_path.relative_to(CAMPAIGN))
        if previous_manifest and previous_manifest != current_manifest:
            history = shared.setdefault("batch_size_smoke_history", [])
            if all(item.get("manifest") != previous_manifest for item in history):
                history.append(previous)
    if not campaign_was_complete:
        shared["status"] = f"batch_size_smoke_{status}"
    shared["batch_size_smoke"] = {
        "status": status,
        "run_dir": str(run_dir.relative_to(CAMPAIGN)),
        "manifest": str(manifest_path.relative_to(CAMPAIGN)),
        "updated_at": now(),
    }
    temporary = status_path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(state, indent=2) + "\n")
    temporary.replace(status_path)


def prepare_smoke_population(run_dir: Path) -> tuple[Path, dict]:
    examples = torch.load(SOURCE, map_location="cpu", weights_only=False)
    if len(examples) != 12_228:
        raise RuntimeError(f"Expected 12,228 approved examples, got {len(examples)}")
    longest = sorted(
        enumerate(examples), key=lambda item: (-int(item[1].numel()), item[0])
    )[:100]
    selected = [tokens for _, tokens in longest]
    data_path = run_dir / "longest_100_examples.pt"
    torch.save(selected, data_path)
    details = {
        "source": str(SOURCE.relative_to(ROOT)),
        "source_sha256": sha256(SOURCE),
        "selection": "100 longest sequences from the approved 12,228-example population",
        "source_indices": [index for index, _ in longest],
        "examples": len(selected),
        "token_lengths": [int(tokens.numel()) for tokens in selected],
        "tokens": sum(int(tokens.numel()) for tokens in selected),
        "maximum_sequence_length": 16_384,
        "packing": False,
        "truncation": False,
        "data": str(data_path.relative_to(ROOT)),
        "data_sha256": sha256(data_path),
    }
    return data_path, details


class GpuSampler(threading.Thread):
    def __init__(self, output: Path) -> None:
        super().__init__(daemon=True)
        self.output = output
        self.stop_requested = threading.Event()

    def run(self) -> None:
        with self.output.open("w", buffering=1) as stream:
            while not self.stop_requested.is_set():
                result = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=timestamp,index,memory.used,memory.free,utilization.gpu",
                        "--format=csv,noheader",
                    ],
                    text=True,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
                stream.write(result.stdout)
                self.stop_requested.wait(2)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        choices=SIZES,
        default=list(SIZES),
        help="Batch sizes to run sequentially.",
    )
    parser.add_argument(
        "--forward-batches",
        type=int,
        default=0,
        help="Stop each size after this many calibration batches (0 processes all 100 examples).",
    )
    args = parser.parse_args()
    if args.forward_batches < 0:
        parser.error("--forward-batches must be non-negative")

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run_dir = CALIBRATION / "batch_size_smoke" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    data_path, population = prepare_smoke_population(run_dir)
    manifest_path = run_dir / "results.json"
    results = {
        "run_id": run_id,
        "started_at": now(),
        "status": "running",
        "population": population,
        "sequence": list(args.sizes),
        "settings": {
            "batch_size": f"tested values {', '.join(map(str, args.sizes))} sequentially",
            "forward_batch_size": "equal to each tested batch size",
            "forward_batches_per_size": args.forward_batches or None,
            "maximum_padded_tokens": None,
            "model_maximum_sequence_length": 16_384,
            "packing": False,
            "truncation": False,
            "seed": 42,
            "sort_by_length": True,
            "experts_implementation": "grouped_mm",
        },
        "runs": [],
    }
    write_manifest(manifest_path, results)
    update_campaign_status("running", run_dir, manifest_path)

    python = str(ROOT / ".venv" / "calib" / "bin" / "python")
    for size in args.sizes:
        requested_examples = (
            min(population["examples"], size * args.forward_batches)
            if args.forward_batches
            else population["examples"]
        )
        output_dir = run_dir / f"batch_{size:02d}"
        output_dir.mkdir()
        log_path = run_dir / f"batch_{size:02d}.log"
        memory_path = run_dir / f"batch_{size:02d}_gpu_memory.csv"
        environment = os.environ.copy()
        environment.update(
            PYTHONPATH=str(ROOT / "src"),
            QWEN4_MODEL_PATH=str(MODEL),
            QWEN4_OUTPUT_DIR=str(output_dir),
            QWEN4_CALIBRATION_DATA=str(data_path),
            QWEN4_MAX_SAMPLES="100",
            QWEN4_LIMIT_SAMPLES=(
                str(requested_examples)
                if requested_examples < population["examples"]
                else "0"
            ),
            QWEN4_SEED="42",
            QWEN4_MODEL_MAX_LENGTH="16384",
            QWEN4_PACK_SAMPLES="0",
            QWEN4_BATCH_SIZE=str(size),
            QWEN4_FORWARD_BATCH_SIZE=str(size),
            QWEN4_MAX_BATCH_TOKENS="0",
            QWEN4_SORT_BY_LENGTH="0",
            QWEN4_RESUME_CHECKPOINT="",
            QWEN4_VARIANCE_MULTIPLIERS="1.0",
            QWEN4_SAVE_ROUTING_EVENTS="0",
            QWEN4_CHECKPOINT_EVERY="0",
            QWEN4_DISABLE_CUDNN_SDP="1",
            QWEN4_EXPERT_PARALLEL="0",
            QWEN4_EXPERTS_IMPLEMENTATION="grouped_mm",
        )
        command = [python, "experiments/qwen4_calibrate.py"]
        run = {
            "batch_size": size,
            "forward_batch_size": size,
            "requested_examples": requested_examples,
            "forward_batches_limit": args.forward_batches or None,
            "forward_passes": (requested_examples + size - 1) // size,
            "forward_passes_requested": (requested_examples + size - 1) // size,
            "forward_passes_completed": 0,
            "output_dir": str(output_dir.relative_to(ROOT)),
            "started_at": now(),
            "log": str(log_path.relative_to(ROOT)),
            "gpu_memory_samples": str(memory_path.relative_to(ROOT)),
            "command": command,
            "runtime_environment_overrides": {
                key: environment[key]
                for key in ("PYTORCH_CUDA_ALLOC_CONF", "CUDA_LAUNCH_BLOCKING")
                if environment.get(key)
            },
            "status": "running",
        }
        results["runs"].append(run)
        write_manifest(manifest_path, results)
        print(
            f"START batch_size={size} examples={requested_examples} "
            f"forward_batches_limit={args.forward_batches or 'all'} log={run['log']}",
            flush=True,
        )
        sampler = GpuSampler(memory_path)
        sampler.start()
        try:
            with log_path.open("w", buffering=1) as log:
                completed = subprocess.run(
                    command,
                    cwd=ROOT,
                    env=environment,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
        finally:
            sampler.stop_requested.set()
            sampler.join()
        run["completed_at"] = now()
        run["return_code"] = completed.returncode
        run["status"] = "passed" if completed.returncode == 0 else "failed"
        run["elapsed_seconds"] = (
            datetime.fromisoformat(run["completed_at"])
            - datetime.fromisoformat(run["started_at"])
        ).total_seconds()
        if completed.returncode == 0:
            metadata_path = output_dir / "metadata.json"
            metadata = json.loads(metadata_path.read_text())
            run["retained_examples"] = metadata.get("retained_examples")
            run["total_tokens"] = metadata.get("total_tokens")
            run["forward_passes_completed"] = metadata.get(
                "forward_passes", run["forward_passes_requested"]
            )
            if run["retained_examples"] != requested_examples:
                run["status"] = "failed_validation"
                run["validation_error"] = (
                    f"Expected {requested_examples} retained examples, got {run['retained_examples']}"
                )
        else:
            failure_log = log_path.read_text(errors="replace").lower()
            if "illegal memory access" in failure_log:
                run["failure_reason"] = "CUDA illegal memory access before first forward completed"
            elif "out of memory" in failure_log:
                run["failure_reason"] = "CUDA out of memory before first forward completed"
        write_manifest(manifest_path, results)
        print(
            f"FINISH batch_size={size} status={run['status']} "
            f"elapsed_seconds={round((datetime.fromisoformat(run['completed_at']) - datetime.fromisoformat(run['started_at'])).total_seconds(), 1)}",
            flush=True,
        )
        # Run all requested sizes even if one fails; each run has an isolated
        # process and output directory, so an OOM at one size does not prevent
        # measuring the other requested sizes.

    if len(results["runs"]) == len(args.sizes):
        results["status"] = (
            "all_smokes_passed"
            if all(item["status"] == "passed" for item in results["runs"])
            else "completed_with_failures"
        )
    results["completed_at"] = now()
    write_manifest(manifest_path, results)
    update_campaign_status(results["status"], run_dir, manifest_path)
    print(
        "BATCH_SMOKE_RESULTS "
        + json.dumps(
            {
                "status": results["status"],
                "manifest": str(manifest_path.relative_to(ROOT)),
                "runs": results["runs"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return 0 if len(results["runs"]) == len(args.sizes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
