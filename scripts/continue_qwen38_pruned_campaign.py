"""Resume and run the remaining pruning experiments one at a time."""

from __future__ import annotations

import json
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN = ROOT / "artifacts" / "qwen3.8_flash_next_rp_exp"
STATUS = CAMPAIGN / "status.json"
LOG = CAMPAIGN / "logs" / "sequential_campaign_runner.log"
PYTHON = ROOT / ".venv" / "calib" / "bin" / "python"
RUNNER = ROOT / "scripts" / "run_qwen38_pruned_campaign.py"


def stamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_status() -> dict:
    with STATUS.open() as handle:
        return json.load(handle)


def terminal(record: dict) -> bool:
    state = str(record.get("status", ""))
    return state == "completed" or state.endswith("failed_after_3_attempts")


def active_campaign_processes() -> list[tuple[int, str]]:
    active = []
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit():
            continue
        try:
            argv = [
                item.decode(errors="replace")
                for item in (proc / "cmdline").read_bytes().split(b"\0")
                if item
            ]
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
        executable = Path(argv[0]).name.lower() if argv else ""
        is_python = "python" in executable
        is_runner = is_python and any(
            Path(arg).as_posix().endswith("scripts/run_qwen38_pruned_campaign.py")
            for arg in argv[1:]
        )
        is_vllm = is_python and (
            any(Path(arg).name in {"vllm", "vllm-openai"} for arg in argv[1:])
            or any("vllm.entrypoints" in arg for arg in argv[1:])
        )
        if is_runner or is_vllm:
            active.append((int(proc.name), "runner" if is_runner else "vllm"))
    return active


def campaign_finished(state: dict) -> bool:
    records = state.get("pruned_experiments", [])
    return (
        state.get("status") in {"completed", "completed_with_failures"}
        and len(records) == 14
        and all(terminal(record) for record in records)
    )


def main() -> None:
    LOG.parent.mkdir(parents=True, exist_ok=True)
    with LOG.open("a", buffering=1) as log:
        log.write(f"\n[{stamp()}] Sequential campaign controller started.\n")
        while True:
            state = read_status()
            if campaign_finished(state):
                log.write(f"[{stamp()}] All experiments reached terminal status.\n")
                return
            shared = state.get("shared_calibration", {})
            if shared.get("status") != "completed":
                log.write(
                    f"[{stamp()}] Waiting for shared calibration status "
                    f"{shared.get('status')!r}.\n"
                )
                time.sleep(30)
                continue
            active = active_campaign_processes()
            if active:
                log.write(f"[{stamp()}] Waiting for active campaign processes: {active}.\n")
                time.sleep(15)
                continue

            command = [str(PYTHON), "-u", str(RUNNER)]
            log.write(f"[{stamp()}] Running remaining experiments sequentially: {command}.\n")
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
                check=False,
            )
            log.write(f"[{stamp()}] Sequential runner exited with {result.returncode}.\n")
            state = read_status()
            if campaign_finished(state):
                log.write(f"[{stamp()}] All experiments reached terminal status.\n")
                return
            # A lock race or unexpected interruption is recoverable: the campaign
            # runner resumes from status.json and reuses an existing checkpoint.
            time.sleep(15)


if __name__ == "__main__":
    main()
