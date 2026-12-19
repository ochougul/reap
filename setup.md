# Normal SEAP experiment setup

## Worktree

- Path: `/home/ubuntu/ochougul/reap-normal-seap`
- Branch: `qwen3.8-flash-next-support`
- Starting commit: `04efbf53e37deffc3ecd533f6e8e8e4e2b05cd0d`
- Git submodules are initialized at the commits pinned by this branch.

This branch contains the standard Qwen3.8 SEAP calibration, pruning, and
evaluation workflow without the later sensitivity, damage-curve, or
nonuniform-pruning experiments.

## Environments

### Calibration

`.venv/calib` is a symbolic link to the existing Qwen FP8 calibration
environment:

```text
/home/ubuntu/ochougul/reap/.venv-eval
```

Verified core versions:

```text
Python       3.12.10
PyTorch      2.13.0+cu130
Transformers 5.17.0
Accelerate   1.15.0
Datasets     3.6.0
Triton       3.7.1
```

Run calibration commands from the worktree root with its source directory on
`PYTHONPATH`:

```bash
cd /home/ubuntu/ochougul/reap-normal-seap
PYTHONPATH=src .venv/calib/bin/python experiments/qwen4_calibrate.py
```

The calibration dataset and output directory can be selected independently:

```bash
QWEN4_DATASET_NAME=theblackcat102/evol-codealpaca-v1 \
QWEN4_DATASET_SPLIT=train \
QWEN4_OUTPUT_DIR=artifacts/Qwen3.8-Flash-Next-FP8/evol-codealpaca \
PYTHONPATH=src .venv/calib/bin/python experiments/qwen4_calibrate.py
```

Use a different `QWEN4_OUTPUT_DIR` for every calibration dataset so states and
metadata are not overwritten.

### Evaluation

`.venv/eval` is a separate environment created for the recorded Qwen3.8
evaluation workflow.

Verified core versions:

```text
Python        3.12.10
PyTorch       2.7.1
Transformers  4.55.0
Accelerate    1.10.0
Datasets      3.6.0
vLLM          0.10.0
lm-eval       0.4.9.1
EvalPlus      0.1.0.dev820 (vendored editable checkout)
LiveCodeBench 0.1.0 (vendored editable checkout)
```

EvalPlus example:

```bash
cd /home/ubuntu/ochougul/reap-normal-seap
EVALPLUS_MODEL=/path/to/pruned/checkpoint \
EVALPLUS_OUTPUT=artifacts/evalplus/my-run \
PYTHONPATH=src .venv/eval/bin/python scripts/run_evalplus_qwen38.py
```

The wrapper evaluates MBPP+ and HumanEval+. LiveCodeBench and lm-eval can be
run through the REAP evaluation entrypoint described in
`qwen3.8-flash-next-seap-handoff.md` and `SEAP_EXPERIMENTS.md`.

## Environment policy

- Use `.venv/calib` only for calibration and FP8 model operations.
- Use `.venv/eval` for vLLM and accuracy benchmarks.
- Run commands from this worktree and set `PYTHONPATH=src` so they import this
  branch rather than the original dirty worktree.
- Do not install this repository's complete `pyproject.toml` into the
  evaluation environment. Its dependency declarations describe the newer
  calibration stack and conflict with the recorded evaluation versions.
