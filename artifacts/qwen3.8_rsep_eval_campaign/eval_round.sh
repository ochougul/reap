#!/usr/bin/env bash
# Usage: eval_round.sh <slug> <checkpoint_dir>
# Runs CODE (HumanEval+, MBPP+, LCB @300 s) then MATH/TOOL/GEN for one checkpoint. Resumable.
set -uo pipefail
SLUG=$1; CKPT=$2
ROOT=/home/ubuntu/ochougul/reap-normal-seap; CAMP=$ROOT/artifacts/qwen3.8_rsep_eval_campaign
R=$CAMP/results/$SLUG; mkdir -p $R/code $R/suite $R/logs
cd $ROOT
export PYTHONPATH=$ROOT/src:$ROOT/third-party/evalplus:$ROOT/third-party/LiveCodeBench
export QWEN38_LCB_TIMEOUT_SECONDS=300 QWEN38_SKIP_CAMPAIGN_REPORT=1
code_ok() { ls $R/code/attempt_*/evaluation/summary.json 2>/dev/null | xargs -r grep -l '"status": "completed"' | grep -q .; }
for a in 1 2 3; do
  code_ok && break
  [ -f $R/code/attempt_$a/evaluation/summary.json ] && continue
  mkdir -p $R/code/attempt_$a/evaluation
  echo "[$(date -u +%FT%TZ)] CODE attempt $a" | tee -a $R/logs/round.log
  .venv/eval/bin/python scripts/run_qwen38_variant_eval.py "$CKPT" $R/code/attempt_$a/evaluation > $R/logs/code_attempt_$a.log 2>&1
  echo "[$(date -u +%FT%TZ)] CODE attempt $a exit $?" | tee -a $R/logs/round.log
  pkill -f "vllm serve $CKPT" 2>/dev/null; sleep 20
done
code_ok && echo "CODE_OK" | tee -a $R/logs/round.log || echo "CODE_FAILED" | tee -a $R/logs/round.log
for a in 1 2; do
  [ -f $R/suite/scores.json ] && python3 -c "import json,sys;d=json.load(open('$R/suite/scores.json'));sys.exit(0 if all(isinstance(d.get(k),(int,float)) for k in ['gsm8k','math500','bfcl_non_live','bfcl_live','bfcl_multi_turn','bfcl_overall','arc_challenge','arc_easy','boolq','hellaswag','mmlu','openbookqa','rte','winogrande','ifeval','bbh']) else 1)" && break
  echo "[$(date -u +%FT%TZ)] SUITE attempt $a" | tee -a $R/logs/round.log
  .venv/eval/bin/python scripts/run_qwen38_suite_eval.py "$CKPT" $R/suite --suites math,tool,gen > $R/logs/suite_attempt_$a.log 2>&1
  echo "[$(date -u +%FT%TZ)] SUITE attempt $a exit $?" | tee -a $R/logs/round.log
  pkill -f "vllm serve $CKPT" 2>/dev/null; sleep 20
done
echo "ROUND_DONE $SLUG" | tee -a $R/logs/round.log
