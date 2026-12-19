"""Fill RSEP_EXPERIMENT_RESULTS.xlsx from campaign result folders (Q38-E1-s42 only).

results/<slug>/code/attempt_N/evaluation/summary.json (scripts/run_qwen38_variant_eval.py output)
results/<slug>/suite/scores.json   (scripts/run_qwen38_suite_eval.py output)
slug = dense | <method>_<25|50>, method in frequency, ean_sum, reap, rsep_0.25, rsep_0.50, rsep_0.75
Only writes cells whose source value exists; never touches Derived rows.
Run: PYTHONPATH=/tmp/pylib python3 fill_xlsx.py [--dry-run]
"""
import json
import pathlib
import sys

import openpyxl

ROOT = pathlib.Path(__file__).resolve().parents[2]
CAMP = pathlib.Path(__file__).resolve().parent
XLSX = ROOT / "RSEP_EXPERIMENT_RESULTS.xlsx"
COLS = {"frequency": "H", "ean_sum": "J", "reap": "K", "rsep_0.25": "L", "rsep_0.50": "M", "rsep_0.75": "N"}
BENCH = {  # xlsx column-D label -> (source, key)
    "HumanEval+": ("code", "humaneval_plus"), "MBPP+": ("code", "mbpp_plus"),
    "LiveCodeBench": ("code", "livecodebench"),
    "GSM8K": ("suite", "gsm8k"), "MATH-500": ("suite", "math500"),
    "BFCLv3 — non-live": ("suite", "bfcl_non_live"), "BFCLv3 — live": ("suite", "bfcl_live"),
    "BFCLv3 — multi-turn": ("suite", "bfcl_multi_turn"), "BFCLv3 — overall": ("suite", "bfcl_overall"),
    **{k: ("suite", k) for k in ["arc_challenge", "arc_easy", "boolq", "hellaswag", "mmlu",
                                 "openbookqa", "rte", "winogrande"]},
    "IFEval": ("suite", "ifeval"), "BBH": ("suite", "bbh"),
}


def load(slug):
    out = {}
    for code in sorted((CAMP / "results" / slug / "code").glob("attempt_*/evaluation/summary.json"),
                       key=lambda p: int(p.parent.parent.name.split("_")[1])):
        c = json.loads(code.read_text())
        if c.get("status") == "completed":
            out["humaneval_plus"] = c["humaneval_plus"]["pass_at_1_plus"]
            out["mbpp_plus"] = c["mbpp_plus"]["pass_at_1_plus"]
            out["livecodebench"] = c["livecodebench"]["pass_at_1"]
    suite = CAMP / "results" / slug / "suite" / "scores.json"
    if suite.is_file():
        s = json.loads(suite.read_text())
        for _, key in BENCH.values():
            v = s.get(key)
            if isinstance(v, dict):
                v = v.get("score")
            if isinstance(v, (int, float)):
                out[key] = float(v)
    return out


def main():
    dry = "--dry-run" in sys.argv
    wb = openpyxl.load_workbook(XLSX)
    ws = wb["Q38"]
    written = 0
    for r in range(11, 143):
        if ws.cell(r, 2).value != "E1" or str(ws.cell(r, 6).value) != "42":
            continue
        label, ratio = ws.cell(r, 4).value, float(ws.cell(r, 7).value)
        if label not in BENCH:
            continue
        _, key = BENCH[label]
        pct = int(round(ratio * 100))
        for method, col in COLS.items():
            slug = f"{method}_{pct}"
            val = load(slug).get(key)
            if val is None:
                continue
            ws[f"{col}{r}"] = val
            written += 1
            ws[f"U{r}"] = "artifacts/qwen3.8_rsep_eval_campaign/results/<method>_%d" % pct
        ws[f"V{r}"] = "HOPE not run (stats not captured). RSEP per RSEP_DEFINITION.md (rank-disp var2.0 δ2)."
    # Dense reference
    dense = load("dense")
    dr = wb["Dense Reference"]
    for r in range(9, 28):
        if dr.cell(r, 1).value != "Q38":
            continue
        label = dr.cell(r, 2).value
        if label in BENCH and BENCH[label][1] in dense:
            dr.cell(r, 5).value = dense[BENCH[label][1]]
            dr.cell(r, 8).value = "artifacts/qwen3.8_rsep_eval_campaign/results/dense"
            written += 1
    print(f"cells written: {written}")
    if not dry:
        wb.save(XLSX)


if __name__ == "__main__":
    main()
