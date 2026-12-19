"""Compare our HOPE/REAP calibration statistics against an upstream-HOPE reference.

Run: .venv/calib/bin/python -I scripts/compare_hope_reference.py
Reads (never imports) artifacts/hope_validation/upstream; writes comparison.json/COMPARISON.md.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "third-party" / "hope_pylib"))
sys.path.insert(0, str(ROOT / "src"))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from reap.hope import build_f_matrix, solve_qp  # noqa: E402

VAL = ROOT / "artifacts" / "hope_validation"
UP, OURS, RES = VAL / "upstream", VAL / "ours", VAL / "ours_resume"
NUM_EXPERTS = 512
NPRUNE = (128, 256)


def agg(values):
    a = np.asarray(values, dtype=np.float64)
    return {"min": float(a.min()), "median": float(np.median(a)), "max": float(a.max()),
            "argmin_ord": int(a.argmin()), "argmax_ord": int(a.argmax())}


def rel_fro(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-300))


def jac(a, b):
    a, b = set(map(int, a)), set(map(int, b))
    return len(a & b) / len(a | b)


def sp(a, b):
    return float(spearmanr(a, b).correlation)


def np_(t):
    return t.numpy() if torch.is_tensor(t) else np.asarray(t)


def main():
    hs = torch.load(OURS / "hope_state.pt", map_location="cpu", weights_only=False)["layers"]
    cal = torch.load(OURS / "calibration_state.pt", map_location="cpu", weights_only=False)
    keys = sorted(int(k) for k in hs)
    assert len(keys) == 48, len(keys)
    mapping = {k: i for i, k in enumerate(keys)}  # our model layer -> upstream ordinal
    print("layer mapping (ours model layer -> upstream ordinal):")
    print(mapping)

    f = h5py.File(UP / "obs.h5", "r")
    up = {i: {k: f[f"layer_{i}"][k][()] for k in f[f"layer_{i}"]} for i in range(48)}
    ps = {n: json.load(open(UP / f"pruneset_{n}.json")) for n in NPRUNE}
    psr = {n: json.load(open(UP / f"pruneset_reap_{n}.json")) for n in NPRUNE}
    states = {}
    for n, name in ((128, "hope_25"), (256, "hope_50")):
        st = torch.load(VAL / "ours" / "states" / name / "state.pt", map_location="cpu", weights_only=False)
        states[n] = st

    out = {"mapping": {str(k): v for k, v in mapping.items()}}
    per = {}  # metric -> list over ordinals
    def put(name, o, v):
        per.setdefault(name, {})[o] = v

    for k in keys:
        o = mapping[k]
        a, b = hs[k], up[o]
        put("coselect_exact", o, bool(np.array_equal(np_(a["coselect_counts"]), b["coselect_counts"])))
        put("coselect_max_abs_diff", o, int(np.abs(np_(a["coselect_counts"]) - b["coselect_counts"]).max()))
        put("total_tokens_equal", o, int(a["total_tokens"]) == int(b["total_tokens"]))
        put("gate_sums_rel", o, rel_fro(np_(a["gate_sums"]), b["gate_sums"]))
        for key in ("norm_prod_sums", "gate_norm_sums", "norm_sums"):
            put(key + "_rel", o, rel_fro(np_(a[key]), b[key]))
        Fa = build_f_matrix(a["norm_prod_sums"], a["coselect_counts"])
        Fb = build_f_matrix(b["norm_prod_sums"], b["coselect_counts"])
        put("F_rel", o, rel_fro(Fa, Fb))
        put("F_diag_spearman", o, sp(np.diag(Fa), np.diag(Fb)))
        for n in NPRUNE:
            sc = states[n][k]["seap_score"].numpy()
            mine = np.where(sc == 0)[0]
            theirs = np.array(ps[n][str(o)])
            put(f"hope{n}_pruned_jaccard", o, jac(mine, theirs))
            put(f"hope{n}_kept_jaccard", o, jac(np.where(sc != 0)[0], np.setdiff1d(np.arange(NUM_EXPERTS), theirs)))
            put(f"hope{n}_n_ours", o, int(len(mine)))
            # REAP
            reap = cal[k]["reap"].float().numpy()
            mine_r = np.argsort(reap, kind="stable")[:n]
            put(f"reap{n}_pruned_jaccard", o, jac(mine_r, psr[n][str(o)]))
        freq = np.diag(b["coselect_counts"]).astype(np.float64)
        upmetric = b["gate_norm_sums"] / np.maximum(freq, 1)
        put("reap_spearman_vs_upstream_metric", o, sp(cal[k]["reap"].float().numpy(), upmetric))
        for n in NPRUNE:  # sanity: does this metric reproduce upstream's reap pruneset?
            put(f"upstream_metric_vs_upstream_reap{n}_jaccard", o,
                jac(np.argsort(upmetric, kind="stable")[:n], psr[n][str(o)]))

    out["per_layer"] = {m: {str(o): v for o, v in d.items()} for m, d in per.items()}
    out["aggregate"] = {}
    for m, d in per.items():
        vals = [d[o] for o in sorted(d)]
        if isinstance(vals[0], bool):
            out["aggregate"][m] = {"all_true": all(vals), "n_true": int(sum(vals)), "n": len(vals)}
        else:
            out["aggregate"][m] = agg(vals)

    # (f) solver cross-check on upstream F
    cc = {}
    for o in (0, 15, 31, 47):
        Fb = build_f_matrix(up[o]["norm_prod_sums"], up[o]["coselect_counts"])
        pr, info = solve_qp(Fb, 128)
        cc[str(o)] = {"identical": sorted(map(int, pr)) == sorted(ps[128][str(o)]),
                      "jaccard": jac(pr, ps[128][str(o)]), "success": info["success"], "nit": info["nit"]}
    out["solver_crosscheck_upstream_F_128"] = cc

    # (g) resume
    rp = RES / "hope_state.pt"
    if rp.is_file():
        rs = torch.load(rp, map_location="cpu", weights_only=False)["layers"]
        res = {"counts_exact": True, "total_tokens_equal": True, "float_rel": {}}
        for k in keys:
            for key, v in hs[k].items():
                x, y = np_(rs[k][key]), np_(v)
                if key == "coselect_counts":
                    res["counts_exact"] &= bool(np.array_equal(x, y))
                elif key == "total_tokens":
                    res["total_tokens_equal"] &= int(x) == int(y)
                else:
                    res["float_rel"].setdefault(key, []).append(rel_fro(x, y))
        res["float_rel"] = {key: agg(v) for key, v in res["float_rel"].items()}
        out["resume_vs_ours"] = res
    else:
        out["resume_vs_ours"] = "ours_resume/hope_state.pt not present"

    (VAL / "comparison.json").write_text(json.dumps(out, indent=1) + "\n")

    lines = ["# HOPE comparison: ours vs upstream reference", "",
             "Layer mapping: sorted our MoE layer index -> upstream ordinal 0..47 (see comparison.json `mapping`).",
             "", "| metric | min | median | max | argmin ord | argmax ord |", "|---|---|---|---|---|---|"]
    for m, a in out["aggregate"].items():
        if "all_true" in a:
            lines.append(f"| {m} | all_true={a['all_true']} ({a['n_true']}/{a['n']}) | | | | |")
        else:
            lines.append(f"| {m} | {a['min']:.6g} | {a['median']:.6g} | {a['max']:.6g} | {a['argmin_ord']} | {a['argmax_ord']} |")
    lines += ["", "## Solver cross-check (our solve_qp on upstream F, 128 pruned)", ""]
    for o, c in cc.items():
        lines.append(f"- ordinal {o}: identical={c['identical']} jaccard={c['jaccard']:.4f} success={c['success']} nit={c['nit']}")
    lines += ["", "## Resume vs ours", "", f"{json.dumps(out['resume_vs_ours'], indent=1)}"]
    (VAL / "COMPARISON.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
