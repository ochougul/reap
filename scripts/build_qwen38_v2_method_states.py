"""Build the six Q38-E1-s42 pruning states from the v2 shared calibration.

Each output state is the full calibration_state with a ``seap_score`` key set to
the method's saliency (higher = keep), so every method is materialized with
``--method seap``. Frequency/REAP are also exposed under their native keys.

Stability-only is the lambda=0 endpoint of the same formula.
RSEP = lambda * normalized_REAP + (1 - lambda) * rank_stability, with
rank_stability = stability_sum[var=2.0, delta=2] / original_selected_count
(see RSEP_DEFINITION.md).
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pathlib

import torch

VARIANCE = 2.0
DELTA = 2.0
LAMBDAS = (0.25, 0.50, 0.75)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("calibration_dir", type=pathlib.Path)
    p.add_argument("output_dir", type=pathlib.Path)
    p.add_argument("--methods", default=None,
                   help="comma-separated subset to build (default: all); existing states are not touched")
    args = p.parse_args()

    cal = torch.load(args.calibration_dir / "calibration_state.pt", map_location="cpu", weights_only=False)
    rank = torch.load(args.calibration_dir / "rank_displacement_state.pt", map_location="cpu", weights_only=False)
    m = list(rank["variance_multipliers"]).index(VARIANCE)
    d = list(rank["deltas"]).index(DELTA)

    def stability(layer: int) -> torch.Tensor:
        s = rank["stability_sum"][layer][m, d].double()
        n = rank["original_selected_count"][layer].double()
        return torch.where(n > 0, s / n.clamp_min(1), torch.zeros_like(s)).float()

    def norm_reap(layer: int) -> torch.Tensor:
        r = cal[layer]["reap"].float()
        return r / r.max() if r.max() > 0 else torch.zeros_like(r)

    methods = {
        "frequency": lambda l: cal[l]["expert_frequency"].float(),
        "ean_sum": lambda l: cal[l]["ean_sum"].float(),
        "reap": lambda l: cal[l]["reap"].float(),
        # Stability-only = RSEP endpoint lambda=0 (same frozen stability score).
        "stability_only": lambda l: stability(l),
    }
    for lam in LAMBDAS:
        methods[f"rsep_{lam:.2f}"] = (lambda lam_: lambda l: lam_ * norm_reap(l) + (1 - lam_) * stability(l))(lam)

    if args.methods:
        wanted = args.methods.split(",")
        unknown = set(wanted) - set(methods)
        assert not unknown, unknown
        methods = {k: v for k, v in methods.items() if k in wanted}
    summary_path = args.output_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    for name, fn in methods.items():
        state = copy.deepcopy(cal)
        for layer in state:
            score = fn(layer)
            assert torch.isfinite(score).all(), (name, layer)
            state[layer]["seap_score"] = score
            if name.startswith("rsep") or name == "stability_only":
                state[layer]["stability_score"] = stability(layer)
        out = args.output_dir / name
        out.mkdir(parents=True, exist_ok=True)
        torch.save(state, out / "state.pt")
        digest = hashlib.sha256((out / "state.pt").read_bytes()).hexdigest()
        meta = {
            "method": name,
            "source": str(args.calibration_dir),
            "materialize_with": "--method seap",
            "score_key": "seap_score",
            "rsep_definition": {"stability": "rank_displacement", "variance_multiplier": VARIANCE,
                                "delta": DELTA,
                                "lambda": 0.0 if name == "stability_only" else float(name.split("_")[1])}
            if name.startswith("rsep") or name == "stability_only" else None,
            "state_sha256": digest,
        }
        (out / "metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
        summary[name] = digest
        print(name, digest)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
