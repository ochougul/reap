"""HOPE (higher-order pruning of experts) statistics and solver.

Ported from awslabs/HOPE (Apache-2.0), upstream commit
f335c52d6dd2e97a3d2611c08b950386d43fb529 (arXiv 2609.18916):

* ``hope/calibrate.py`` lines ~72-214 (per-layer accumulators, first-order and
  pairwise statistics): re-implemented here as a fully vectorised accumulator
  fed with the (expert ids, applied gate weights, unscaled expert-output norms)
  that our calibration already holds, instead of upstream's forward hook that
  re-runs the experts.
* ``hope/solve.py`` lines 18-30 (``build_f_matrix``), 34-72 (``solve_qp``) and
  the pruned-set extraction at line ~130: ported faithfully (same SLSQP call,
  options, rounding).

Definitions (per MoE layer, per routed token, over the K selected experts, with
``g`` the routing weight multiplied into the expert output and ``n`` the
float32 L2 norm of the *unscaled* routed expert output; no shared expert):

* ``norm_prod_sums[i, j] += g_i g_j n_i n_j`` for every ordered slot pair
  (i != j), and ``[i, i] += g_i^2 n_i^2``;
* ``coselect_counts[i, j] += 1`` for every ordered co-selected pair, and
  ``[i, i] += 1`` per routed token;
* ``F = norm_prod_sums / coselect_counts`` where counts > 0, else 0.

Per layer minimise ``b^T F b`` over ``b in [0,1]^E``, ``sum(b) = num_prune``;
the ``num_prune`` largest entries of the relaxed solution are pruned.
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np
import scipy.optimize
import torch

UPSTREAM_COMMIT = "f335c52d6dd2e97a3d2611c08b950386d43fb529"

_VECTOR_KEYS = (
    "gate_sums", "norm_sums", "norm_square_sums", "gate_norm_sums",
    "gate_norm_square_sums",
)
_MATRIX_KEYS = ("norm_prod_sums", "coselect_counts")
_PAIR_CHUNK_TOKENS = 32768


class HopeAccumulator:
    """Per-layer HOPE statistics, accumulated on the device of the inputs."""

    def __init__(self) -> None:
        self.layers: dict[int, dict[str, torch.Tensor]] = {}
        self.num_experts: dict[int, int] = {}

    def _ensure(self, layer: int, num_experts: int, device) -> dict[str, torch.Tensor]:
        device = torch.device(device)
        stats = self.layers.get(layer)
        if stats is None:
            f64 = dict(dtype=torch.float64, device=device)
            stats = {
                "norm_prod_sums": torch.zeros(num_experts, num_experts, **f64),
                "coselect_counts": torch.zeros(
                    num_experts, num_experts, dtype=torch.int64, device=device
                ),
                **{key: torch.zeros(num_experts, **f64) for key in _VECTOR_KEYS},
                "total_tokens": torch.zeros((), dtype=torch.int64, device=device),
            }
            self.layers[layer] = stats
            self.num_experts[layer] = num_experts
        elif stats["total_tokens"].device != device:
            # Resumed / merged state is loaded on CPU; follow the inputs.
            stats = {key: value.to(device) for key, value in stats.items()}
            self.layers[layer] = stats
        if self.num_experts[layer] != num_experts:
            raise ValueError(f"HOPE layer {layer}: expert count changed")
        return stats

    @torch.no_grad()
    def update(
        self,
        layer: int,
        expert_ids: torch.Tensor,
        gates: torch.Tensor,
        norms: torch.Tensor,
        num_experts: int,
        valid: torch.Tensor | None = None,
    ) -> None:
        """Accumulate one batch of routed tokens.

        ``expert_ids`` [T, K] long, ``gates`` [T, K] applied routing weights,
        ``norms`` [T, K] L2 norms of the unscaled expert outputs.  ``valid``
        [T] bool optionally drops padded tokens.
        """
        if valid is not None:
            expert_ids, gates, norms = expert_ids[valid], gates[valid], norms[valid]
        device = expert_ids.device
        stats = self._ensure(layer, num_experts, device)
        tokens, top_k = expert_ids.shape
        stats["total_tokens"] += tokens
        if tokens == 0:
            return
        ids = expert_ids.to(torch.long)
        g = gates.to(device=device, dtype=torch.float32).to(torch.float64)
        n = norms.to(device=device, dtype=torch.float32).to(torch.float64)
        gn = g * n
        flat = ids.reshape(-1)
        for key, value in (
            ("gate_sums", g), ("norm_sums", n), ("norm_square_sums", n * n),
            ("gate_norm_sums", gn), ("gate_norm_square_sums", gn * gn),
        ):
            stats[key].scatter_add_(0, flat, value.reshape(-1))

        prod_flat = stats["norm_prod_sums"].view(-1)
        count_flat = stats["coselect_counts"].view(-1)
        for start in range(0, tokens, _PAIR_CHUNK_TOKENS):
            sl = slice(start, start + _PAIR_CHUNK_TOKENS)
            c_ids, c_gn = ids[sl], gn[sl]
            # All ordered slot pairs (i, j), diagonal included.
            idx = (c_ids[:, :, None] * num_experts + c_ids[:, None, :]).reshape(-1)
            weight = (c_gn[:, :, None] * c_gn[:, None, :]).reshape(-1)
            prod_flat.scatter_add_(0, idx, weight)
            count_flat.scatter_add_(0, idx, torch.ones_like(idx))

    def state_dict(self) -> dict[str, Any]:
        return {
            "format": "hope_state_v1",
            "upstream_commit": UPSTREAM_COMMIT,
            "layers": {
                layer: {key: value.detach().cpu() for key, value in stats.items()}
                for layer, stats in self.layers.items()
            },
        }

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        self.layers = {
            int(layer): {key: value.clone() for key, value in stats.items()}
            for layer, stats in payload["layers"].items()
        }
        self.num_experts = {
            layer: int(stats["gate_sums"].shape[0]) for layer, stats in self.layers.items()
        }

    def merge(self, other: "HopeAccumulator") -> None:
        """Exact in-place addition of another accumulator's statistics."""
        for layer, theirs in other.layers.items():
            num_experts = other.num_experts[layer]
            ours = self._ensure(layer, num_experts, theirs["total_tokens"].device)
            for key, value in theirs.items():
                ours[key] += value.to(ours[key].device)


def build_f_matrix(norm_prod_sums, coselect_counts) -> np.ndarray:
    """Port of upstream ``solve.build_f_matrix`` (solve.py:18-30)."""
    unnorm = np.asarray(
        norm_prod_sums.cpu().numpy() if torch.is_tensor(norm_prod_sums) else norm_prod_sums,
        dtype=np.float64,
    )
    counts = np.asarray(
        coselect_counts.cpu().numpy() if torch.is_tensor(coselect_counts) else coselect_counts
    ).astype(np.float64)
    matrix = np.where(counts > 0, unnorm / np.where(counts > 0, counts, 1.0), 0)
    assert np.all(np.isfinite(matrix))
    return matrix


def solve_qp(matrix: np.ndarray, num_prune: int) -> tuple[np.ndarray, dict[str, Any]]:
    """Port of upstream ``solve.solve_qp`` (solve.py:34-72).

    Returns ``(pruned_ids ascending, info)``.
    """
    started = time.perf_counter()
    n = matrix.shape[0]
    assert matrix.shape == (n, n)

    def objective(b):
        return b @ matrix @ b

    def gradient(b):
        return 2 * matrix @ b

    constraints = {"type": "eq", "fun": lambda b: np.sum(b) - num_prune}
    bounds = [(0.0, 1.0)] * n
    b_init = np.full(n, num_prune / n)
    result = scipy.optimize.minimize(
        objective, b_init, jac=gradient, method="SLSQP",
        bounds=bounds, constraints=constraints,
        options={"maxiter": 1000, "ftol": 1e-12},
    )
    b_cont = result.x
    b_bin = np.zeros(n)
    b_bin[np.argsort(-b_cont)[:num_prune]] = 1
    pruned = np.where(b_bin > 0.5)[0]
    info = {
        "success": bool(result.success),
        "nit": int(result.nit),
        "message": str(result.message),
        "obj_cont": float(objective(b_cont)),
        "obj_bin": float(objective(b_bin)),
        "seconds": time.perf_counter() - started,
    }
    return pruned, info


def hope_prune_sets(
    state: "HopeAccumulator | dict[str, Any]", num_prune: int
) -> tuple[dict[int, np.ndarray], dict[int, dict[str, Any]]]:
    """Solve every layer; ``state`` is an accumulator or a loaded hope_state.pt."""
    layers = state.layers if isinstance(state, HopeAccumulator) else state["layers"]
    pruned: dict[int, np.ndarray] = {}
    infos: dict[int, dict[str, Any]] = {}
    for layer in sorted(layers):
        stats = layers[layer]
        matrix = build_f_matrix(stats["norm_prod_sums"], stats["coselect_counts"])
        assert 0 < num_prune < matrix.shape[0]
        pruned[layer], infos[layer] = solve_qp(matrix, num_prune)
    return pruned, infos
