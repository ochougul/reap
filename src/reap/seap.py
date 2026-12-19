"""Streaming SEAP (stability + normalized REAP) scoring."""

from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch

from reap.router_stability import _grouped_router_route, _route_once


@dataclass
class SeapObservation:
    original_selected: torch.Tensor
    original_ranks: torch.Tensor
    perturbed_ranks: torch.Tensor


def _rank_map(ranking_values: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return one-based ranks and an eligibility mask for every expert."""
    _, order = torch.topk(
        ranking_values, ranking_values.shape[-1], dim=-1, sorted=True
    )
    ranks = torch.empty_like(order, dtype=torch.long)
    rank_values = torch.arange(1, order.shape[1] + 1, device=order.device).view(1, -1)
    ranks.scatter_(1, order, rank_values.expand_as(order))
    eligible = torch.isfinite(ranking_values)
    return ranks, eligible


def collect_seap_observation(
    router: torch.nn.Module,
    hidden_states: torch.Tensor,
    generator: torch.Generator,
    *,
    delta: float | tuple[float, ...] = (2.0, 4.0),
    variance_multiplier: float = 2.0,
    top_k: int,
) -> SeapObservation:
    """Collect exact full-expert ranks for the original and perturbed routes."""
    hidden_states = hidden_states.reshape(-1, hidden_states.shape[-1])
    original = _route_once(router, hidden_states, top_k, boundary=0)
    if hasattr(router, "e_score_correction_bias") and hasattr(router, "n_group"):
        _, _, original_ranking = _grouped_router_route(router, hidden_states)
    else:
        original_ranking = original[0]
    original_ranks, _ = _rank_map(original_ranking)

    input_var = hidden_states.float().var(dim=-1, unbiased=False, keepdim=True)
    noise = torch.randn(
        hidden_states.shape,
        device=hidden_states.device,
        dtype=torch.float32,
        generator=generator,
    ) * torch.sqrt(input_var.clamp_min(torch.finfo(torch.float32).eps) * variance_multiplier)
    perturbed_hidden = hidden_states + noise.to(hidden_states.dtype)
    perturbed = _route_once(router, perturbed_hidden, top_k, boundary=0)
    if hasattr(router, "e_score_correction_bias") and hasattr(router, "n_group"):
        _, _, perturbed_ranking = _grouped_router_route(router, perturbed_hidden)
    else:
        perturbed_ranking = perturbed[0]
    perturbed_ranks, perturbed_eligible = _rank_map(perturbed_ranking)

    selected = original[4]
    selected_perturbed_ranks = perturbed_ranks.gather(1, selected)
    selected_eligible = perturbed_eligible.gather(1, selected)
    selected_perturbed_ranks = selected_perturbed_ranks.masked_fill(
        ~selected_eligible, ranking_values_num_experts(router)
    )
    return SeapObservation(
        original_selected=selected,
        original_ranks=original_ranks.gather(1, selected),
        perturbed_ranks=selected_perturbed_ranks,
    )


def ranking_values_num_experts(router: torch.nn.Module) -> int:
    value = getattr(router, "n_routed_experts", None)
    if value is None:
        value = getattr(router, "num_experts", router.weight.shape[0])
    return int(value) + 1


class SeapCollector:
    """CPU-resident streaming stability accumulators."""

    def __init__(self, output_dir: str | pathlib.Path, *, deltas=(2.0, 4.0), seed=42):
        self.output_dir = pathlib.Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.deltas = tuple(float(value) for value in deltas)
        self.seed = seed
        self.generator_by_device: dict[str, torch.Generator] = {}
        self.stability_sum: dict[int, torch.Tensor] = {}
        self.original_selected_count: dict[int, torch.Tensor] = {}

    def _ensure(self, layer: int, num_experts: int) -> None:
        if layer not in self.stability_sum:
            self.stability_sum[layer] = torch.zeros(
                (len(self.deltas), num_experts), dtype=torch.float64
            )
            self.original_selected_count[layer] = torch.zeros(
                num_experts, dtype=torch.long
            )

    def generator(self, device: torch.device, layer: int) -> torch.Generator:
        key = str(device)
        if key not in self.generator_by_device:
            self.generator_by_device[key] = torch.Generator(device=device).manual_seed(
                self.seed + layer
            )
        return self.generator_by_device[key]

    def observe(self, layer: int, observation: SeapObservation, num_experts: int) -> None:
        selected = observation.original_selected.detach().cpu()
        original = observation.original_ranks.detach().cpu()
        perturbed = observation.perturbed_ranks.detach().cpu()
        self._ensure(layer, num_experts)
        if selected.numel() and selected.max() >= num_experts:
            raise ValueError("SEAP observation contains an invalid expert id")
        self.original_selected_count[layer] += torch.bincount(
            selected.reshape(-1), minlength=num_experts
        )
        displacement = (perturbed - original).abs().double()
        for index, delta in enumerate(self.deltas):
            contribution = torch.exp(-torch.clamp(displacement - delta, min=0))
            self.stability_sum[layer][index].index_add_(
                0, selected.reshape(-1), contribution.reshape(-1)
            )

    def add_scores_to_state(
        self,
        state: dict[int, dict[str, Any]],
        *,
        delta: float = 2.0,
        lambda_: float = 0.5,
    ) -> dict[int, dict[str, Any]]:
        for layer, sums in self.stability_sum.items():
            counts = self.original_selected_count[layer].double()
            stability = torch.where(
                counts > 0,
                sums / counts.unsqueeze(0),
                torch.zeros_like(sums),
            ).float()
            reap = state[layer]["reap"]
            if not isinstance(reap, torch.Tensor):
                reap = reap.mean
            reap = reap.float().cpu()
            normalized = reap / reap.max() if reap.numel() and reap.max() > 0 else torch.zeros_like(reap)
            delta_index = min(range(len(self.deltas)), key=lambda i: abs(self.deltas[i] - delta))
            state[layer]["stability_score"] = stability[delta_index]
            for index, stored_delta in enumerate(self.deltas):
                state[layer][f"stability_score_delta_{stored_delta:g}"] = stability[index]
            state[layer]["stability_scores"] = stability
            state[layer]["reap_score"] = reap
            state[layer]["normalized_reap"] = normalized
            state[layer]["seap_score"] = (
                lambda_ * normalized + (1.0 - lambda_) * stability[delta_index]
            )
        return state

    def save(
        self,
        state: dict[int, dict[str, Any]],
        metadata: dict[str, Any] | None = None,
        *,
        delta: float = 2.0,
        lambda_: float = 0.5,
    ) -> None:
        state = self.add_scores_to_state(state, delta=delta, lambda_=lambda_)
        torch.save(state, self.output_dir / "seap_state.pt")
        arrays = {
            f"layer_{layer}_stability": values.numpy()
            for layer, values in self.stability_sum.items()
        }
        np.savez_compressed(self.output_dir / "seap_accumulators.npz", **arrays)
        payload = {"deltas": list(self.deltas), "seed": self.seed, **(metadata or {})}
        (self.output_dir / "metadata.json").write_text(json.dumps(payload, indent=2) + "\n")


DISPLACEMENT_HIST_BINS = 64


class RankDisplacementCollector:
    """Streaming rank-displacement stability (``seap_score.md``) accumulators.

    For every originally selected expert ``i`` of every valid token and for
    every perturbation strength ``m``::

        x = |perturbed_rank - original_rank|          (exact, 1-based, all experts)
        stability_sum[m, d, i] += exp(-max(0, x - delta_d))
        original_selected_count[i] += 1

    The original rank of the ``j``-th selected expert is ``j + 1`` because the
    router's ``topk`` returns its selections sorted.  Perturbed ranks come from
    :func:`reap.router_stability.rank_of_selected` and use the same noise that the
    selection-loss collector sees.  A per-expert histogram of ``x`` (clipped at
    ``DISPLACEMENT_HIST_BINS``) is also kept so any other delta can be derived
    offline: ``sum_x hist[m, i, x] * exp(-max(0, x - delta))``.

    Accumulators live on the device of the layer's tensors (no per-call host
    sync); ``state_dict`` moves them to CPU for checkpoints.
    """

    def __init__(self, variance_multipliers, deltas=(1.0, 2.0, 4.0)):
        self.variance_multipliers = tuple(float(v) for v in variance_multipliers)
        self.deltas = tuple(float(d) for d in deltas)
        self.stability_sum: dict[int, torch.Tensor] = {}
        self.original_selected_count: dict[int, torch.Tensor] = {}
        self.displacement_hist: dict[int, torch.Tensor] = {}
        # [M, N]: tokens where the originally selected expert is still inside the
        # perturbed top-k (perturbed rank <= k).  Equals original_selected_count
        # minus the selection-loss collector's selection_lost_count, which makes
        # the two collectors cross-checkable.
        self.topk_retained_count: dict[int, torch.Tensor] = {}

    def _ensure(self, layer: int, num_experts: int, device) -> None:
        if layer in self.stability_sum:
            if self.stability_sum[layer].device != torch.device(device):
                # Resumed accumulators are loaded on CPU; move to the layer's device.
                for store in (
                    self.stability_sum, self.original_selected_count,
                    self.displacement_hist, self.topk_retained_count,
                ):
                    store[layer] = store[layer].to(device)
            return
        shape = (len(self.variance_multipliers), len(self.deltas), num_experts)
        self.stability_sum[layer] = torch.zeros(shape, dtype=torch.float64, device=device)
        self.original_selected_count[layer] = torch.zeros(
            num_experts, dtype=torch.long, device=device
        )
        self.displacement_hist[layer] = torch.zeros(
            (len(self.variance_multipliers), num_experts, DISPLACEMENT_HIST_BINS + 1),
            dtype=torch.long,
            device=device,
        )
        self.topk_retained_count[layer] = torch.zeros(
            (len(self.variance_multipliers), num_experts), dtype=torch.long, device=device
        )

    def observe(
        self,
        layer: int,
        original_selected: torch.Tensor,
        perturbed_ranks: torch.Tensor,
        num_experts: int,
    ) -> None:
        """``original_selected`` [T, k]; ``perturbed_ranks`` [M, T, k]."""
        if perturbed_ranks.shape[0] != len(self.variance_multipliers):
            raise ValueError("perturbed_ranks has the wrong number of conditions")
        device = original_selected.device
        self._ensure(layer, num_experts, device)
        top_k = original_selected.shape[-1]
        original_ranks = torch.arange(1, top_k + 1, device=device).view(1, 1, top_k)
        displacement = (perturbed_ranks - original_ranks).abs()  # [M, T, k]
        deltas = torch.tensor(self.deltas, dtype=torch.float64, device=device)
        contribution = torch.exp(
            -torch.clamp(
                displacement.double().unsqueeze(1) - deltas.view(1, -1, 1, 1), min=0
            )
        )  # [M, D, T, k]
        flat = original_selected.reshape(-1)
        m, d = contribution.shape[:2]
        self.stability_sum[layer].index_add_(2, flat, contribution.reshape(m, d, -1))
        self.original_selected_count[layer] += torch.bincount(flat, minlength=num_experts)
        retained = (perturbed_ranks <= top_k).long()
        self.topk_retained_count[layer].index_add_(1, flat, retained.reshape(m, -1))
        bins = DISPLACEMENT_HIST_BINS + 1
        keys = flat.unsqueeze(0) * bins + displacement.reshape(m, -1).clamp(
            max=DISPLACEMENT_HIST_BINS
        )
        for index in range(m):
            self.displacement_hist[layer][index] += torch.bincount(
                keys[index], minlength=num_experts * bins
            ).view(num_experts, bins)

    def state_dict(self) -> dict[str, Any]:
        return {
            "variance_multipliers": list(self.variance_multipliers),
            "deltas": list(self.deltas),
            "stability_sum": {k: v.cpu() for k, v in self.stability_sum.items()},
            "original_selected_count": {
                k: v.cpu() for k, v in self.original_selected_count.items()
            },
            "displacement_hist": {k: v.cpu() for k, v in self.displacement_hist.items()},
            "topk_retained_count": {
                k: v.cpu() for k, v in self.topk_retained_count.items()
            },
        }

    def load_state_dict(self, payload: dict[str, Any], device="cpu") -> None:
        if tuple(payload["variance_multipliers"]) != self.variance_multipliers or tuple(
            payload["deltas"]
        ) != self.deltas:
            raise ValueError("Rank-displacement checkpoint settings do not match this run")
        self.stability_sum = {k: v.to(device) for k, v in payload["stability_sum"].items()}
        self.original_selected_count = {
            k: v.to(device) for k, v in payload["original_selected_count"].items()
        }
        self.displacement_hist = {
            k: v.to(device) for k, v in payload["displacement_hist"].items()
        }
        self.topk_retained_count = {
            k: v.to(device) for k, v in payload["topk_retained_count"].items()
        }
