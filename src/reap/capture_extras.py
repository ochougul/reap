"""Extra single-pass calibration statistics (merging baselines, router shape, per-example).

Everything here is accumulated on the device that runs the layer, from tensors
the REAP update already computed (expert-output rows, gate weights, softmax
probabilities), so it adds no router or expert recomputation.  No per-token
data is stored.

Per MoE layer (``N`` experts, hidden size ``H``):

* ``output_sum[N, H]``           sum over routed rows of expert output ``E_i(x)``
* ``weighted_output_sum[N, H]``  sum of ``g_i(x) * E_i(x)`` with REAP's gate weight
* ``router_prob_sum[N]``         sum over valid tokens of softmax(router logits)
* ``router_logit_sum[N]``        sum over valid tokens of raw router logits
* ``router_entropy_sum``         sum of per-token router entropy (nats)
* ``router_topk_mass_sum``       sum of per-token softmax mass inside the top-k
* ``router_token_count``         valid tokens (denominator for the three above)
* ``ean_sq_sum[N]``              sum ``||E_i||^2``      (variance of EAN)
* ``reap_sq_sum[N]``             sum ``(g_i ||E_i||)^2`` (variance of REAP)

Per example (rows indexed by the example's index in the prepared data file):

* ``per_example.tokens[E]``              valid tokens
* ``per_example.count[layer][E, N]``     routed-token count (uint16, <= 16384)
* ``per_example.reap_numerator[layer]``  sum ``g_i ||E_i||``   (float32)
* ``per_example.ean_numerator[layer]``   sum ``||E_i||``       (float32)

so REAP / EAN / frequency of any subset of examples (bootstrap, split-half,
convergence-vs-size, domain splits once labels are joined by example index)
are exact sums of rows.
"""

from __future__ import annotations

from typing import Any

import torch

SEGMENT_CHUNK_ROWS = 131072


def segment_sum_rows(
    rows: torch.Tensor,
    sorted_ids: torch.Tensor,
    num_experts: int,
    weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Per-expert sums of ``rows`` (``sorted_ids`` ascending), float32 chunks."""
    plain = torch.zeros(num_experts, rows.shape[-1], dtype=torch.float32, device=rows.device)
    weighted = None if weights is None else torch.zeros_like(plain)
    for start in range(0, rows.shape[0], SEGMENT_CHUNK_ROWS):
        chunk = rows[start : start + SEGMENT_CHUNK_ROWS].float()
        lengths = torch.bincount(
            sorted_ids[start : start + SEGMENT_CHUNK_ROWS], minlength=num_experts
        )
        plain += torch.segment_reduce(chunk, "sum", lengths=lengths, axis=0)
        if weighted is not None:
            weighted += torch.segment_reduce(
                chunk * weights[start : start + SEGMENT_CHUNK_ROWS, None].float(),
                "sum",
                lengths=lengths,
                axis=0,
            )
    return plain, weighted


def compact_valid_routes(
    valid: torch.Tensor,
    expert_ids: torch.Tensor,
    perm: torch.Tensor,
    num_top_k: int,
    num_experts: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Drop padded tokens from the dispatcher's expert-sorted routed rows.

    ``valid`` [tokens incl. padding] is the attention mask; ``expert_ids`` /
    ``perm`` are the expert-sorted flat (token, slot) pairs.  Returns
    ``(keep, token_indices, valid_token_ids, original_token)`` where ``keep``
    selects routed rows of valid tokens and ``token_indices`` are the compact
    (valid-only) token indices of the kept rows.
    """
    original_token = perm.reshape(-1) // num_top_k
    keep = valid[original_token] & (expert_ids.reshape(-1) < num_experts)
    valid_token_ids = torch.nonzero(valid, as_tuple=False).reshape(-1)
    compact = torch.full((valid.numel(),), -1, device=valid.device, dtype=torch.long)
    compact[valid_token_ids] = torch.arange(valid_token_ids.numel(), device=valid.device)
    return keep, compact[original_token[keep]], valid_token_ids, original_token


class CaptureExtras:
    def __init__(
        self,
        num_examples: int,
        *,
        merge_outputs: bool = True,
        per_example: bool = True,
    ) -> None:
        self.num_examples = num_examples
        self.merge_outputs = merge_outputs
        self.per_example = per_example
        self.layers: dict[int, dict[str, torch.Tensor]] = {}
        self.example_tokens = torch.zeros(num_examples, dtype=torch.long)
        self.example_count: dict[int, torch.Tensor] = {}
        self.example_reap_numerator: dict[int, torch.Tensor] = {}
        self.example_ean_numerator: dict[int, torch.Tensor] = {}

    def _ensure(self, layer: int, num_experts: int, hidden: int, device) -> dict:
        if layer in self.layers:
            stats = self.layers[layer]
            if stats["router_prob_sum"].device != torch.device(device):
                # Resumed state is loaded on CPU; move it to the layer's device.
                for store in (
                    self.layers, self.example_count, self.example_reap_numerator,
                    self.example_ean_numerator,
                ):
                    if layer in store:
                        value = store[layer]
                        store[layer] = (
                            {k: v.to(device) for k, v in value.items()}
                            if isinstance(value, dict) else value.to(device)
                        )
            return self.layers[layer]
        f64 = dict(dtype=torch.float64, device=device)
        stats = {
            "router_prob_sum": torch.zeros(num_experts, **f64),
            "router_logit_sum": torch.zeros(num_experts, **f64),
            "router_entropy_sum": torch.zeros((), **f64),
            "router_topk_mass_sum": torch.zeros((), **f64),
            "router_token_count": torch.zeros((), dtype=torch.long, device=device),
            "ean_sq_sum": torch.zeros(num_experts, **f64),
            "reap_sq_sum": torch.zeros(num_experts, **f64),
        }
        if self.merge_outputs:
            stats["output_sum"] = torch.zeros(num_experts, hidden, dtype=torch.float32, device=device)
            stats["weighted_output_sum"] = torch.zeros_like(stats["output_sum"])
        self.layers[layer] = stats
        if self.per_example:
            shape = (self.num_examples, num_experts)
            self.example_count[layer] = torch.zeros(shape, dtype=torch.int32, device=device)
            self.example_reap_numerator[layer] = torch.zeros(shape, dtype=torch.float32, device=device)
            self.example_ean_numerator[layer] = torch.zeros(shape, dtype=torch.float32, device=device)
        return stats

    def observe(
        self,
        layer: int,
        *,
        expert_ids: torch.Tensor,
        expert_outputs: torch.Tensor,
        token_indices: torch.Tensor,
        norms: torch.Tensor,
        weights: torch.Tensor,
        probs: torch.Tensor,
        router_logits: torch.Tensor,
        selected_experts: torch.Tensor,
        num_experts: int,
        example_ids: torch.Tensor | None = None,
        token_rows: torch.Tensor | None = None,
    ) -> None:
        """Called from the REAP update with its own norms / weights / probs.

        ``token_indices`` are compact (valid-token) indices; ``probs`` and
        ``router_logits`` are [valid_tokens, N]; ``example_ids`` [rows] and
        ``token_rows`` [valid_tokens] map valid tokens to micro-batch rows.
        """
        device = expert_outputs.device
        stats = self._ensure(layer, num_experts, expert_outputs.shape[-1], device)

        logits = router_logits.float()
        stats["router_prob_sum"] += probs.sum(0, dtype=torch.float64)
        stats["router_logit_sum"] += logits.sum(0, dtype=torch.float64)
        stats["router_entropy_sum"] += (
            -(probs * torch.log(probs.clamp_min(1e-30))).sum(-1).sum(dtype=torch.float64)
        )
        stats["router_topk_mass_sum"] += probs.gather(1, selected_experts).sum(dtype=torch.float64)
        stats["router_token_count"] += probs.shape[0]

        norms64 = norms.double()
        weighted_norms = norms * weights
        stats["ean_sq_sum"].scatter_add_(0, expert_ids, norms64.square())
        stats["reap_sq_sum"].scatter_add_(0, expert_ids, weighted_norms.double().square())

        if self.merge_outputs:
            plain, weighted = segment_sum_rows(expert_outputs, expert_ids, num_experts, weights)
            stats["output_sum"] += plain
            stats["weighted_output_sum"] += weighted

        if self.per_example and example_ids is not None:
            rows = token_rows[token_indices]
            batch_rows = example_ids.numel()
            keys = rows * num_experts + expert_ids
            size = batch_rows * num_experts
            count = torch.bincount(keys, minlength=size).view(batch_rows, num_experts)
            reap_num = torch.zeros(size, dtype=torch.float32, device=device).scatter_add_(
                0, keys, weighted_norms.float()
            ).view(batch_rows, num_experts)
            ean_num = torch.zeros(size, dtype=torch.float32, device=device).scatter_add_(
                0, keys, norms.float()
            ).view(batch_rows, num_experts)
            ids = example_ids.to(device)
            self.example_count[layer][ids] += count.to(torch.int32)
            self.example_reap_numerator[layer][ids] += reap_num
            self.example_ean_numerator[layer][ids] += ean_num

    def state_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "layers": {
                layer: {k: v.cpu() for k, v in stats.items()}
                for layer, stats in self.layers.items()
            },
            "num_examples": self.num_examples,
            "merge_outputs": self.merge_outputs,
            "per_example_enabled": self.per_example,
        }
        if self.per_example:
            payload["per_example"] = {
                "tokens": self.example_tokens.clone(),
                "count": {
                    layer: value.cpu().to(torch.int64).numpy().astype("uint16")
                    for layer, value in self.example_count.items()
                },
                "reap_numerator": {k: v.cpu() for k, v in self.example_reap_numerator.items()},
                "ean_numerator": {k: v.cpu() for k, v in self.example_ean_numerator.items()},
            }
        return payload

    def load_state_dict(self, payload: dict[str, Any]) -> None:
        if payload["num_examples"] != self.num_examples or payload["merge_outputs"] != self.merge_outputs \
                or payload["per_example_enabled"] != self.per_example:
            raise ValueError("Capture-extras checkpoint settings do not match this run")
        self.layers = {k: dict(v) for k, v in payload["layers"].items()}
        if self.per_example:
            per = payload["per_example"]
            self.example_tokens = per["tokens"].clone()
            self.example_count = {
                k: torch.from_numpy(v.astype("int32")) for k, v in per["count"].items()
            }
            self.example_reap_numerator = dict(per["reap_numerator"])
            self.example_ean_numerator = dict(per["ean_numerator"])
