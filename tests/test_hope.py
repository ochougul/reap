"""CPU tests for src/reap/hope.py (accumulator, merge, solver parity with upstream)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types

import numpy as np
import pytest
import torch

from reap.hope import HopeAccumulator, build_f_matrix, hope_prune_sets, solve_qp

UPSTREAM = pathlib.Path(__file__).resolve().parents[1] / "third-party" / "hope_upstream" / "hope" / "solve.py"


def _random_batch(generator, tokens, experts, top_k):
    ids = torch.stack([torch.randperm(experts, generator=generator)[:top_k] for _ in range(tokens)])
    gates = torch.rand(tokens, top_k, generator=generator)
    gates = gates / gates.sum(-1, keepdim=True)
    norms = torch.rand(tokens, top_k, generator=generator) * 5 + 0.1
    return ids, gates, norms


def _brute_force(ids, gates, norms, valid, experts):
    prod = np.zeros((experts, experts))
    count = np.zeros((experts, experts), dtype=np.int64)
    gate_norm = np.zeros(experts)
    for t in range(ids.shape[0]):
        if not valid[t]:
            continue
        for a in range(ids.shape[1]):
            ea = int(ids[t, a])
            ga, na = float(gates[t, a]), float(norms[t, a])
            gate_norm[ea] += ga * na
            for b in range(ids.shape[1]):
                eb = int(ids[t, b])
                prod[ea, eb] += ga * na * float(gates[t, b]) * float(norms[t, b])
                count[ea, eb] += 1
    return prod, count, gate_norm


def test_accumulator_matches_brute_force_with_padding():
    g = torch.Generator().manual_seed(0)
    E, K, T = 16, 4, 200
    ids, gates, norms = _random_batch(g, T, E, K)
    valid = torch.rand(T, generator=g) > 0.25
    acc = HopeAccumulator()
    acc.update(3, ids, gates, norms, E, valid=valid)
    prod, count, gate_norm = _brute_force(ids.numpy(), gates.numpy().astype(np.float64),
                                          norms.numpy().astype(np.float64), valid.numpy(), E)
    stats = acc.layers[3]
    np.testing.assert_allclose(stats["norm_prod_sums"].numpy(), prod, rtol=1e-12)
    np.testing.assert_array_equal(stats["coselect_counts"].numpy(), count)
    np.testing.assert_allclose(stats["gate_norm_sums"].numpy(), gate_norm, rtol=1e-12)
    assert int(stats["total_tokens"]) == int(valid.sum())
    assert int(np.trace(count)) == int(valid.sum()) * K
    assert stats["norm_prod_sums"].dtype == torch.float64 and stats["coselect_counts"].dtype == torch.int64


def test_merge_equals_joint_accumulation_and_roundtrip():
    g = torch.Generator().manual_seed(1)
    E, K = 16, 4
    a, b = _random_batch(g, 120, E, K), _random_batch(g, 80, E, K)
    joint = HopeAccumulator()
    for part in (a, b):
        joint.update(0, *part, E)
    left, right = HopeAccumulator(), HopeAccumulator()
    left.update(0, *a, E)
    right.update(0, *b, E)
    restored = HopeAccumulator()
    restored.load_state_dict(left.state_dict())
    restored.merge(right)
    for key, value in joint.layers[0].items():
        got = restored.layers[0][key]
        if got.is_floating_point():  # float64 sums differ only by addition order
            assert torch.allclose(got, value, rtol=1e-13, atol=0), key
        else:
            assert torch.equal(got, value), key


def _load_upstream_solve():
    saved = {name: sys.modules.get(name) for name in ("h5py", "click")}
    for name in saved:
        if saved[name] is None:
            sys.modules[name] = types.ModuleType(name)
    try:
        spec = importlib.util.spec_from_file_location("hope_upstream_solve", UPSTREAM)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    finally:
        for name, previous in saved.items():
            if previous is None:
                sys.modules.pop(name, None)
    return module


@pytest.mark.parametrize("E,num_prune,seed", [(32, 8, 0), (32, 16, 1), (128, 32, 2), (128, 64, 3)])
def test_solve_qp_matches_upstream(E, num_prune, seed):
    upstream = _load_upstream_solve()
    rng = np.random.default_rng(seed)
    A = rng.random((E, E))
    F = A @ A.T / E
    b_bin, _, obj_bin, obj_cont = upstream.solve_qp(F, num_prune)
    expected = np.where(b_bin > 0.5)[0]
    pruned, info = solve_qp(F, num_prune)
    np.testing.assert_array_equal(pruned, expected)
    assert info["obj_bin"] == pytest.approx(obj_bin) and info["obj_cont"] == pytest.approx(obj_cont)
    assert len(pruned) == num_prune


def test_build_f_matrix_matches_upstream_formula():
    prod = torch.tensor([[2.0, 1.0], [1.0, 0.0]], dtype=torch.float64)
    count = torch.tensor([[2, 1], [1, 0]])
    np.testing.assert_array_equal(build_f_matrix(prod, count), [[1.0, 1.0], [1.0, 0.0]])


def test_diagonal_only_f_prunes_smallest_diagonal():
    E, num_prune = 32, 8
    diag = np.random.default_rng(5).random(E) + 0.1
    pruned, _ = solve_qp(np.diag(diag), num_prune)
    np.testing.assert_array_equal(np.sort(pruned), np.sort(np.argsort(diag)[:num_prune]))


def test_hope_prune_sets_over_layers():
    g = torch.Generator().manual_seed(2)
    acc = HopeAccumulator()
    for layer in range(2):
        acc.update(layer, *_random_batch(g, 300, 16, 4), 16)
    pruned, infos = hope_prune_sets(acc, 4)
    assert set(pruned) == {0, 1} and all(len(v) == 4 and len(set(v)) == 4 for v in pruned.values())
    assert all("obj_bin" in i and "success" in i for i in infos.values())
