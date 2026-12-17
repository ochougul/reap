import importlib.util
import pathlib

import pytest
import torch
from torch import nn

pytest.importorskip("transformers")
from transformers.integrations.finegrained_fp8 import FP8Embedding

_PATH = pathlib.Path(__file__).resolve().parents[1] / "experiments" / "qwen4_calibrate.py"
_spec = importlib.util.spec_from_file_location("qwen4_calibrate_under_test", _PATH)
qc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(qc)


def _model(embedding):
    ple_embedding = nn.Module()
    ple_embedding.ngram_embedding = embedding
    ple = nn.Module()
    ple.ple_embedding = ple_embedding
    layer = nn.Module()
    layer.ple = ple
    model = nn.Module()
    model.layer = layer
    return model


def _fp8_embedding(scale=0.0002):
    emb = FP8Embedding(64, 8)
    raw = (torch.randn(64, 8, generator=torch.Generator().manual_seed(1)) * 50).to(torch.float8_e4m3fn)
    emb.weight = nn.Parameter(raw, requires_grad=False)
    emb.weight_scale = nn.Parameter(torch.tensor([scale], dtype=torch.bfloat16), requires_grad=False)
    return emb


def test_cpu_forward_applies_fp8_scale():
    emb = _fp8_embedding()
    ids = torch.tensor([[0, 5, 63], [7, 7, 1]])
    qc._keep_ngram_embedding_on_cpu(_model(emb))
    out = emb(ids)
    expected = emb.weight[ids].float() * emb.weight_scale.float()
    assert out.dtype == torch.bfloat16
    torch.testing.assert_close(out.float(), expected, rtol=1e-2, atol=1e-6)
    unscaled = emb.weight[ids].float()
    assert (out.float() - unscaled).abs().max() > 1.0  # old behaviour returned unscaled values


def test_self_check_rejects_unscaled_lookup():
    emb = _fp8_embedding()
    emb.forward = lambda ids: emb.weight[ids].to(torch.bfloat16)  # old buggy behaviour
    with pytest.raises(RuntimeError, match="self-check"):
        qc._check_ngram_embedding(emb)


def test_self_check_rejects_fp8_without_scale():
    emb = nn.Embedding(8, 4)
    emb.weight = nn.Parameter(torch.zeros(8, 4).to(torch.float8_e4m3fn), requires_grad=False)
    with pytest.raises(RuntimeError, match="weight_scale"):
        qc._check_ngram_embedding(emb)


def test_plain_embedding_passes():
    emb = nn.Embedding(16, 4)
    qc._keep_ngram_embedding_on_cpu(_model(emb))
