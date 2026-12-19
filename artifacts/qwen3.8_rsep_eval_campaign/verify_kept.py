"""Verify a pruned checkpoint kept exactly the top-k experts by seap_score (all layers).
Usage: .venv/calib/bin/python verify_kept.py <slug> <method_state_dir_name> <kept>"""
import json, sys, torch
from safetensors import safe_open
slug, method, kept = sys.argv[1], sys.argv[2], int(sys.argv[3])
base = '/home/ubuntu/hf_cache/models--Qwen--Qwen3.8-Flash-Next-FP8/snapshots/236dfdf285828023ca3bcd3f37366c58a3469b13'
camp = '/home/ubuntu/ochougul/reap-normal-seap/artifacts/qwen3.8_rsep_eval_campaign'
ck = f'{camp}/ckpt/{slug}/checkpoint'
st = torch.load(f'{camp}/score_states/{method}/state.pt', weights_only=False)
ib = json.load(open(f'{base}/model.safetensors.index.json'))['weight_map']
ic = json.load(open(f'{ck}/model.safetensors.index.json'))['weight_map']
bad = []
for L in range(48):
    k = f'model.language_model.layers.{L}.mlp.gate.weight'
    with safe_open(f'{base}/{ib[k]}', 'pt') as f: a = f.get_tensor(k)
    with safe_open(f'{ck}/{ic[k]}', 'pt') as f: b = f.get_tensor(k)
    keep = torch.topk(st[L]['seap_score'], kept).indices.sort().values
    if b.shape[0] != kept or not torch.equal(a[keep].float(), b.float()): bad.append(L)
print('KEPT_SET_OK' if not bad else f'KEPT_SET_MISMATCH layers={bad}')
sys.exit(1 if bad else 0)
