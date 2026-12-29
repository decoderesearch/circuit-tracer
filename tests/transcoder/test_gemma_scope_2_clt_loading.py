"""Loading a GemmaScope2 CLT from one checkpoint file per layer."""

import torch
from safetensors.torch import save_file

from circuit_tracer.transcoder.cross_layer_transcoder import load_gemma_scope_2_clt


def test_load_gemma_scope_2_clt_keeps_every_layer(tmp_path):
    n_layers, d_sae, d_model = 3, 5, 4
    torch.manual_seed(0)
    raw, paths = [], {}
    for i in range(n_layers):
        params = {
            "w_enc": torch.randn(d_model, d_sae),
            "b_enc": torch.randn(d_sae),
            "b_dec": torch.randn(d_model),
            "threshold": torch.rand(d_sae),
            "w_dec": torch.randn(d_sae, n_layers, d_model),
        }
        paths[i] = str(tmp_path / f"layer_{i}.safetensors")
        save_file(params, paths[i])
        raw.append(params)

    clt = load_gemma_scope_2_clt(paths, device=torch.device("cpu"), dtype=torch.float32)

    assert clt.n_layers == n_layers
    assert clt.W_dec is not None
    for i in range(n_layers):
        torch.testing.assert_close(clt.W_enc[i], raw[i]["w_enc"].T)
        # layer i's features write to output layers i..n_layers-1 only
        torch.testing.assert_close(clt.W_dec[i], raw[i]["w_dec"][:, i:, :])
