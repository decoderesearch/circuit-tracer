"""Loading a GemmaScope2 CLT from one checkpoint file per layer."""

import pytest
import torch
from safetensors.torch import save_file

from circuit_tracer.transcoder.cross_layer_transcoder import load_clt, load_gemma_scope_2_clt


def save_checkpoints(tmp_path, n_layers=3, d_sae=5, d_model=4, skip=False):
    """Save random float32 checkpoints; returns their tensors and paths"""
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
        if skip:
            params["affine_skip_connection"] = torch.randn(d_model, d_model)
        paths[i] = str(tmp_path / f"layer_{i}.safetensors")
        save_file(params, paths[i])
        raw.append(params)
    return raw, paths


def test_load_gemma_scope_2_clt_keeps_every_layer(tmp_path):
    n_layers = 3
    raw, paths = save_checkpoints(tmp_path, n_layers)

    clt = load_gemma_scope_2_clt(paths, device=torch.device("cpu"), dtype=torch.float32)

    assert clt.n_layers == n_layers
    assert clt.W_dec is not None
    for i in range(n_layers):
        torch.testing.assert_close(clt.W_enc[i], raw[i]["w_enc"].T)
        # layer i's features write to output layers i..n_layers-1 only
        torch.testing.assert_close(clt.W_dec[i], raw[i]["w_dec"][:, i:, :])
        # and doesn't keep the weights for the layers before i in memory
        assert clt.W_dec[i].untyped_storage().nbytes() == clt.W_dec[i].nbytes


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("skip", [False, True])
def test_gemma_scope_2_clt_to_safetensors_round_trip(tmp_path, dtype, skip):
    _, paths = save_checkpoints(tmp_path, skip=skip)
    clt = load_gemma_scope_2_clt(paths, device=torch.device("cpu"), dtype=dtype)
    assert {param.dtype for param in clt.parameters()} == {dtype}

    clt.to_safetensors(str(tmp_path / "saved"))
    reloaded = load_clt(str(tmp_path / "saved"), device=torch.device("cpu"), dtype=dtype)

    x = torch.randn(3, 6, 4, dtype=dtype)
    torch.testing.assert_close(reloaded(x), clt(x))
