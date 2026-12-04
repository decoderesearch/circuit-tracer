"""Loaders must not build their placeholder modules on the default device.

The loaders construct a placeholder transcoder and then `load_state_dict(..., assign=True)`.
If the placeholder lands on the default device (e.g. MPS) instead of `meta`, loading to an
explicit device can fail there, e.g. MPS cannot hold float64.
"""

import numpy as np
import pytest
import torch
from safetensors.torch import save_file

import circuit_tracer.transcoder.cross_layer_transcoder as clt_module
import circuit_tracer.transcoder.single_layer_transcoder as slt_module
from circuit_tracer.transcoder.cross_layer_transcoder import CrossLayerTranscoder, load_clt
from circuit_tracer.transcoder.single_layer_transcoder import (
    load_gemma_scope_2_transcoder,
    load_gemma_scope_transcoder,
    load_transcoder,
)

D_MODEL, D_SAE = 4, 6
CPU = torch.device("cpu")


@pytest.fixture(autouse=True)
def forbid_default_device(monkeypatch):
    def fail():
        raise AssertionError("loader used the default device despite an explicit device")

    monkeypatch.setattr(clt_module, "get_default_device", fail)
    monkeypatch.setattr(slt_module, "get_default_device", fail)


def assert_all_on(module, device, dtype):
    for name, param in module.named_parameters():
        assert param.device == device, name
        assert param.dtype == dtype, name


@pytest.mark.parametrize("lazy", [False, True])
def test_load_clt(tmp_path, lazy):
    CrossLayerTranscoder(
        n_layers=2,
        d_transcoder=D_SAE,
        d_model=D_MODEL,
        activation_function="jump_relu",
        lazy_decoder=False,
        device=CPU,
        dtype=torch.float32,
    ).to_safetensors(str(tmp_path))

    clt = load_clt(
        str(tmp_path), lazy_encoder=lazy, lazy_decoder=lazy, device=CPU, dtype=torch.float64
    )

    assert_all_on(clt, CPU, torch.float64)


@pytest.mark.parametrize("lazy", [False, True])
def test_load_transcoder(tmp_path, lazy):
    path = str(tmp_path / "layer_0.safetensors")
    save_file(
        {
            "W_enc": torch.randn(D_SAE, D_MODEL),
            "W_dec": torch.randn(D_SAE, D_MODEL),
            "b_enc": torch.randn(D_SAE),
            "b_dec": torch.randn(D_MODEL),
        },
        path,
    )

    transcoder = load_transcoder(
        path, layer=0, device=CPU, dtype=torch.float64, lazy_encoder=lazy, lazy_decoder=lazy
    )

    assert_all_on(transcoder, CPU, torch.float64)


def test_load_gemma_scope_transcoder(tmp_path):
    path = str(tmp_path / "params.npz")
    np.savez(
        path,
        W_enc=np.random.randn(D_MODEL, D_SAE),
        W_dec=np.random.randn(D_SAE, D_MODEL),
        b_enc=np.random.randn(D_SAE),
        b_dec=np.random.randn(D_MODEL),
        threshold=np.random.rand(D_SAE),
    )

    transcoder = load_gemma_scope_transcoder(path, layer=0, device=CPU, dtype=torch.float64)

    assert_all_on(transcoder, CPU, torch.float64)


def test_load_gemma_scope_2_transcoder(tmp_path):
    path = str(tmp_path / "params.safetensors")
    save_file(
        {
            "w_enc": torch.randn(D_MODEL, D_SAE),
            "w_dec": torch.randn(D_SAE, D_MODEL),
            "b_enc": torch.randn(D_SAE),
            "b_dec": torch.randn(D_MODEL),
            "threshold": torch.rand(D_SAE),
        },
        path,
    )

    transcoder = load_gemma_scope_2_transcoder(path, layer=0, device=CPU, dtype=torch.float64)

    assert_all_on(transcoder, CPU, torch.float64)
