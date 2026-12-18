"""TopK activation support for cross-layer transcoders."""

import pytest
import torch

from circuit_tracer.transcoder.activation_functions import TopK
from circuit_tracer.transcoder.cross_layer_transcoder import CrossLayerTranscoder, load_clt


def make_clt(activation_function: str, k: int | None, seed: int = 0) -> CrossLayerTranscoder:
    torch.manual_seed(seed)
    clt = CrossLayerTranscoder(
        n_layers=3,
        d_transcoder=16,
        d_model=8,
        activation_function=activation_function,
        k=k,
        lazy_decoder=False,
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    with torch.no_grad():
        clt.W_enc.normal_()
        clt.b_enc.normal_()
        clt.b_dec.normal_()
        assert clt.W_dec is not None
        for weights in clt.W_dec:
            weights.normal_()
    return clt


def expected_topk(features: torch.Tensor, k: int, relu: bool) -> torch.Tensor:
    values, indices = features.topk(k, dim=-1)
    if relu:
        values = values.relu()
    return torch.zeros_like(features).scatter(-1, indices, values)


def test_topk_relu_zeroes_non_positive_values():
    x = torch.tensor([[3.0, -1.0, -2.0, 0.5]])
    torch.testing.assert_close(TopK(3)(x), torch.tensor([[3.0, -1.0, 0.0, 0.5]]))
    torch.testing.assert_close(TopK(3, relu=True)(x), torch.tensor([[3.0, 0.0, 0.0, 0.5]]))


def test_topk_requires_k():
    with pytest.raises(ValueError):
        CrossLayerTranscoder(
            n_layers=1, d_transcoder=4, d_model=2, activation_function="topk", k=None
        )


@pytest.mark.parametrize("activation_function", ["topk", "relu_topk"])
@torch.no_grad()
def test_encode_keeps_top_k_per_layer(activation_function):
    k = 4
    clt = make_clt(activation_function, k)
    x = torch.randn(clt.n_layers, 5, clt.d_model)
    pre = torch.einsum("lbd,lfd->lbf", x, clt.W_enc) + clt.b_enc[:, None]
    relu = activation_function == "relu_topk"

    expected = expected_topk(pre, k, relu)
    torch.testing.assert_close(clt.encode(x), expected)
    for layer in range(clt.n_layers):
        torch.testing.assert_close(clt.encode_layer(x[layer], layer), expected[layer])

    sparse, _ = clt.encode_sparse(x, zero_positions=slice(0, 0))
    torch.testing.assert_close(sparse.to_dense(), expected)
    assert ((sparse.to_dense() != 0).sum(-1) <= k).all()


@pytest.mark.parametrize("activation_function", ["topk", "relu_topk"])
@pytest.mark.parametrize("lazy", [False, True])
@torch.no_grad()
def test_topk_checkpoint_roundtrip(tmp_path, activation_function, lazy):
    clt = make_clt(activation_function, k=4)
    x = torch.randn(clt.n_layers, 5, clt.d_model)
    expected = clt.compute_attribution_components(x)["reconstruction"]
    clt.to_safetensors(str(tmp_path))

    loaded = load_clt(
        str(tmp_path),
        lazy_encoder=lazy,
        lazy_decoder=lazy,
        device=torch.device("cpu"),
        dtype=torch.float32,
        activation=activation_function,
    )
    assert isinstance(loaded.activation_function, TopK)
    assert loaded.activation_function.k == 4
    assert loaded.activation_function.relu == (activation_function == "relu_topk")
    torch.testing.assert_close(loaded.compute_attribution_components(x)["reconstruction"], expected)


@torch.no_grad()
def test_load_clt_infers_topk_and_k_from_weights(tmp_path):
    make_clt("topk", k=4).to_safetensors(str(tmp_path))
    loaded = load_clt(str(tmp_path), device=torch.device("cpu"), dtype=torch.float32)
    assert isinstance(loaded.activation_function, TopK)
    assert loaded.activation_function.k == 4
    assert loaded.activation_function.relu is False

    loaded = load_clt(
        str(tmp_path), device=torch.device("cpu"), dtype=torch.float32, activation="relu_topk", k=2
    )
    assert isinstance(loaded.activation_function, TopK)
    assert loaded.activation_function.k == 2
    assert loaded.activation_function.relu is True


@torch.no_grad()
def test_relu_clt_checkpoint_has_no_k(tmp_path):
    from safetensors import safe_open

    make_clt("relu", k=None).to_safetensors(str(tmp_path))
    with safe_open(str(tmp_path / "W_enc_0.safetensors"), framework="pt") as f:
        assert "k_0" not in f.keys()
    loaded = load_clt(str(tmp_path), device=torch.device("cpu"), dtype=torch.float32)
    assert not isinstance(loaded.activation_function, TopK)
