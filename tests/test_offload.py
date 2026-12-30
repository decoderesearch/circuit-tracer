import gc

import pytest
import torch
from transformer_lens import HookedTransformerConfig

from circuit_tracer import ReplacementModel
from circuit_tracer.attribution.attribute_transformerlens import attribute as attribute_tl
from circuit_tracer.attribution.attribute_nnsight import attribute as attribute_nnsight
from circuit_tracer.replacement_model.replacement_model_transformerlens import (
    TransformerLensReplacementModel,
)
from circuit_tracer.replacement_model.replacement_model_nnsight import (
    NNSightReplacementModel,
)
from circuit_tracer.utils import get_default_device
from tests.conftest import has_32gb
from tests.test_attributions_llama import load_dummy_llama_model


@pytest.fixture(autouse=True)
def cleanup_cuda():
    yield
    torch.cuda.empty_cache()
    gc.collect()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_offload_tl():
    s = "The National Digital Analytics Group (ND"
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")
    assert isinstance(model, TransformerLensReplacementModel)

    original_device = model.cfg.device  # type:ignore
    assert isinstance(original_device, torch.device)

    graph_none = attribute_tl(s, model, offload=None)
    graph_cpu = attribute_tl(s, model, offload="cpu")
    assert torch.allclose(
        graph_none.adjacency_matrix, graph_cpu.adjacency_matrix, atol=1e-5, rtol=1e-3
    )

    for param in model.parameters():
        assert param.device.type == original_device.type

    graph_disk = attribute_tl(s, model, offload="disk")
    assert torch.allclose(
        graph_none.adjacency_matrix, graph_disk.adjacency_matrix, atol=1e-5, rtol=1e-3
    )

    for param in model.parameters():
        assert param.device.type == original_device.type


@pytest.mark.parametrize("offload", ["cpu", "disk"])
def test_offload_skip_transcoders_tl(offload):
    # The forward pass needs the skip connections, so they can only be offloaded after it
    cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=8,
        n_ctx=16,
        d_head=4,
        n_heads=2,
        d_mlp=16,
        d_vocab=50257,
        tokenizer_name="gpt2",
        act_fn="silu",
        normalization_type="RMS",
        positional_embedding_type="rotary",
        rotary_dim=4,
        gated_mlp=True,
        final_rms=True,
        device=str(get_default_device()),
    )
    model = load_dummy_llama_model(cfg, k=4)
    assert model.skip_transcoder
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    devices = [param.device for param in model.parameters()]

    graph_none = attribute_tl(s, model, offload=None)
    graph_offload = attribute_tl(s, model, offload=offload)
    assert torch.allclose(
        graph_none.adjacency_matrix, graph_offload.adjacency_matrix, atol=1e-4, rtol=1e-3
    )

    assert [param.device for param in model.parameters()] == devices


@pytest.mark.skipif(not has_32gb, reason="Requires >=32GB VRAM")
def test_offload_nnsight():
    s = "The National Digital Analytics Group (ND"
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", backend="nnsight")
    assert isinstance(model, NNSightReplacementModel)

    original_device = model.device
    assert isinstance(original_device, torch.device)

    graph_none = attribute_nnsight(s, model, offload=None)
    graph_cpu = attribute_nnsight(s, model, offload="cpu")
    assert torch.allclose(
        graph_none.adjacency_matrix, graph_cpu.adjacency_matrix, atol=1e-5, rtol=1e-3
    )

    for param in model.parameters():
        assert param.device.type == original_device.type

    graph_disk = attribute_nnsight(s, model, offload="disk")
    assert torch.allclose(
        graph_none.adjacency_matrix, graph_disk.adjacency_matrix, atol=1e-5, rtol=1e-3
    )

    for param in model.parameters():
        assert param.device.type == original_device.type


@pytest.mark.skipif(not has_32gb, reason="Requires >=32GB VRAM")
def test_offload_nnsight_gemma_3():
    s = "The National Digital Analytics Group (ND"
    model_name = "google/gemma-3-4b-pt"
    transcoder_set = "mwhanna/gemma-scope-2-4b-pt/transcoder_all/width_16k_l0_small_affine"
    model = ReplacementModel.from_pretrained(model_name, transcoder_set, backend="nnsight")
    assert isinstance(model, NNSightReplacementModel)

    original_device = model.device
    assert isinstance(original_device, torch.device)

    attribute_nnsight(s, model, offload="cpu")
    for param in model.parameters():
        assert param.device.type == original_device.type


if __name__ == "__main__":
    torch.manual_seed(42)
    test_offload_tl()
    test_offload_nnsight()
    test_offload_nnsight_gemma_3()
