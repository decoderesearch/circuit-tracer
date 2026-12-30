import gc
from copy import deepcopy
from typing import Any

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_lens import HookedTransformerConfig
from transformer_lens.pretrained.weight_conversions.qwen3 import convert_qwen3_weights
from transformers import LlamaConfig, Qwen3Config

from circuit_tracer import ReplacementModel, attribute
from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet
from circuit_tracer.transcoder.activation_functions import TopK
from circuit_tracer.utils import get_default_device
from tests.test_attributions_llama import load_dummy_llama_model as load_dummy_llama_model_tl
from tests.test_attributions_llama_nnsight import (
    load_dummy_llama_model as load_dummy_llama_model_nnsight,
)


@pytest.fixture(autouse=True)
def cleanup_cuda():
    yield
    torch.cuda.empty_cache()
    gc.collect()


def load_small_nnsight_model():
    cfg = LlamaConfig(
        num_hidden_layers=2,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=50257,
        architectures=["LlamaForCausalLM"],
        eos_token_id=None,
    )
    cfg._name_or_path = "gpt2"  # any ungated tokenizer
    return load_dummy_llama_model_nnsight(cfg, k=4)  # type: ignore


def test_open_ended_generation_from_layer_0_nnsight():
    model = load_small_nnsight_model()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    interventions = [(0, slice(2, None), 1, 5.0), (1, slice(2, None), 3, 5.0)]

    _, logits, activations = model.feature_intervention_generate(
        s, interventions, do_sample=False, max_new_tokens=3
    )
    assert logits.shape == (3, 50257)
    assert activations is not None

    # The first generated token sees the same intervention as a single forward pass
    expected_logits, _ = model.feature_intervention(s, interventions)
    assert torch.allclose(logits[0], expected_logits[0, -1], atol=1e-4, rtol=1e-4)


def test_constrained_layers_without_interventions_nnsight():
    model = load_small_nnsight_model()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    expected_logits, expected_activations = model.get_activations(s)

    logits, activations = model.feature_intervention(s, [], constrained_layers=range(2))
    assert torch.allclose(logits, expected_logits)
    assert activations is not None
    assert torch.allclose(activations, expected_activations)

    _, generated_logits, _ = model.feature_intervention_generate(
        s, [], constrained_layers=range(2), do_sample=False, max_new_tokens=2
    )
    assert torch.allclose(generated_logits[0], expected_logits[0, -1], atol=1e-4, rtol=1e-4)


def load_small_tl_model():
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
    return load_dummy_llama_model_tl(cfg, k=4)


def test_tensor_layer_without_activations_tl():
    model = load_small_tl_model()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token

    expected_logits, _ = model.feature_intervention(s, [(1, 2, 3, 5.0)], return_activations=False)
    logits, _ = model.feature_intervention(
        s, [(torch.tensor(1), 2, 3, 5.0)], return_activations=False
    )
    assert torch.allclose(logits, expected_logits)


def test_generation_from_1d_tokens_tl():
    model = load_small_tl_model()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    interventions = [(0, slice(2, None), 1, 5.0)]

    text, logits, _ = model.feature_intervention_generate(
        s, interventions, do_sample=False, max_new_tokens=3, verbose=False
    )
    assert isinstance(text, str)
    assert logits.shape == (3, 50257)

    expected_logits, _ = model.feature_intervention(s, interventions)
    assert torch.allclose(logits[0], expected_logits[0, -1], atol=1e-4, rtol=1e-4)


def test_failed_generation_removes_hooks_tl():
    model = load_small_tl_model()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    clean_logits = model(s)

    with pytest.raises(AssertionError, match="return_type"):
        model.feature_intervention_generate(
            s, [(0, slice(2, None), 1, 5.0)], return_type="invalid", verbose=False
        )
    assert torch.allclose(model(s), clean_logits)


def test_generated_text_has_no_special_tokens_nnsight():
    model = load_small_nnsight_model()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    text, _, _ = model.feature_intervention_generate(s, [], do_sample=False, max_new_tokens=1)
    assert text.startswith(model.tokenizer.decode(s[1:]))  # type: ignore


def load_small_qwen3_models(default_prepend_bos: bool = True):
    """The same random Qwen3 model and transcoders, in both backends"""
    transcoders = {
        layer: SingleLayerTranscoder(8, 32, TopK(4), layer, skip_connection=True)
        for layer in range(2)
    }
    for transcoder in transcoders.values():
        for param in transcoder.parameters():
            nn.init.uniform_(param, a=-1, b=1)

    def transcoder_set():
        return TranscoderSet(
            deepcopy(transcoders),
            feature_input_hook="mlp.hook_in",
            feature_output_hook="mlp.hook_out",
        )

    hf_cfg = Qwen3Config(
        num_hidden_layers=2,
        hidden_size=8,
        intermediate_size=16,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=4,
        vocab_size=50257,
        architectures=["Qwen3ForCausalLM"],
        tie_word_embeddings=False,
    )
    hf_cfg._name_or_path = "gpt2"  # any ungated tokenizer
    model_nnsight = ReplacementModel.from_config(hf_cfg, transcoder_set(), backend="nnsight")
    for name, param in model_nnsight._module.named_parameters():  # type: ignore
        if "transcoder" not in name:
            nn.init.uniform_(param, a=-1, b=1)

    cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=8,
        n_ctx=16,
        d_head=4,
        n_heads=2,
        n_key_value_heads=2,
        d_mlp=16,
        d_vocab=50257,
        tokenizer_name="gpt2",
        act_fn="silu",
        normalization_type="RMS",
        eps=1e-6,
        positional_embedding_type="rotary",
        rotary_dim=4,
        gated_mlp=True,
        final_rms=True,
        use_qk_norm=True,
        default_prepend_bos=default_prepend_bos,
        device=str(get_default_device()),
    )
    model_tl = ReplacementModel.from_config(cfg, transcoder_set())
    weights = convert_qwen3_weights(model_nnsight._module, cfg)
    # the replacement model wraps the MLPs and the unembedding
    names = {
        n.replace("old_mlp.", "").replace("old_unembed.", ""): n for n in model_tl.state_dict()
    }
    model_tl.load_state_dict({names[k]: v for k, v in weights.items()}, strict=False)
    return model_tl, model_nnsight


def test_constrained_generation_same_across_backends_qwen3():
    # The keys computed while the layers are constrained are cached, so later tokens only agree if
    # both backends freeze the q_norm / k_norm denominators
    model_tl, model_nnsight = load_small_qwen3_models()
    s = torch.tensor([50256, 3, 4, 3, 2, 5])  # starts with a special token
    interventions = [(0, slice(2, None), 1, 5.0), (1, slice(2, None), 3, 5.0)]
    kwargs: dict[str, Any] = dict(constrained_layers=range(2), do_sample=False, max_new_tokens=4)

    _, logits_tl, _ = model_tl.feature_intervention_generate(
        s, interventions, stop_at_eos=False, verbose=False, **kwargs
    )
    _, logits_nnsight, _ = model_nnsight.feature_intervention_generate(s, interventions, **kwargs)
    assert torch.allclose(logits_tl.cpu(), logits_nnsight.cpu(), atol=1e-3, rtol=1e-3)


def test_string_prompt_same_across_backends_qwen3():
    # TransformerLens sets default_prepend_bos=False for Qwen3, so it adds no special token itself
    model_tl, model_nnsight = load_small_qwen3_models(default_prepend_bos=False)
    s = "The capital of France is"
    interventions = [(0, 2, 1, 5.0), (1, slice(3, None), 3, 5.0)]
    kwargs: dict[str, Any] = dict(do_sample=False, max_new_tokens=3)

    results_tl = [
        *model_tl.get_activations(s),
        *model_tl.feature_intervention(s, interventions),
        *model_tl.feature_intervention_generate(
            s, interventions, stop_at_eos=False, verbose=False, **kwargs
        ),
    ]
    results_nnsight = [
        *model_nnsight.get_activations(s),
        *model_nnsight.feature_intervention(s, interventions),
        *model_nnsight.feature_intervention_generate(s, interventions, **kwargs),
    ]
    for result_tl, result_nnsight in zip(results_tl, results_nnsight, strict=True):
        if isinstance(result_tl, str):
            assert result_tl == result_nnsight
        else:
            assert torch.allclose(result_tl.cpu(), result_nnsight.cpu(), atol=1e-3, rtol=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_return_activations_tl():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")

    s = "The National Digital Analytics Group (ND"

    interventions = [(21, 7, 5066, 0.0)]

    logits_with_activations, activations = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.cfg.n_layers),  # type:ignore
        return_activations=True,
    )

    logits_without_activations, no_activations = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.cfg.n_layers),  # type:ignore
        return_activations=False,
    )

    assert torch.allclose(
        logits_with_activations, logits_without_activations, atol=1e-6, rtol=1e-5
    ), "Logits should be identical regardless of return_activations setting"

    assert activations is not None, "Activations should be returned when return_activations=True"
    assert no_activations is None, "Activations should be None when return_activations=False"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_return_activations_nnsight():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", backend="nnsight")

    s = "The National Digital Analytics Group (ND"

    interventions = [(21, 7, 5066, 0.0)]

    logits_with_activations, activations = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
        return_activations=True,
    )

    logits_without_activations, no_activations = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
        return_activations=False,
    )

    assert torch.allclose(
        logits_with_activations, logits_without_activations, atol=1e-6, rtol=1e-5
    ), "Logits should be identical regardless of return_activations setting"

    assert activations is not None, "Activations should be returned when return_activations=True"
    assert no_activations is None, "Activations should be None when return_activations=False"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_generate_return_activations_tl():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")

    s = "Fait: Michael Jordan joue au"

    interventions = [(20, slice(6, None), 1454, 0), (20, slice(6, None), 341, 272)]

    with model.zero_softcap():
        str_with_acts, logits_with_activations, activations = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.cfg.n_layers),  # type:ignore
            return_activations=True,
            do_sample=False,
        )

        str_without_acts, logits_without_activations, no_activations = (
            model.feature_intervention_generate(
                s,
                interventions,
                constrained_layers=range(model.cfg.n_layers),  # type:ignore
                return_activations=False,
                do_sample=False,
            )
        )

    assert str_with_acts == str_without_acts, (
        f"Generated strings should be identical, but got {str_with_acts}, {str_without_acts}"
    )

    assert logits_with_activations.dim() == 2, (
        "feature_intervention_generate should return 2-D logits (seq_len, vocab_size)"
    )
    assert logits_without_activations.dim() == 2, (
        "feature_intervention_generate should return 2-D logits (seq_len, vocab_size)"
    )

    assert torch.allclose(
        logits_with_activations, logits_without_activations, atol=1e-6, rtol=1e-5
    ), "Logits should be identical regardless of return_activations setting"

    assert activations is not None, "Activations should be returned when return_activations=True"
    assert no_activations is None, "Activations should be None when return_activations=False"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_generate_return_activations_nnsight():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", backend="nnsight")

    s = "Fait: Michael Jordan joue au"

    interventions = [(20, slice(6, None), 1454, 0), (20, slice(6, None), 341, 272)]

    with model.zero_softcap():
        str_with_acts, logits_with_activations, activations = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
            return_activations=True,
            do_sample=False,
        )

        str_without_acts, logits_without_activations, no_activations = (
            model.feature_intervention_generate(
                s,
                interventions,
                constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
                return_activations=False,
                do_sample=False,
            )
        )

    assert str_with_acts == str_without_acts, (
        f"Generated strings should be identical, but got {str_with_acts}, {str_without_acts}"
    )

    assert logits_with_activations.dim() == 2, (
        "feature_intervention_generate should return 2-D logits (seq_len, vocab_size)"
    )
    assert logits_without_activations.dim() == 2, (
        "feature_intervention_generate should return 2-D logits (seq_len, vocab_size)"
    )

    assert torch.allclose(
        logits_with_activations, logits_without_activations, atol=1e-6, rtol=1e-5
    ), "Logits should be identical regardless of return_activations setting"

    assert activations is not None, "Activations should be returned when return_activations=True"
    assert no_activations is None, "Activations should be None when return_activations=False"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_sparse_tl():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")

    s = "The National Digital Analytics Group (ND"

    interventions = [(21, 7, 5066, 0.0)]

    logits_dense, activations_dense = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.cfg.n_layers),  # type:ignore
        sparse=False,
        return_activations=True,
    )

    logits_sparse, activations_sparse = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.cfg.n_layers),  # type:ignore
        sparse=True,
        return_activations=True,
    )

    assert torch.allclose(logits_dense, logits_sparse, atol=1e-6, rtol=1e-5), (
        "Logits should be identical regardless of sparse setting"
    )

    assert torch.allclose(
        activations_dense,  # type:ignore
        activations_sparse.to_dense(),  # type:ignore
        atol=1e-6,
        rtol=1e-5,
    ), "Activations should be identical regardless of sparse setting"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_sparse_nnsight():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", backend="nnsight")

    s = "The National Digital Analytics Group (ND"

    interventions = [(21, 7, 5066, 0.0)]

    logits_dense, activations_dense = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
        sparse=False,
        return_activations=True,
    )

    logits_sparse, activations_sparse = model.feature_intervention(
        s,
        interventions,
        constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
        sparse=True,
        return_activations=True,
    )

    assert torch.allclose(logits_dense, logits_sparse, atol=1e-6, rtol=1e-5), (
        "Logits should be identical regardless of sparse setting"
    )

    assert torch.allclose(
        activations_dense,  # type:ignore
        activations_sparse.to_dense(),  # type:ignore
        atol=1e-6,
        rtol=1e-5,
    ), "Activations should be identical regardless of sparse setting"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_generate_sparse_tl():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")

    s = "Fait: Michael Jordan joue au"

    interventions = [(20, slice(6, None), 1454, 0), (20, slice(6, None), 341, 272)]

    with model.zero_softcap():
        str_dense, logits_dense, activations_dense = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.cfg.n_layers),  # type:ignore
            sparse=False,
            do_sample=False,
            return_activations=True,
        )

        str_sparse, logits_sparse, activations_sparse = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.cfg.n_layers),  # type:ignore
            sparse=True,
            do_sample=False,
            return_activations=True,
        )

    assert str_dense == str_sparse, (
        f"Generated strings should be identical, but got {str_dense}, {str_sparse}"
    )

    assert logits_dense.dim() == 2, (
        "feature_intervention_generate should return 2-D logits (seq_len, vocab_size)"
    )

    assert torch.allclose(logits_dense, logits_sparse, atol=1e-6, rtol=1e-5), (
        "Logits should be identical regardless of sparse setting"
    )

    assert torch.allclose(
        activations_dense,  # type:ignore
        activations_sparse.to_dense(),  # type:ignore
        atol=1e-6,
        rtol=1e-5,
    ), "Activations should be identical regardless of sparse setting"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_generate_sparse_nnsight():
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", backend="nnsight")

    s = "Fait: Michael Jordan joue au"

    interventions = [(20, slice(6, None), 1454, 0), (20, slice(6, None), 341, 272)]

    with model.zero_softcap():
        str_dense, logits_dense, activations_dense = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
            sparse=False,
            do_sample=False,
            return_activations=True,
        )

        str_sparse, logits_sparse, activations_sparse = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
            sparse=True,
            do_sample=False,
            return_activations=True,
        )

    assert str_dense == str_sparse, (
        f"Generated strings should be identical, but got {str_dense}, {str_sparse}"
    )

    assert logits_dense.dim() == 2, (
        "feature_intervention_generate should return 2-D logits (seq_len, vocab_size)"
    )

    assert torch.allclose(logits_dense, logits_sparse, atol=1e-6, rtol=1e-5), (
        "Logits should be identical regardless of sparse setting"
    )

    assert torch.allclose(
        activations_dense,  # type:ignore
        activations_sparse.to_dense(),  # type:ignore
        atol=1e-6,
        rtol=1e-5,
    ), "Activations should be identical regardless of sparse setting"


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_generate_logits_dim_tl():
    """Regression test: feature_intervention_generate must return 2-D logits (seq_len, vocab_size)."""
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")

    s = "Fait: Michael Jordan joue au"
    interventions = [(20, slice(6, None), 1454, 0), (20, slice(6, None), 341, 272)]

    with model.zero_softcap():
        _, logits, _ = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.cfg.n_layers),  # type:ignore
            do_sample=False,
        )

    assert logits.dim() == 2, (
        f"Expected 2-D logits (seq_len, vocab_size) but got {logits.dim()}-D with shape {logits.shape}"
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_intervention_generate_logits_dim_nnsight():
    """Regression test: feature_intervention_generate must return 2-D logits (seq_len, vocab_size)."""
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma", backend="nnsight")

    s = "Fait: Michael Jordan joue au"
    interventions = [(20, slice(6, None), 1454, 0), (20, slice(6, None), 341, 272)]

    with model.zero_softcap():
        _, logits, _ = model.feature_intervention_generate(
            s,
            interventions,
            constrained_layers=range(model.config.num_hidden_layers),  # type:ignore
            do_sample=False,
        )

    assert logits.dim() == 2, (
        f"Expected 2-D logits (seq_len, vocab_size) but got {logits.dim()}-D with shape {logits.shape}"
    )


if __name__ == "__main__":
    torch.manual_seed(42)
    test_intervention_return_activations_tl()
    test_intervention_return_activations_nnsight()
    test_intervention_generate_return_activations_tl()
    test_intervention_generate_return_activations_nnsight()

    test_intervention_sparse_tl()
    test_intervention_sparse_nnsight()
    test_intervention_generate_sparse_tl()
    test_intervention_generate_sparse_nnsight()


def load_tiny_gpt2_model(default_prepend_bos: bool = True):
    """Random 2-layer model with the GPT-2 tokenizer."""
    cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=16,
        d_head=4,
        n_heads=4,
        d_mlp=32,
        n_ctx=64,
        d_vocab=50257,
        act_fn="gelu_new",
        normalization_type="LN",
        tokenizer_name="gpt2",
        model_name="tiny-gpt2",
        original_architecture="GPT2LMHeadModel",
        default_prepend_bos=default_prepend_bos,
        device="cpu",
    )
    transcoders = {
        layer: SingleLayerTranscoder(cfg.d_model, 64, F.relu, layer, device=torch.device("cpu"))
        for layer in range(cfg.n_layers)
    }
    for transcoder in transcoders.values():
        for _, param in transcoder.named_parameters():
            nn.init.uniform_(param, a=-1, b=1)
    transcoder_set = TranscoderSet(
        transcoders, feature_input_hook="mlp.hook_in", feature_output_hook="mlp.hook_out"
    )
    model = ReplacementModel.from_config(cfg, transcoder_set)
    for _, param in model.named_parameters():
        nn.init.uniform_(param, a=-1, b=1)
    return model


# TransformerLens itself prepends a BOS token to a string if default_prepend_bos is set, whether or
# not the string already starts with one. Attribution only adds a special token if there is none yet,
# so the two differ in two of these cases.
@pytest.mark.parametrize("default_prepend_bos", [True, False])
@pytest.mark.parametrize("prefix", ["", "<|endoftext|>"])
def test_string_prompt_has_the_positions_of_its_graph_tl(default_prepend_bos, prefix):
    model = load_tiny_gpt2_model(default_prepend_bos)
    s = prefix + "The capital of France is"

    graph = attribute(s, model, max_n_logits=2)
    assert graph.input_tokens.tolist() == [50256, 464, 3139, 286, 4881, 318]

    # a feature of the graph is found, and changed, at the position that the graph gives it
    _, activations = model.get_activations(s)
    layers, positions, features = graph.active_features.T
    assert torch.allclose(activations[layers, positions, features], graph.activation_values)

    frozen_activations, _ = model.setup_intervention_with_freeze(s)
    assert torch.allclose(frozen_activations, activations)

    layer, pos, feature = graph.active_features[0].tolist()
    interventions = [(layer, pos, feature, 5.0)]
    for freeze_attention in (True, False):
        logits_str, activations_str = model.feature_intervention(
            s, interventions, freeze_attention=freeze_attention
        )
        logits_tok, activations_tok = model.feature_intervention(
            graph.input_tokens, interventions, freeze_attention=freeze_attention
        )
        assert torch.allclose(logits_str, logits_tok)
        assert torch.allclose(activations_str, activations_tok)  # type: ignore


def test_generation_from_empty_string_tl():
    model = load_tiny_gpt2_model()
    interventions = [(0, slice(0, None), 3, 5.0)]
    kwargs: dict[str, Any] = dict(do_sample=False, max_new_tokens=3, verbose=False)

    _, activations = model.get_activations("")
    assert activations.shape[1] == 1  # just the BOS token

    _, logits, _ = model.feature_intervention_generate("", interventions, **kwargs)
    _, logits_bos, _ = model.feature_intervention_generate(
        torch.tensor([50256]), interventions, **kwargs
    )
    assert torch.allclose(logits, logits_bos)


def test_intervention_without_freeze_2d_tensor_input_tl():
    model = load_tiny_gpt2_model()
    tokens = model.to_tokens("The capital of France is")  # (1, n_pos)
    interventions = [(0, 0, 3, 5.0)]

    logits_2d, _ = model.feature_intervention(tokens, interventions, freeze_attention=False)
    logits_1d, _ = model.feature_intervention(tokens[0], interventions, freeze_attention=False)
    clean_logits = model(tokens)

    assert torch.allclose(logits_2d, logits_1d)
    # sanity check: the intervention changes the output
    assert not torch.allclose(logits_2d[:, 0], clean_logits[:, 0])
