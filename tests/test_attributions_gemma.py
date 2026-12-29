import gc
from contextlib import contextmanager
from functools import partial

import numpy as np
import pytest
import torch
import torch.nn as nn
from tqdm import tqdm
from transformer_lens import HookedTransformer, HookedTransformerConfig

from circuit_tracer import Graph, ReplacementModel
from circuit_tracer.attribution.attribute_transformerlens import attribute
from circuit_tracer.replacement_model.replacement_model_transformerlens import (
    TransformerLensReplacementModel,
)
from circuit_tracer.transcoder import MLPNeuronConfig, SingleLayerTranscoder, TranscoderSet
from circuit_tracer.transcoder.activation_functions import JumpReLU
from circuit_tracer.utils import get_default_device


@pytest.fixture(autouse=True)
def cleanup_cuda():
    yield
    torch.cuda.empty_cache()
    gc.collect()


def verify_token_and_error_edges(
    model: TransformerLensReplacementModel,
    graph: Graph,
    act_atol=1e-3,
    act_rtol=1e-3,
    logit_atol=1e-5,
    logit_rtol=1e-3,
):
    s = graph.input_tokens
    adjacency_matrix = graph.adjacency_matrix.to(get_default_device())
    active_features = graph.active_features.to(get_default_device())
    logit_tokens = graph.logit_token_ids
    total_active_features = active_features.size(0)
    pos_start = 1  # ignore first token (BOS)

    ctx = model.setup_attribution(s)

    error_vectors = ctx.error_vectors
    token_vectors = ctx.token_vectors

    logits, activation_cache = model.get_activations(s, apply_activation_function=False)
    logits = logits.squeeze(0)

    relevant_activations = activation_cache[
        active_features[:, 0], active_features[:, 1], active_features[:, 2]
    ]
    relevant_logits = logits[-1, logit_tokens]
    demeaned_relevant_logits = relevant_logits - logits[-1].mean()

    _, freeze_hooks = model.setup_intervention_with_freeze(
        s, constrained_layers=range(model.cfg.n_layers)
    )

    def verify_intervention(expected_effects, intervention):
        new_activation_cache, activation_hooks = model._get_activation_caching_hooks(
            apply_activation_function=False
        )

        fwd_hooks = [*freeze_hooks, intervention, *activation_hooks]
        new_logits = model.run_with_hooks(s, fwd_hooks=fwd_hooks)
        new_logits = new_logits.squeeze(0)

        new_activation_cache = torch.stack(new_activation_cache)
        new_relevant_activations = new_activation_cache[
            active_features[:, 0], active_features[:, 1], active_features[:, 2]
        ]
        new_relevant_logits = new_logits[-1, logit_tokens]
        new_demeaned_relevant_logits = new_relevant_logits - new_logits[-1].mean()

        expected_activation_difference = expected_effects[:total_active_features]
        expected_logit_difference = expected_effects[-len(logit_tokens) :]

        assert torch.allclose(
            new_relevant_activations,
            relevant_activations + expected_activation_difference,
            atol=act_atol,
            rtol=act_rtol,
        )
        assert torch.allclose(
            new_demeaned_relevant_logits,
            demeaned_relevant_logits + expected_logit_difference,
            atol=logit_atol,
            rtol=logit_rtol,
        )

    def hook_error_intervention(activations, hook, layer: int, pos: int):
        steering_vector = torch.zeros_like(activations)
        steering_vector[:, pos] += error_vectors[layer, pos]
        return activations + steering_vector

    for error_node_layer in range(error_vectors.size(0)):
        for error_node_pos in range(pos_start, error_vectors.size(1)):
            error_node_index = error_node_layer * error_vectors.size(1) + error_node_pos
            expected_effects = adjacency_matrix[:, total_active_features + error_node_index]
            intervention = (
                f"blocks.{error_node_layer}.{model.feature_output_hook}",
                partial(hook_error_intervention, layer=error_node_layer, pos=error_node_pos),
            )
            verify_intervention(expected_effects, intervention)

    def hook_token_intervention(activations, hook, pos: int):
        steering_vector = torch.zeros_like(activations)
        steering_vector[:, pos] += token_vectors[pos]
        return activations + steering_vector

    total_error_nodes = error_vectors.size(0) * error_vectors.size(1)
    for token_pos in range(pos_start, token_vectors.size(0)):
        expected_effects = adjacency_matrix[
            :, total_active_features + total_error_nodes + token_pos
        ]
        intervention = ("hook_embed", partial(hook_token_intervention, pos=token_pos))
        verify_intervention(expected_effects, intervention)


def verify_feature_edges(
    model: TransformerLensReplacementModel,
    graph: Graph,
    n_samples: int = 100,
    act_atol=5e-4,
    act_rtol=1e-5,
    logit_atol=1e-5,
    logit_rtol=1e-3,
):
    s = graph.input_tokens
    adjacency_matrix = graph.adjacency_matrix.to(get_default_device())
    active_features = graph.active_features.to(get_default_device())
    logit_tokens = graph.logit_token_ids
    total_active_features = active_features.size(0)

    logits, activation_cache = model.get_activations(s, apply_activation_function=False)
    logits = logits.squeeze(0)
    # interventions set post-activation values (equal to pre-activations for active JumpReLU
    # features, but not for MLP neurons)
    _, post_activation_cache = model.get_activations(s, apply_activation_function=True)

    relevant_activations = activation_cache[
        active_features[:, 0], active_features[:, 1], active_features[:, 2]
    ]
    relevant_logits = logits[-1, logit_tokens]
    demeaned_relevant_logits = relevant_logits - logits[-1].mean()

    def verify_intervention(
        expected_effects, layer: int, pos: int, feature_idx: int, new_activation
    ):
        new_logits, new_activation_cache = model.feature_intervention(
            s,
            [(layer, pos, feature_idx, new_activation)],
            constrained_layers=range(model.cfg.n_layers),
            apply_activation_function=False,
        )  # type:ignore
        new_logits = new_logits.squeeze(0)

        assert new_activation_cache is not None
        new_relevant_activations = new_activation_cache[
            active_features[:, 0], active_features[:, 1], active_features[:, 2]
        ]
        new_relevant_logits = new_logits[-1, logit_tokens]
        new_demeaned_relevant_logits = new_relevant_logits - new_logits[-1].mean()

        expected_activation_difference = expected_effects[:total_active_features]
        expected_logit_difference = expected_effects[-len(logit_tokens) :]

        assert torch.allclose(
            new_relevant_activations,
            relevant_activations + expected_activation_difference,
            atol=act_atol,
            rtol=act_rtol,
        )
        assert torch.allclose(
            new_demeaned_relevant_logits,
            demeaned_relevant_logits + expected_logit_difference,
            atol=logit_atol,
            rtol=logit_rtol,
        )

    random_order = torch.randperm(active_features.size(0))
    chosen_nodes = random_order[:n_samples]
    for chosen_node in tqdm(chosen_nodes):
        layer, pos, feature_idx = active_features[chosen_node].tolist()
        old_activation = post_activation_cache[layer, pos, feature_idx]
        new_activation = old_activation * 2
        expected_effects = adjacency_matrix[:, chosen_node]
        verify_intervention(expected_effects, layer, pos, feature_idx, new_activation)


@contextmanager
def patch_tokenizer_special_ids(model: TransformerLensReplacementModel, special_ids: list[int]):
    assert model.tokenizer is not None
    tokenizer_class = type(model.tokenizer)
    original_all_special_ids = tokenizer_class.all_special_ids  # type: ignore
    try:
        tokenizer_class.all_special_ids = property(lambda self: special_ids)  # type: ignore
        yield
    finally:
        tokenizer_class.all_special_ids = original_all_special_ids  # type: ignore


def verify_exact_reconstruction(model: TransformerLensReplacementModel, s, rtol=1e-5):
    """MLP neurons decompose the MLP exactly: without thresholding the error nodes vanish.

    The edge checks cannot see wrong neuron activations (the error nodes absorb them).
    """
    ctx = model.setup_attribution(s)
    _, cache = model.run_with_cache(s)
    mlp_out = torch.stack(
        [cache[f"blocks.{layer}.mlp.hook_out"][0] for layer in range(model.cfg.n_layers)]
    )
    errors = ctx.error_vectors[:, 1:]  # the BOS position is zeroed
    assert errors.abs().max() <= rtol * mlp_out[:, 1:].abs().max()


def load_dummy_gemma_model(
    cfg: HookedTransformerConfig, mlp_neurons: bool = False
) -> TransformerLensReplacementModel:
    if mlp_neurons:
        model = ReplacementModel.from_config(
            cfg,
            MLPNeuronConfig(
                activation_topk=None, activation_threshold=None, encoders="up"
            ),  # intervention checks need exact edges; RelP edges are a linear rule
        )
        assert isinstance(model, TransformerLensReplacementModel)
        for _, param in model.named_parameters():
            nn.init.uniform_(param, a=-1, b=1)
        # TransformerLens adds b_in after the gate product, which MLP neurons do not model
        for block in model.blocks:
            block.mlp.old_mlp.b_in.data.zero_()  # type: ignore
        return model

    transcoders = {
        layer_idx: SingleLayerTranscoder(
            cfg.d_model, cfg.d_model * 4, JumpReLU(torch.tensor(0.0), 0.1), layer_idx
        )
        for layer_idx in range(cfg.n_layers)
    }
    for transcoder in transcoders.values():
        for _, param in transcoder.named_parameters():
            nn.init.uniform_(param, a=-1, b=1)

    transcoder_set = TranscoderSet(
        transcoders,
        feature_input_hook="mlp.hook_in",
        feature_output_hook="mlp.hook_out",
    )
    model = ReplacementModel.from_config(cfg, transcoder_set)
    assert isinstance(model, TransformerLensReplacementModel)

    for _, param in model.named_parameters():
        nn.init.uniform_(param, a=-1, b=1)

    assert isinstance(model.transcoders, TranscoderSet)
    for transcoder in model.transcoders:
        assert isinstance(transcoder.activation_function, JumpReLU)
        nn.init.uniform_(transcoder.activation_function.threshold, a=0, b=1)

    return model


@pytest.mark.parametrize("offload", [None, "cpu", "disk"])
@pytest.mark.parametrize("mlp_neurons", [False, True], ids=["jumprelu", "mlp_neurons"])
def test_small_gemma_model(mlp_neurons, offload):
    s = torch.tensor([0, 3, 4, 3, 2, 5, 3, 8])
    gemma_small_cfg = {
        "n_layers": 2,
        "d_model": 8,
        "n_ctx": 8192,
        "d_head": 4,
        "model_name": "gemma-2-2b",
        "n_heads": 2,
        "d_mlp": 16,
        "act_fn": "gelu_pytorch_tanh",
        "d_vocab": 16,
        "eps": 1e-06,
        "use_attn_result": False,
        "use_attn_scale": True,
        "attn_scale": np.float64(16.0),
        "use_split_qkv_input": False,
        "use_hook_mlp_in": False,
        "use_attn_in": False,
        "use_local_attn": True,
        "ungroup_grouped_query_attention": False,
        "original_architecture": "Gemma2ForCausalLM",
        "from_checkpoint": False,
        "checkpoint_index": None,
        "checkpoint_label_type": None,
        "checkpoint_value": None,
        "tokenizer_name": "gpt2",  # using wrong tokenizer to avoid gated repos
        "window_size": 4096,
        "attn_types": ["global", "local"],
        "init_mode": "gpt2",
        "normalization_type": "RMSPre",
        "device": get_default_device(),
        "n_devices": 1,
        "attention_dir": "causal",
        "attn_only": False,
        "seed": None,
        "initializer_range": 0.02,
        "init_weights": False,
        "scale_attn_by_inverse_layer_idx": False,
        "positional_embedding_type": "rotary",
        "final_rms": True,
        "d_vocab_out": 16,
        "parallel_attn_mlp": False,
        "rotary_dim": 4,
        "n_params": 2146959360,
        "use_hook_tokens": False,
        "gated_mlp": True,
        "default_prepend_bos": True,
        "dtype": torch.float32,
        "tokenizer_prepends_bos": True,
        "n_key_value_heads": 2,
        "post_embedding_ln": False,
        "rotary_base": 10000.0,
        "trust_remote_code": False,
        "rotary_adjacent_pairs": False,
        "load_in_4bit": False,
        "num_experts": None,
        "experts_per_token": None,
        "relative_attention_max_distance": None,
        "relative_attention_num_buckets": None,
        "decoder_start_token_id": None,
        "tie_word_embeddings": False,
        "use_normalization_before_and_after": True,
        "attn_scores_soft_cap": 50.0,
        "output_logits_soft_cap": 0.0,
        "use_NTK_by_parts_rope": False,
        "NTK_by_parts_low_freq_factor": 1.0,
        "NTK_by_parts_high_freq_factor": 4.0,
        "NTK_by_parts_factor": 8.0,
    }
    cfg = HookedTransformerConfig.from_dict(gemma_small_cfg)
    model = load_dummy_gemma_model(cfg, mlp_neurons)

    with patch_tokenizer_special_ids(model, [0]):
        graph = attribute(s, model, offload=offload)

        verify_token_and_error_edges(model, graph)
        verify_feature_edges(model, graph)
        if mlp_neurons:
            verify_exact_reconstruction(model, s)


@pytest.mark.parametrize("mlp_neurons", [False, True], ids=["jumprelu", "mlp_neurons"])
def test_large_gemma_model(mlp_neurons):
    s = torch.tensor([0, 113, 24, 53, 27])
    gemma_large_cfg = {
        "n_layers": 16,
        "d_model": 64,
        "n_ctx": 8192,
        "d_head": 32,
        "model_name": "gemma-2-2b",
        "n_heads": 16,
        "d_mlp": 128,
        "act_fn": "gelu_pytorch_tanh",
        "d_vocab": 128,
        "eps": 1e-06,
        "use_attn_result": False,
        "use_attn_scale": True,
        "attn_scale": np.float64(16.0),
        "use_split_qkv_input": False,
        "use_hook_mlp_in": False,
        "use_attn_in": False,
        "use_local_attn": True,
        "ungroup_grouped_query_attention": False,
        "original_architecture": "Gemma2ForCausalLM",
        "from_checkpoint": False,
        "checkpoint_index": None,
        "checkpoint_label_type": None,
        "checkpoint_value": None,
        "tokenizer_name": "gpt2",  # using wrong tokenizer to avoid gated repos
        "window_size": 4096,
        "attn_types": [
            "global",
            "local",
            "global",
            "local",
            "global",
            "local",
            "global",
            "local",
            "global",
            "local",
            "global",
            "local",
            "global",
            "local",
            "global",
            "local",
        ],
        "init_mode": "gpt2",
        "normalization_type": "RMSPre",
        "device": get_default_device(),
        "n_devices": 1,
        "attention_dir": "causal",
        "attn_only": False,
        "seed": None,
        "initializer_range": 0.02,
        "init_weights": False,
        "scale_attn_by_inverse_layer_idx": False,
        "positional_embedding_type": "rotary",
        "final_rms": True,
        "d_vocab_out": 128,
        "parallel_attn_mlp": False,
        "rotary_dim": 32,
        "n_params": 2146959360,
        "use_hook_tokens": False,
        "gated_mlp": True,
        "default_prepend_bos": True,
        "dtype": torch.float32,
        "tokenizer_prepends_bos": True,
        "n_key_value_heads": 16,
        "post_embedding_ln": False,
        "rotary_base": 10000.0,
        "trust_remote_code": False,
        "rotary_adjacent_pairs": False,
        "load_in_4bit": False,
        "num_experts": None,
        "experts_per_token": None,
        "relative_attention_max_distance": None,
        "relative_attention_num_buckets": None,
        "decoder_start_token_id": None,
        "tie_word_embeddings": False,
        "use_normalization_before_and_after": True,
        "attn_scores_soft_cap": 50.0,
        "output_logits_soft_cap": 0.0,
        "use_NTK_by_parts_rope": False,
        "NTK_by_parts_low_freq_factor": 1.0,
        "NTK_by_parts_high_freq_factor": 4.0,
        "NTK_by_parts_factor": 8.0,
    }
    cfg = HookedTransformerConfig.from_dict(gemma_large_cfg)
    model = load_dummy_gemma_model(cfg, mlp_neurons)

    with patch_tokenizer_special_ids(model, [0]):
        graph = attribute(s, model)

        verify_token_and_error_edges(model, graph)
        verify_feature_edges(model, graph)
        if mlp_neurons:
            verify_exact_reconstruction(model, s)


def test_local_and_global_layers_keep_their_own_rope():
    # Gemma 3 uses a different RoPE base in its local and global attention layers
    cfg = HookedTransformerConfig(
        n_layers=4,
        d_model=8,
        n_ctx=16,
        d_head=4,
        n_heads=2,
        d_mlp=16,
        d_vocab=16,
        act_fn="gelu_pytorch_tanh",
        normalization_type="RMS",
        positional_embedding_type="rotary",
        rotary_dim=4,
        rotary_base=1000000,
        rotary_base_local=10000,
        use_local_attn=True,
        window_size=8,
        attn_types=["local", "global", "local", "global"],
        gated_mlp=True,
        final_rms=True,
        use_normalization_before_and_after=True,
        device=str(get_default_device()),
    )
    original = HookedTransformer(cfg)
    model = load_dummy_gemma_model(cfg)

    for original_block, block in zip(original.blocks, model.blocks):
        assert torch.equal(block.attn.rotary_sin, original_block.attn.rotary_sin)  # type: ignore
        assert torch.equal(block.attn.rotary_cos, original_block.attn.rotary_cos)  # type: ignore

    # Layers of the same type still share one copy
    assert model.blocks[0].attn.rotary_sin is model.blocks[2].attn.rotary_sin  # type: ignore
    assert model.blocks[1].attn.rotary_sin is model.blocks[3].attn.rotary_sin  # type: ignore


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gemma_2_2b():
    s = "The National Digital Analytics Group (ND"
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "gemma")
    assert isinstance(model, TransformerLensReplacementModel)
    graph = attribute(s, model, batch_size=256)

    print("Changing logit softcap to 0, as the logits will otherwise be off.")
    with model.zero_softcap():
        verify_token_and_error_edges(model, graph)
        verify_feature_edges(model, graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gemma_2_2b_mlp_neurons():
    s = "The National Digital Analytics Group (ND"
    model = ReplacementModel.from_pretrained_and_transcoders(
        "google/gemma-2-2b",
        MLPNeuronConfig(
            activation_topk=None, activation_threshold=0.25, encoders="up"
        ),  # intervention checks need exact edges; RelP edges are a linear rule
    )
    assert isinstance(model, TransformerLensReplacementModel)
    graph = attribute(s, model)

    print("Changing logit softcap to 0, as the logits will otherwise be off.")
    with model.zero_softcap():
        verify_token_and_error_edges(model, graph)
        verify_feature_edges(model, graph)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_gemma_2_2b_clt():
    s = "The National Digital Analytics Group (ND"
    model = ReplacementModel.from_pretrained("google/gemma-2-2b", "mntss/clt-gemma-2-2b-426k")
    assert isinstance(model, TransformerLensReplacementModel)
    graph = attribute(s, model, batch_size=256)

    print("Changing logit softcap to 0, as the logits will otherwise be off.")
    with model.zero_softcap():
        verify_token_and_error_edges(model, graph)
        verify_feature_edges(model, graph)


if __name__ == "__main__":
    torch.manual_seed(42)
    test_small_gemma_model(mlp_neurons=False, offload=None)
    test_large_gemma_model(mlp_neurons=False)
    test_gemma_2_2b()
    test_gemma_2_2b_mlp_neurons()
    test_gemma_2_2b_clt()  # This will pass, but is slow to run
