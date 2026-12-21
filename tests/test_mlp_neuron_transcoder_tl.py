"""MLP neurons as transcoder features, TransformerLens backend, on tiny models of each family."""

import gc

import pytest
import torch
from transformer_lens import HookedTransformerConfig

from circuit_tracer import ReplacementModel
from circuit_tracer.replacement_model.replacement_model_transformerlens import (
    TransformerLensReplacementModel,
)
from circuit_tracer.transcoder import MLPNeuronTranscoderSet, MLPNeuronConfig
from tests.test_mlp_neuron_transcoder import (
    check_activation_paths_agree_with_topk,
    check_sparse_matches_dense,
)
from circuit_tracer.utils import get_default_device

TINY_DIMS = dict(
    n_layers=2,
    d_model=8,
    d_head=4,
    n_heads=2,
    n_key_value_heads=2,
    d_mlp=16,
    d_vocab=16,
    n_ctx=64,
    normalization_type="RMSPre",
    positional_embedding_type="rotary",
    rotary_dim=4,
    gated_mlp=True,
    tokenizer_name="gpt2",  # any ungated tokenizer
)

CONFIGS = {
    # gated GELU(tanh), norms before and after each sublayer, soft-capped attention
    "gemma2": dict(
        model_name="gemma-2-2b",
        original_architecture="Gemma2ForCausalLM",
        act_fn="gelu_pytorch_tanh",
        use_normalization_before_and_after=True,
        attn_scores_soft_cap=50.0,
    ),
    "llama": dict(
        model_name="llama-3.1-8b", original_architecture="LlamaForCausalLM", act_fn="silu"
    ),
    "qwen3": dict(
        model_name="qwen3-0.6b",
        original_architecture="Qwen3ForCausalLM",
        act_fn="silu",
        use_qk_norm=True,
    ),
}


def load_model(family: str, **mlp_config) -> TransformerLensReplacementModel:
    cfg = HookedTransformerConfig(**TINY_DIMS, **CONFIGS[family], device=str(get_default_device()))
    mlp_config.setdefault("activation_topk", None)
    mlp_config.setdefault("activation_threshold", None)
    model = ReplacementModel.from_config(cfg, MLPNeuronConfig(**mlp_config))
    assert isinstance(model, TransformerLensReplacementModel)
    return model


def transcoder_set(model: TransformerLensReplacementModel) -> MLPNeuronTranscoderSet:
    assert isinstance(model.transcoders, MLPNeuronTranscoderSet)
    return model.transcoders


@pytest.fixture(autouse=True)
def cleanup_cuda():
    yield
    torch.cuda.empty_cache()
    gc.collect()


TOKENS = torch.tensor([0, 3, 4, 3, 2])


def mlp_cache(model, tokens):
    """Post- and pre-activations of the original MLPs, BOS position zeroed."""
    _, cache = model.run_with_cache(tokens)
    layers = range(model.cfg.n_layers)
    post = torch.stack([cache[f"blocks.{i}.mlp.old_mlp.hook_post"][0] for i in layers])
    pre = torch.stack([cache[f"blocks.{i}.mlp.old_mlp.hook_pre_linear"][0] for i in layers])
    post[:, 0] = 0
    pre[:, 0] = 0
    return post, pre


@pytest.mark.parametrize("family", CONFIGS)
def test_transcoder_reproduces_mlp(family):
    model = load_model(family)
    _, cache = model.run_with_cache(TOKENS)
    mlp_input = cache["blocks.0.mlp.hook_in"][0]
    transcoder = transcoder_set(model)[0]
    with torch.no_grad():
        acts = transcoder.encode(mlp_input)
    torch.testing.assert_close(acts, cache["blocks.0.mlp.old_mlp.hook_post"][0])
    torch.testing.assert_close(transcoder.decode(acts), cache["blocks.0.mlp.hook_out"][0])


@pytest.mark.parametrize("family", CONFIGS)
def test_sparse_matches_dense(family):
    model = load_model(family)
    check_sparse_matches_dense(transcoder_set(model)[0], model.cfg.device)


@pytest.mark.parametrize("family", CONFIGS)
def test_get_activations(family):
    model = load_model(family)
    type(model.tokenizer).all_special_ids = property(lambda self: [0])  # type: ignore
    _, acts = model.get_activations(TOKENS)
    _, pre_acts = model.get_activations(TOKENS, apply_activation_function=False)
    expected_acts, expected_pre = mlp_cache(model, TOKENS)
    torch.testing.assert_close(acts, expected_acts)
    torch.testing.assert_close(pre_acts, expected_pre)


@pytest.mark.parametrize("family", CONFIGS)
def test_activation_paths_agree_with_topk(family):
    model = load_model(family, activation_topk=4)
    check_activation_paths_agree_with_topk(transcoder_set(model), model.cfg.device)


@pytest.mark.parametrize("family", CONFIGS)
def test_relp(family):
    """RelP on TransformerLens (plain activation functions): rows conserve activations."""
    model = load_model(family, encoders="relp", half_rule=True)
    transcoder = transcoder_set(model)[0]
    assert transcoder.b_enc is not None
    transcoder.b_enc.zero_()  # conservation needs no up bias
    x = torch.randn(5, transcoder.d_model, device=model.cfg.device)
    sparse_acts, encoders = transcoder.encode_sparse(x, zero_positions=slice(0, 0))
    pos_idx, _ = sparse_acts.indices()
    assert not encoders.requires_grad
    torch.testing.assert_close((encoders * x[pos_idx]).sum(-1), sparse_acts.values())


def test_create_graph_files_split_signs(tmp_path):
    """split_signs turns each negative neuron node into the negated neuron (index + d_mlp):
    activation and incoming edges negated, outgoing edges unchanged."""
    import json

    from torch import nn

    from circuit_tracer.attribution.attribute_transformerlens import attribute
    from circuit_tracer.utils.create_graph_files import create_graph_files

    torch.manual_seed(0)
    model = load_model("llama")
    for _, param in model.named_parameters():
        nn.init.uniform_(param, a=-1, b=1)
    for block in model.blocks:
        block.mlp.old_mlp.b_in.data.zero_()  # type: ignore
    type(model.tokenizer).all_special_ids = property(lambda self: [0])  # type: ignore
    graph = attribute(TOKENS, model)

    def write(split):
        out = tmp_path / str(split)
        create_graph_files(
            graph,
            "g",
            out,
            scan_name="s",
            node_threshold=1.0,
            edge_threshold=1.0,
            split_signs=split,
        )
        return json.loads((out / "g.json").read_text())

    plain, split = write(False), write(True)
    d_mlp = model.cfg.d_mlp
    assert d_mlp is not None

    def neuron_key(node):  # (layer, pos, neuron) of a neuron node, either form
        layer, feat, pos = map(int, node["node_id"].split("_"))
        return layer, pos, feat % d_mlp

    neurons = [n for n in plain["nodes"] if n["feature_type"] == "cross layer transcoder"]
    plain_by_key = {neuron_key(n): n for n in neurons}
    split_ids, negated = {}, set()
    for node in split["nodes"]:
        if node["feature_type"] != "cross layer transcoder":
            split_ids[node["node_id"]] = node["node_id"]
            continue
        layer, feat, pos = map(int, node["node_id"].split("_"))
        original = plain_by_key[neuron_key(node)]
        assert node["activation"] == pytest.approx(abs(original["activation"]))
        assert (feat >= d_mlp) == (original["activation"] < 0)
        assert node["feature"] == (layer + feat) * (layer + feat + 1) // 2 + feat
        if feat >= d_mlp:
            negated.add(node["node_id"])
        split_ids[node["node_id"]] = original["node_id"]
    assert negated, "the test graph has no negative neuron nodes"

    plain_weights = {(e["source"], e["target"]): e["weight"] for e in plain["links"]}
    assert len(split["links"]) == len(plain_weights)
    for e in split["links"]:
        weight = plain_weights[(split_ids[e["source"]], split_ids[e["target"]])]
        assert e["weight"] == pytest.approx(-weight if e["target"] in negated else weight)


@pytest.mark.parametrize("family", ["gemma2", "llama"])
def test_relp_is_default_and_only_changes_incoming_edges(family):
    """Gated MLPs default to RelP. Edges into the logits are direct effects, so they match the
    "up" graph exactly; edges into neurons follow the RelP rows instead of the up rows.

    RelP edges are a linear rule (frozen gate derivative, half rule), not exact intervention
    effects, so the attribution tests that check edges by intervention use encoders="up".
    """
    from torch import nn

    from circuit_tracer.attribution.attribute_transformerlens import attribute

    graphs = {}
    for encoders in (None, "up"):
        torch.manual_seed(0)
        model = load_model(family, encoders=encoders)
        assert transcoder_set(model)[0].encoders == ("relp" if encoders is None else "up")
        for _, param in model.named_parameters():
            nn.init.uniform_(param, a=-1, b=1)
        for block in model.blocks:
            block.mlp.old_mlp.b_in.data.zero_()  # type: ignore
        type(model.tokenizer).all_special_ids = property(lambda self: [0])  # type: ignore
        graphs[encoders] = attribute(TOKENS, model)

    relp, up = graphs[None], graphs["up"]
    assert torch.equal(relp.active_features, up.active_features)
    torch.testing.assert_close(relp.activation_values, up.activation_values)
    n_logits = len(up.logit_targets)
    torch.testing.assert_close(relp.adjacency_matrix[-n_logits:], up.adjacency_matrix[-n_logits:])
    n_features = len(up.selected_features)
    assert not torch.allclose(relp.adjacency_matrix[:n_features], up.adjacency_matrix[:n_features])
