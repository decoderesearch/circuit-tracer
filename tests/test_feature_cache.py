"""build_feature_cache against activations computed independently of it."""

import gzip
import json

import pytest
import torch
from torch import nn
from transformer_lens import HookedTransformerConfig

from circuit_tracer import ReplacementModel
from circuit_tracer.frontend.feature_models import Model as FeatureRecord
from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet
from circuit_tracer.transcoder.activation_functions import JumpReLU
from circuit_tracer.utils import get_default_device
from circuit_tracer.utils.feature_cache import build_feature_cache, graph_scope, load_feature
from tests.test_mlp_neuron_transcoder_tl import CONFIGS, TINY_DIMS
from tests.test_mlp_neuron_transcoder_tl import load_model as load_tl_neurons

TOP_K, LEFT, RIGHT = 5, 2, 1


def decoder(model):
    tokenizer = model.tokenizer
    assert tokenizer is not None
    return lambda i: tokenizer.decode([i])


def random_batches(n_batches=3, batch=4, seq=10, vocab=16):
    gen = torch.Generator().manual_seed(1)
    return [torch.randint(0, vocab, (batch, seq), generator=gen) for _ in range(n_batches)]


def randomize(model):
    torch.manual_seed(0)
    for _, param in model.named_parameters():
        nn.init.uniform_(param, a=-1, b=1)


def tl_neuron_model():
    model = load_tl_neurons("llama", activation_topk=2)  # thresholding must not reach the cache
    randomize(model)
    for block in model.blocks:
        block.mlp.old_mlp.b_in.data.zero_()  # type: ignore
    return model


def tl_neuron_acts(model, tokens):
    _, cache = model.run_with_cache(tokens)
    return [cache[f"blocks.{layer}.mlp.old_mlp.hook_post"] for layer in range(model.cfg.n_layers)]


def nnsight_neuron_model():
    from tests.test_mlp_neuron_transcoder_nnsight import load_model

    model = load_model("llama", activation_topk=2)
    randomize(model)
    return model


def nnsight_neuron_acts(model, tokens):
    from nnsight import save

    from tests.test_mlp_neuron_transcoder_nnsight import get_mlp

    acts = []  # assigned outside the trace: nnsight runs the trace body separately
    with torch.no_grad(), model.trace(tokens):
        for layer in range(model.cfg.n_layers):
            acts.append(save(get_mlp(model, layer).down_proj.input))
    return acts


def check_cache(out, all_acts, tokens, d, signed, decode, scope=None):
    """all_acts: per layer (n_seqs, pos, d) activations; tokens: (n_seqs, pos)."""
    with gzip.open(out / "index.json.gz", "rt") as f:
        index = json.load(f)
    assert index["signed"] == signed and index["n_features"] == d
    assert index["version"] == "1.0" and index["format"] == "variable_chunks"
    n_checked = 0
    for layer, acts in enumerate(all_acts):
        assert len(index[str(layer)]["offsets"]) == (2 if signed else 1) * d + 1
        a = acts.clone()
        a[:, 0] = -float("inf")  # position 0 is excluded as a peak
        for feature in range(d):
            for sign in range(2 if signed else 1):
                record = load_feature(out, layer, feature + sign * d)
                if scope is not None and feature not in scope.get(layer, []):
                    assert record is None
                    continue
                assert record is not None
                FeatureRecord(**record)  # the frontend schema
                assert record["index"] == feature + sign * d
                x = (
                    a[..., feature]
                    if sign == 0
                    else -acts[..., feature].masked_fill(torch.isinf(a[..., feature]), float("inf"))
                )
                expected = x.flatten().topk(TOP_K).values
                expected = expected[expected > 0]
                examples = record["examples_quantiles"][0]["examples"]
                peaks = [ex["tokens_acts_list"][ex["train_token_ind"]] for ex in examples]
                assert peaks == pytest.approx(expected.tolist(), abs=1e-3)
                assert record["activation_frequency"] == pytest.approx(
                    (x[:, 1:] > 0).float().mean().item()
                )
                for ex in examples:  # the context is the real one around the peak
                    peak = ex["tokens_acts_list"][ex["train_token_ind"]]
                    match = None
                    for s, p in torch.nonzero((x - peak).abs() < 1e-4).tolist():  # rounding
                        lo = p - ex["train_token_ind"]
                        ids = tokens[s, lo : lo + len(ex["tokens"])].tolist()
                        if lo >= 0 and [decode(i) for i in ids] == ex["tokens"]:
                            match = s, p, lo
                    assert match is not None
                    s, p, lo = match
                    window = acts[s, lo : lo + len(ex["tokens_acts_list"]), feature].clone()
                    window = window if sign == 0 else -window
                    window[torch.arange(lo, lo + len(window)) == 0] = 0  # zeroed position
                    assert ex["tokens_acts_list"] == pytest.approx(window.tolist(), abs=1e-3)
                    assert lo >= max(0, p - LEFT)
                n_checked += 1
            if signed and (scope is None or feature in scope.get(layer, [])):
                pos, neg = load_feature(out, layer, feature), load_feature(out, layer, feature + d)
                assert pos is not None and neg is not None
                assert neg["top_logits"] == pos["bottom_logits"]
                assert neg["bottom_logits"] == pos["top_logits"]
    assert n_checked > 0


@pytest.mark.parametrize("backend", ["transformerlens", "nnsight"])
def test_mlp_neuron_cache(tmp_path, backend):
    model = tl_neuron_model() if backend == "transformerlens" else nnsight_neuron_model()
    batches = random_batches()
    build_feature_cache(model, batches, tmp_path, top_k=TOP_K, context=(LEFT, RIGHT), n_logits=3)
    tokens = torch.cat(batches)
    acts_fn = tl_neuron_acts if backend == "transformerlens" else nnsight_neuron_acts
    device = model.device if backend == "nnsight" else model.cfg.device  # type: ignore
    acts = [a.float().cpu() for a in acts_fn(model, tokens.to(device))]  # type: ignore
    check_cache(
        tmp_path,
        acts,
        tokens,
        model.cfg.d_mlp,
        signed=True,
        decode=decoder(model),
    )  # type: ignore

    # top logits: the decoder (W_down row) through the unembedding
    W_U = model.W_U if backend == "transformerlens" else model.unembed_weight.T  # type: ignore
    w_down = model.transcoders._get_decoder_vectors(1, torch.tensor([3]))  # type: ignore
    top = (w_down.float() @ W_U.float()).topk(3).indices[0].tolist()
    record = load_feature(tmp_path, 1, 3)
    assert record is not None
    assert record["top_logits"] == [model.tokenizer.decode([t]) for t in top]  # type: ignore


def test_scope(tmp_path):
    model = tl_neuron_model()
    batches = random_batches(n_batches=1)
    scope = {0: [1, 5], 1: [2]}
    build_feature_cache(
        model, batches, tmp_path, features=scope, top_k=TOP_K, context=(LEFT, RIGHT)
    )
    tokens = torch.cat(batches)
    acts = [a.float().cpu() for a in tl_neuron_acts(model, tokens)]
    check_cache(
        tmp_path,
        acts,
        tokens,
        model.cfg.d_mlp,
        signed=True,
        decode=decoder(model),
        scope=scope,
    )  # type: ignore


def test_transcoder_cache_is_unsigned(tmp_path):
    cfg = HookedTransformerConfig(**TINY_DIMS, **CONFIGS["llama"], device=str(get_default_device()))
    d = 32
    transcoders = {
        layer: SingleLayerTranscoder(cfg.d_model, d, JumpReLU(torch.tensor(0.0), 0.1), layer)
        for layer in range(cfg.n_layers)
    }
    for transcoder in transcoders.values():
        for _, param in transcoder.named_parameters():
            nn.init.uniform_(param, a=-1, b=1)
    model = ReplacementModel.from_config(
        cfg,
        TranscoderSet(
            transcoders, feature_input_hook="mlp.hook_in", feature_output_hook="mlp.hook_out"
        ),
    )
    randomize(model)
    batches = random_batches()
    build_feature_cache(model, batches, tmp_path, top_k=TOP_K, context=(LEFT, RIGHT))
    tokens = torch.cat(batches)
    _, cache = model.run_with_cache(tokens)  # type: ignore
    acts = [
        model.transcoders[layer].encode(cache[f"blocks.{layer}.mlp.hook_in"]).float().cpu()  # type: ignore
        for layer in range(cfg.n_layers)
    ]
    check_cache(tmp_path, acts, tokens, d, signed=False, decode=decoder(model))  # type: ignore


def test_graph_scope(tmp_path):
    nodes = [
        {"node_id": "3_7_2", "feature_type": "cross layer transcoder"},
        {"node_id": "3_27_4", "feature_type": "cross layer transcoder"},  # negated 7 (d = 20)
        {"node_id": "1_5_1", "feature_type": "cross layer transcoder"},
        {"node_id": "E_9_0", "feature_type": "embedding"},
    ]
    (tmp_path / "g.json").write_text(json.dumps({"nodes": nodes}))
    assert graph_scope([tmp_path / "g.json"], n_features=20) == {3: [7], 1: [5]}


def test_cross_layer_transcoder_cache(tmp_path):
    from circuit_tracer.transcoder.cross_layer_transcoder import CrossLayerTranscoder

    cfg = HookedTransformerConfig(**TINY_DIMS, **CONFIGS["llama"], device=str(get_default_device()))
    d = 24
    clt = CrossLayerTranscoder(
        n_layers=cfg.n_layers,
        d_transcoder=d,
        d_model=cfg.d_model,
        activation_function="relu",
        lazy_decoder=False,
        dtype=torch.float32,
        device=torch.device(cfg.device),  # type: ignore
    )
    model = ReplacementModel.from_config(cfg, clt)
    randomize(model)
    for _, param in clt.named_parameters():
        nn.init.uniform_(param, a=-1, b=1)
    batches = random_batches()
    build_feature_cache(model, batches, tmp_path, top_k=TOP_K, context=(LEFT, RIGHT), n_logits=3)
    tokens = torch.cat(batches)
    _, cache = model.run_with_cache(tokens)  # type: ignore
    acts = [
        clt.encode_layer(cache[f"blocks.{layer}.hook_resid_mid"], layer).float().cpu()
        for layer in range(cfg.n_layers)
    ]
    check_cache(tmp_path, acts, tokens, d, signed=False, decode=decoder(model))

    # logits: the feature's decoders summed over the layers it writes to
    assert clt.W_dec is not None
    total = clt.W_dec[0][5].sum(0)
    top = (total.float() @ model.W_U.float()).topk(3).indices.tolist()  # type: ignore
    record = load_feature(tmp_path, 0, 5)
    assert record is not None
    assert record["top_logits"] == [decoder(model)(t) for t in top]
