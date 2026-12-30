from pathlib import Path
from typing import Literal

import pytest
import torch
import torch.nn as nn
from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from tokenizers.pre_tokenizers import Whitespace
from transformer_lens import HookedTransformerConfig
from transformers import AutoModelForCausalLM, LlamaConfig, PreTrainedTokenizerFast

from circuit_tracer import ReplacementModel
from circuit_tracer.replacement_model.replacement_model import _zero_special_and_pad_positions
from circuit_tracer.replacement_model.replacement_model_nnsight import NNSightReplacementModel
from circuit_tracer.replacement_model.replacement_model_transformerlens import (
    TransformerLensReplacementModel,
)
from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet
from circuit_tracer.transcoder.activation_functions import TopK
from circuit_tracer.transcoder.cross_layer_transcoder import CrossLayerTranscoder

_VOCAB = {
    w: i
    for i, w in enumerate(
        "<unk> <bos> <eos> <pad> hello world the cat sat on mat dog runs fast".split()
    )
}


def _make_tiny_tokenizer(
    tmp_path: Path,
    padding_side: Literal["left", "right"] = "left",
    pad_token: str = "<pad>",
) -> PreTrainedTokenizerFast:
    tok = Tokenizer(WordLevel(vocab=_VOCAB, unk_token="<unk>"))
    tok.pre_tokenizer = Whitespace()
    hf_tok = PreTrainedTokenizerFast(
        tokenizer_object=tok,
        unk_token="<unk>",
        bos_token="<bos>",
        eos_token="<eos>",
        pad_token=pad_token,
    )
    tok_dir = tmp_path / f"tok_{padding_side}_{pad_token.strip('<>')}"
    hf_tok.save_pretrained(tok_dir)
    loaded = PreTrainedTokenizerFast.from_pretrained(tok_dir)
    loaded.padding_side = padding_side
    return loaded


def _make_transcoders(
    kind: Literal["plt", "clt"], n_layers: int = 2, d_model: int = 32
) -> TranscoderSet | CrossLayerTranscoder:
    torch.manual_seed(123)
    if kind == "plt":
        layers = {
            i: SingleLayerTranscoder(
                d_model,
                d_model * 2,
                TopK(8),
                i,
                skip_connection=True,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            for i in range(n_layers)
        }
        tc: TranscoderSet | CrossLayerTranscoder = TranscoderSet(
            layers, feature_input_hook="mlp.hook_in", feature_output_hook="mlp.hook_out"
        )
    else:
        tc = CrossLayerTranscoder(
            n_layers=n_layers,
            d_transcoder=d_model * 2,
            d_model=d_model,
            activation_function="relu",
            skip_connection=True,
            lazy_decoder=False,
            lazy_encoder=False,
            feature_input_hook="mlp.hook_in",
            feature_output_hook="mlp.hook_out",
            device=torch.device("cpu"),
            dtype=torch.float32,
        )
    for param in tc.parameters():
        nn.init.uniform_(param, a=-0.1, b=0.1)
    return tc


def _make_tl_model(
    tmp_path: Path,
    kind: Literal["plt", "clt"],
    padding_side: Literal["left", "right"] = "left",
    pad_token: str = "<pad>",
    positional_embedding_type: str = "rotary",
) -> TransformerLensReplacementModel:
    cfg = HookedTransformerConfig(
        n_layers=2,
        d_model=32,
        n_ctx=64,
        d_head=8,
        n_heads=4,
        d_mlp=64,
        act_fn="silu",
        d_vocab=len(_VOCAB),
        normalization_type="RMSPre",
        positional_embedding_type=positional_embedding_type,
        final_rms=True,
        gated_mlp=True,
        n_key_value_heads=2,
        rotary_dim=8 if positional_embedding_type == "rotary" else None,
        rotary_base=500000.0,
        device="cpu",
        dtype=torch.float32,
        seed=42,
        model_name="Llama-3.2-1B",
        original_architecture="LlamaForCausalLM",
    )
    tok = _make_tiny_tokenizer(tmp_path, padding_side=padding_side, pad_token=pad_token)
    model = ReplacementModel.from_config(
        cfg, _make_transcoders(kind, n_layers=cfg.n_layers, d_model=cfg.d_model), tokenizer=tok
    )
    assert isinstance(model, TransformerLensReplacementModel)
    model.eval()
    return model


def _make_nnsight_model(
    tmp_path: Path,
    kind: Literal["plt", "clt"],
    padding_side: Literal["left", "right"] = "left",
) -> NNSightReplacementModel:
    hf_cfg = LlamaConfig(
        vocab_size=len(_VOCAB),
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=64,
        rms_norm_eps=1e-5,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=3,
    )
    hf_cfg.architectures = ["LlamaForCausalLM"]
    setattr(hf_cfg, "_attn_implementation", "eager")
    setattr(hf_cfg, "_name_or_path", "tiny-llama")
    torch.manual_seed(42)
    hf_model = AutoModelForCausalLM.from_config(hf_cfg)
    hf_model.eval()
    tok = _make_tiny_tokenizer(tmp_path, padding_side=padding_side)
    model = NNSightReplacementModel(hf_model, tokenizer=tok, task="text-generation", dispatch=True)
    model.config = hf_cfg
    model._configure_replacement_model(
        _make_transcoders(kind, n_layers=hf_cfg.num_hidden_layers, d_model=hf_cfg.hidden_size)
    )
    return model


def _assert_sample_parity(
    batched_logits: torch.Tensor,
    batched_acts: torch.Tensor,
    single_logits: torch.Tensor,
    single_acts: torch.Tensor,
    idx: int,
    valid_slice: slice,
    pad_slice: slice | None = None,
    zero_count: int = 1,
) -> None:
    assert torch.allclose(batched_logits[idx, valid_slice], single_logits[0], atol=1e-6, rtol=1e-5)
    assert torch.allclose(batched_acts[:, idx, valid_slice], single_acts, atol=1e-6, rtol=1e-5)
    z_slice = slice(valid_slice.start, valid_slice.start + zero_count)
    assert torch.equal(
        batched_acts[:, idx, z_slice], torch.zeros_like(batched_acts[:, idx, z_slice])
    )
    if pad_slice is not None and pad_slice.stop > pad_slice.start:
        assert torch.equal(
            batched_acts[:, idx, pad_slice], torch.zeros_like(batched_acts[:, idx, pad_slice])
        )


def test_zero_special_and_pad_positions_helper():
    x2 = torch.ones(4, 3)
    out2 = _zero_special_and_pad_positions(x2, slice(0, 1))
    assert (
        out2 is x2
        and torch.equal(out2[0], torch.zeros(3))
        and torch.equal(out2[1:], torch.ones(3, 3))
    )

    x3 = torch.ones(2, 4, 3)
    out3 = _zero_special_and_pad_positions(x3, slice(0, 1))
    assert (
        out3 is x3
        and torch.equal(out3[:, 0], torch.zeros(2, 3))
        and torch.equal(out3[:, 1:], torch.ones(2, 3, 3))
    )

    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    xb = torch.ones(2, 6, 3)
    outb = _zero_special_and_pad_positions(xb, slice(0, 2), attention_mask=mask)
    assert outb is xb
    assert torch.equal(outb[0, :4], torch.zeros(4, 3)) and torch.equal(
        outb[0, 4:], torch.ones(2, 3)
    )
    assert torch.equal(outb[1, :2], torch.zeros(2, 3)) and torch.equal(outb[1, 2], torch.ones(3))
    assert torch.equal(outb[1, 3:], torch.zeros(3, 3))

    short_mask = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0]])
    assert torch.equal(
        _zero_special_and_pad_positions(
            torch.ones(2, 4, 2), slice(0, 4), attention_mask=short_mask
        ),
        torch.zeros(2, 4, 2),
    )
    with pytest.raises(ValueError, match="attention_mask shape"):
        _zero_special_and_pad_positions(
            torch.ones(2, 4, 2), slice(0, 1), attention_mask=torch.ones(2, 3)
        )
    for bad in (torch.ones(4), torch.ones(1, 2, 3, 4)):
        with pytest.raises(ValueError, match="Expected 2-D or 3-D"):
            _zero_special_and_pad_positions(bad, slice(0, 1))


@pytest.mark.parametrize("kind", ["plt", "clt"])
@pytest.mark.parametrize("padding_side", ["left", "right"])
@pytest.mark.parametrize("pad_token", ["<pad>", "<bos>", "<eos>"])
def test_tl_batched_prompts_match_single_runs(
    tmp_path: Path,
    kind: Literal["plt", "clt"],
    padding_side: Literal["left", "right"],
    pad_token: str,
):
    model = _make_tl_model(tmp_path, kind=kind, padding_side=padding_side, pad_token=pad_token)
    prompts = ["hello", "the cat sat on the mat", "dog runs fast"]
    batch_len = model.to_tokens(prompts).shape[1]
    batched_logits, batched_acts = model.get_activations(prompts)

    for idx, prompt in enumerate(prompts):
        single_logits, single_acts = model.get_activations(prompt)
        seq_len = single_logits.shape[1]
        if padding_side == "left":
            valid, pad = slice(batch_len - seq_len, batch_len), slice(0, batch_len - seq_len)
        else:
            valid, pad = slice(0, seq_len), slice(seq_len, batch_len)
        _assert_sample_parity(
            batched_logits, batched_acts, single_logits, single_acts, idx, valid, pad
        )


@pytest.mark.parametrize("kind", ["plt", "clt"])
@pytest.mark.parametrize("positional_embedding_type", ["rotary", "standard"])
def test_tl_explicit_attention_mask_and_options(
    tmp_path: Path, kind: Literal["plt", "clt"], positional_embedding_type: str
):
    model = _make_tl_model(
        tmp_path,
        kind=kind,
        padding_side="right",
        positional_embedding_type=positional_embedding_type,
    )
    s0 = torch.tensor([[1, 4, 5]])
    s1 = torch.tensor([[1, 6, 7, 8, 9, 10]])
    batched = torch.tensor([[3, 3, 3, 1, 4, 5], [1, 6, 7, 8, 9, 10]])
    mask = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]])

    for sparse, apply_act in [(False, True), (True, True), (False, False)]:
        l_batch, a_batch = model.get_activations(
            batched, sparse=sparse, apply_activation_function=apply_act, attention_mask=mask
        )
        a_dense = a_batch.to_dense() if sparse else a_batch
        for idx, (tok, valid, pad) in enumerate(
            [(s0, slice(3, 6), slice(0, 3)), (s1, slice(0, 6), None)]
        ):
            ls, a_s = model.get_activations(tok, sparse=False, apply_activation_function=apply_act)
            _assert_sample_parity(l_batch, a_dense, ls, a_s, idx, valid, pad)


def test_tl_multitoken_zero_positions_left_padded(tmp_path: Path):
    model = _make_tl_model(tmp_path, kind="plt", padding_side="left")
    model.zero_positions = slice(0, 4)
    s0 = torch.tensor([[1, 4, 5, 6, 7]])
    s1 = torch.tensor([[1, 8, 9, 10, 11, 12, 13]])
    batched = torch.tensor([[3, 3, 1, 4, 5, 6, 7], [1, 8, 9, 10, 11, 12, 13]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])

    l_batch, a_batch = model.get_activations(batched, attention_mask=mask)
    _assert_sample_parity(
        l_batch, a_batch, *model.get_activations(s0), 0, slice(2, 7), slice(0, 2), zero_count=4
    )
    _assert_sample_parity(
        l_batch, a_batch, *model.get_activations(s1), 1, slice(0, 7), zero_count=4
    )


@pytest.mark.parametrize("kind", ["plt", "clt"])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_nnsight_batched_tensor_matches_single_runs(
    tmp_path: Path, kind: Literal["plt", "clt"], padding_side: Literal["left", "right"]
):
    model = _make_nnsight_model(tmp_path, kind=kind, padding_side=padding_side)
    s0 = torch.tensor([[1, 4, 5]])
    s1 = torch.tensor([[1, 6, 7, 8, 9, 6, 10]])
    if padding_side == "left":
        batched = torch.tensor([[3, 3, 3, 3, 1, 4, 5], [1, 6, 7, 8, 9, 6, 10]])
        mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
        valid0, pad0 = slice(4, 7), slice(0, 4)
    else:
        batched = torch.tensor([[1, 4, 5, 3, 3, 3, 3], [1, 6, 7, 8, 9, 6, 10]])
        mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]])
        valid0, pad0 = slice(0, 3), slice(3, 7)

    l_batch, a_batch = model.get_activations(batched, attention_mask=mask)
    _assert_sample_parity(l_batch, a_batch, *model.get_activations(s0), 0, valid0, pad0)
    _assert_sample_parity(l_batch, a_batch, *model.get_activations(s1), 1, slice(0, 7))


def test_nnsight_unmasked_batch_and_single_masked_tensor(tmp_path: Path):
    model = _make_nnsight_model(tmp_path, kind="plt", padding_side="left")
    batched = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]])
    l_batch, a_batch = model.get_activations(batched)
    for idx in range(batched.shape[0]):
        _assert_sample_parity(
            l_batch, a_batch, *model.get_activations(batched[idx : idx + 1]), idx, slice(0, 4)
        )

    padded_single = torch.tensor([[3, 3, 1, 4, 5]])
    mask = torch.tensor([[0, 0, 1, 1, 1]])
    l_pad, a_pad = model.get_activations(padded_single, attention_mask=mask)
    ls, a_s = model.get_activations(torch.tensor([[1, 4, 5]]))
    # batch=1 squeezes the batch axis to (n_layers, pos, d_transcoder)
    _assert_sample_parity(l_pad, a_pad.unsqueeze(1), ls, a_s, 0, slice(2, 5), slice(0, 2))
