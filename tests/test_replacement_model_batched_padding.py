from pathlib import Path
from typing import Literal

import numpy as np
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


def _make_tiny_tokenizer(
    tmp_path: Path,
    padding_side: Literal["left", "right"] = "left",
    pad_token: str = "<pad>",
) -> PreTrainedTokenizerFast:
    vocab = {
        "<unk>": 0,
        "<bos>": 1,
        "<eos>": 2,
        "<pad>": 3,
        "hello": 4,
        "world": 5,
        "the": 6,
        "cat": 7,
        "sat": 8,
        "on": 9,
        "mat": 10,
        "dog": 11,
        "runs": 12,
        "fast": 13,
    }
    tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<unk>"))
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


def _make_tl_config(
    positional_embedding_type: str = "rotary",
    n_key_value_heads: int = 2,
) -> HookedTransformerConfig:
    cfg_dict: dict[str, object] = {
        "n_layers": 2,
        "d_model": 32,
        "n_ctx": 64,
        "d_head": 8,
        "model_name": "Llama-3.2-1B",
        "n_heads": 4,
        "d_mlp": 64,
        "act_fn": "silu",
        "d_vocab": 14,
        "eps": 1e-5,
        "use_attn_result": False,
        "use_attn_scale": True,
        "attn_scale": np.float64(8.0),
        "use_split_qkv_input": False,
        "use_hook_mlp_in": False,
        "use_attn_in": False,
        "use_local_attn": False,
        "ungroup_grouped_query_attention": False,
        "original_architecture": "LlamaForCausalLM",
        "from_checkpoint": False,
        "checkpoint_index": None,
        "checkpoint_label_type": None,
        "checkpoint_value": None,
        "tokenizer_name": None,
        "window_size": None,
        "attn_types": None,
        "init_mode": "gpt2",
        "normalization_type": "RMSPre",
        "device": "cpu",
        "n_devices": 1,
        "attention_dir": "causal",
        "attn_only": False,
        "seed": 42,
        "initializer_range": np.float64(0.02),
        "init_weights": True,
        "scale_attn_by_inverse_layer_idx": False,
        "positional_embedding_type": positional_embedding_type,
        "final_rms": True,
        "d_vocab_out": 14,
        "parallel_attn_mlp": False,
        "n_params": 123456,
        "use_hook_tokens": False,
        "gated_mlp": True,
        "default_prepend_bos": True,
        "dtype": torch.float32,
        "tokenizer_prepends_bos": False,
        "n_key_value_heads": n_key_value_heads,
        "post_embedding_ln": False,
        "trust_remote_code": False,
        "load_in_4bit": False,
        "num_experts": None,
        "experts_per_token": None,
        "relative_attention_max_distance": None,
        "relative_attention_num_buckets": None,
        "decoder_start_token_id": None,
        "tie_word_embeddings": False,
        "use_normalization_before_and_after": False,
        "attn_scores_soft_cap": -1.0,
        "output_logits_soft_cap": -1.0,
    }
    if positional_embedding_type == "rotary":
        cfg_dict.update(
            {
                "rotary_dim": 8,
                "rotary_base": 500000.0,
                "rotary_adjacent_pairs": False,
                "use_NTK_by_parts_rope": True,
                "NTK_by_parts_low_freq_factor": 1.0,
                "NTK_by_parts_high_freq_factor": 4.0,
                "NTK_by_parts_factor": 32.0,
            }
        )
    return HookedTransformerConfig.from_dict(cfg_dict)


def _make_transcoders(
    kind: Literal["plt", "clt"],
    n_layers: int = 2,
    d_model: int = 32,
    skip_connection: bool = True,
) -> TranscoderSet | CrossLayerTranscoder:
    torch.manual_seed(123)
    if kind == "plt":
        transcoders = {
            layer_idx: SingleLayerTranscoder(
                d_model,
                d_model * 2,
                TopK(8),
                layer_idx,
                skip_connection=skip_connection,
                device=torch.device("cpu"),
                dtype=torch.float32,
            )
            for layer_idx in range(n_layers)
        }
        for transcoder in transcoders.values():
            for param in transcoder.parameters():
                nn.init.uniform_(param, a=-0.1, b=0.1)
        return TranscoderSet(
            transcoders,
            feature_input_hook="mlp.hook_in",
            feature_output_hook="mlp.hook_out",
        )

    clt = CrossLayerTranscoder(
        n_layers=n_layers,
        d_transcoder=d_model * 2,
        d_model=d_model,
        activation_function="relu",
        skip_connection=skip_connection,
        lazy_decoder=False,
        lazy_encoder=False,
        feature_input_hook="mlp.hook_in",
        feature_output_hook="mlp.hook_out",
        device=torch.device("cpu"),
        dtype=torch.float32,
    )
    for param in clt.parameters():
        nn.init.uniform_(param, a=-0.1, b=0.1)
    return clt


def _make_tl_model(
    tmp_path: Path,
    kind: Literal["plt", "clt"],
    padding_side: Literal["left", "right"] = "left",
    pad_token: str = "<pad>",
    positional_embedding_type: str = "rotary",
) -> TransformerLensReplacementModel:
    cfg = _make_tl_config(positional_embedding_type=positional_embedding_type)
    tok = _make_tiny_tokenizer(tmp_path, padding_side=padding_side, pad_token=pad_token)
    model = ReplacementModel.from_config(
        cfg,
        _make_transcoders(kind, n_layers=cfg.n_layers, d_model=cfg.d_model),
        tokenizer=tok,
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
        vocab_size=14,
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
    model = NNSightReplacementModel(
        hf_model,
        tokenizer=tok,
        task="text-generation",
        dispatch=True,
    )
    model.config = hf_cfg
    model._configure_replacement_model(
        _make_transcoders(
            kind,
            n_layers=hf_cfg.num_hidden_layers,
            d_model=hf_cfg.hidden_size,
        )
    )
    return model


def test_zero_special_and_pad_positions_helper():
    # Unmasked 2-D and 3-D tensors
    x2 = torch.ones(4, 3)
    out2 = _zero_special_and_pad_positions(x2.clone(), slice(0, 1))
    assert torch.equal(out2[0], torch.zeros(3))
    assert torch.equal(out2[1:], torch.ones(3, 3))

    x3 = torch.ones(2, 4, 3)
    out3 = _zero_special_and_pad_positions(x3.clone(), slice(0, 1))
    assert torch.equal(out3[:, 0], torch.zeros(2, 3))
    assert torch.equal(out3[:, 1:], torch.ones(2, 3, 3))

    # Left-padded + right-padded batch with slice(0, 2)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1], [1, 1, 1, 0, 0, 0]])
    xb = torch.ones(2, 6, 3)
    outb = _zero_special_and_pad_positions(xb, slice(0, 2), attention_mask=mask)
    # Row 0: pads 0,1 and first two valid tokens 2,3 are zeroed; 4,5 remain 1
    assert torch.equal(outb[0, :4], torch.zeros(4, 3))
    assert torch.equal(outb[0, 4:], torch.ones(2, 3))
    # Row 1: first two valid tokens 0,1 and pads 3,4,5 are zeroed; 2 remains 1
    assert torch.equal(outb[1, :2], torch.zeros(2, 3))
    assert torch.equal(outb[1, 2], torch.ones(3))
    assert torch.equal(outb[1, 3:], torch.zeros(3, 3))

    # All-zero row and short sequence < zero_positions.stop do not raise
    short_mask = torch.tensor([[0, 0, 0, 0], [0, 1, 1, 0]])
    out_short = _zero_special_and_pad_positions(
        torch.ones(2, 4, 2), slice(0, 4), attention_mask=short_mask
    )
    assert torch.equal(out_short, torch.zeros(2, 4, 2))

    # Mismatched mask shape raises ValueError
    with pytest.raises(ValueError, match="attention_mask shape"):
        _zero_special_and_pad_positions(
            torch.ones(2, 4, 2), slice(0, 1), attention_mask=torch.ones(2, 3)
        )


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
    batched_tokens = model.to_tokens(prompts)
    batched_logits, batched_acts = model.get_activations(prompts)

    for idx, prompt in enumerate(prompts):
        single_logits, single_acts = model.get_activations(prompt)
        seq_len = single_logits.shape[1]
        if padding_side == "left":
            valid_slice = slice(batched_tokens.shape[1] - seq_len, batched_tokens.shape[1])
            pad_slice = slice(0, valid_slice.start)
        else:
            valid_slice = slice(0, seq_len)
            pad_slice = slice(valid_slice.stop, batched_tokens.shape[1])

        assert torch.allclose(
            batched_logits[idx, valid_slice], single_logits[0], atol=1e-6, rtol=1e-5
        )
        assert torch.allclose(batched_acts[:, idx, valid_slice], single_acts, atol=1e-6, rtol=1e-5)
        # First real token (BOS) must be zeroed in both single and batched runs
        assert torch.equal(
            batched_acts[:, idx, valid_slice.start],
            torch.zeros_like(batched_acts[:, idx, valid_slice.start]),
        )
        if pad_slice.stop > pad_slice.start:
            assert torch.equal(
                batched_acts[:, idx, pad_slice],
                torch.zeros_like(batched_acts[:, idx, pad_slice]),
            )


@pytest.mark.parametrize("kind", ["plt", "clt"])
@pytest.mark.parametrize("positional_embedding_type", ["rotary", "standard"])
def test_tl_explicit_attention_mask_and_options(
    tmp_path: Path,
    kind: Literal["plt", "clt"],
    positional_embedding_type: str,
):
    # Tokenizer configured for right-padding, caller supplies a left-padded tensor + mask
    model = _make_tl_model(
        tmp_path,
        kind=kind,
        padding_side="right",
        positional_embedding_type=positional_embedding_type,
    )
    s0 = torch.tensor([[1, 4, 5]], dtype=torch.long)
    s1 = torch.tensor([[1, 6, 7, 8, 9, 10]], dtype=torch.long)
    batched = torch.tensor([[3, 3, 3, 1, 4, 5], [1, 6, 7, 8, 9, 10]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1]], dtype=torch.long)

    # Test sparse=True and apply_activation_function=False parity
    for sparse, apply_act in [(False, True), (True, True), (False, False)]:
        l_batch, a_batch = model.get_activations(
            batched,
            sparse=sparse,
            apply_activation_function=apply_act,
            attention_mask=mask,
        )
        a_batch_dense = a_batch.to_dense() if sparse else a_batch
        for idx, (single_tok, sl) in enumerate([(s0, slice(3, 6)), (s1, slice(0, 6))]):
            l_single, a_single = model.get_activations(
                single_tok, sparse=False, apply_activation_function=apply_act
            )
            assert torch.allclose(l_batch[idx, sl], l_single[0], atol=1e-6, rtol=1e-5)
            assert torch.allclose(a_batch_dense[:, idx, sl], a_single, atol=1e-6, rtol=1e-5)
        assert torch.equal(a_batch_dense[:, 0, :3], torch.zeros_like(a_batch_dense[:, 0, :3]))


def test_tl_multitoken_zero_positions_left_padded(tmp_path: Path):
    model = _make_tl_model(tmp_path, kind="plt", padding_side="left")
    model.zero_positions = slice(0, 4)

    s0 = torch.tensor([[1, 4, 5, 6, 7]], dtype=torch.long)
    s1 = torch.tensor([[1, 8, 9, 10, 11, 12, 13]], dtype=torch.long)
    batched = torch.tensor([[3, 3, 1, 4, 5, 6, 7], [1, 8, 9, 10, 11, 12, 13]], dtype=torch.long)
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)

    l_batch, a_batch = model.get_activations(batched, attention_mask=mask)
    l0, a0 = model.get_activations(s0)
    l1, a1 = model.get_activations(s1)

    assert torch.allclose(l_batch[0, 2:], l0[0], atol=1e-6, rtol=1e-5)
    assert torch.allclose(l_batch[1], l1[0], atol=1e-6, rtol=1e-5)
    assert torch.allclose(a_batch[:, 0, 2:], a0, atol=1e-6, rtol=1e-5)
    assert torch.allclose(a_batch[:, 1], a1, atol=1e-6, rtol=1e-5)
    assert torch.equal(a_batch[:, 0, :6], torch.zeros_like(a_batch[:, 0, :6]))
    assert torch.equal(a_batch[:, 1, :4], torch.zeros_like(a_batch[:, 1, :4]))


@pytest.mark.parametrize("kind", ["plt", "clt"])
@pytest.mark.parametrize("padding_side", ["left", "right"])
def test_nnsight_batched_tensor_matches_single_runs(
    tmp_path: Path,
    kind: Literal["plt", "clt"],
    padding_side: Literal["left", "right"],
):
    model = _make_nnsight_model(tmp_path, kind=kind, padding_side=padding_side)
    s0 = torch.tensor([[1, 4, 5]], dtype=torch.long)
    s1 = torch.tensor([[1, 6, 7, 8, 9, 6, 10]], dtype=torch.long)
    if padding_side == "left":
        batched = torch.tensor([[3, 3, 3, 3, 1, 4, 5], [1, 6, 7, 8, 9, 6, 10]], dtype=torch.long)
        mask = torch.tensor([[0, 0, 0, 0, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        s0_slice, s0_pad = slice(4, 7), slice(0, 4)
    else:
        batched = torch.tensor([[1, 4, 5, 3, 3, 3, 3], [1, 6, 7, 8, 9, 6, 10]], dtype=torch.long)
        mask = torch.tensor([[1, 1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
        s0_slice, s0_pad = slice(0, 3), slice(3, 7)

    l_batch, a_batch = model.get_activations(batched, attention_mask=mask)
    l0, a0 = model.get_activations(s0)
    l1, a1 = model.get_activations(s1)

    assert torch.allclose(l_batch[0, s0_slice], l0[0], atol=1e-6, rtol=1e-5)
    assert torch.allclose(l_batch[1], l1[0], atol=1e-6, rtol=1e-5)
    assert torch.allclose(a_batch[:, 0, s0_slice], a0, atol=1e-6, rtol=1e-5)
    assert torch.allclose(a_batch[:, 1], a1, atol=1e-6, rtol=1e-5)
    assert torch.equal(a_batch[:, 0, s0_pad], torch.zeros_like(a_batch[:, 0, s0_pad]))
    assert torch.equal(
        a_batch[:, 0, s0_slice.start],
        torch.zeros_like(a_batch[:, 0, s0_slice.start]),
    )
    assert torch.equal(a_batch[:, 1, 0], torch.zeros_like(a_batch[:, 1, 0]))


def test_nnsight_equal_length_batch_without_mask(tmp_path: Path):
    model = _make_nnsight_model(tmp_path, kind="plt", padding_side="left")
    batched = torch.tensor([[1, 4, 5, 6], [1, 7, 8, 9]], dtype=torch.long)
    l_batch, a_batch = model.get_activations(batched)

    for idx in range(batched.shape[0]):
        l_single, a_single = model.get_activations(batched[idx : idx + 1])
        assert torch.allclose(l_batch[idx], l_single[0], atol=1e-6, rtol=1e-5)
        assert torch.allclose(a_batch[:, idx], a_single, atol=1e-6, rtol=1e-5)
