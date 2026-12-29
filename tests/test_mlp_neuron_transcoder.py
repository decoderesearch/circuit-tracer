"""MLPNeuronTranscoder without a model: thresholding and encoder vectors."""

import pytest
import torch
import torch.nn.functional as F
from torch import nn

from circuit_tracer.transcoder import MLPNeuronTranscoder
from circuit_tracer.transcoder.activation_functions import GatedActivationFunction

D_MODEL, D_MLP, N_POS = 8, 16, 6

ACTIVATIONS = {"gelu_tanh": lambda: nn.GELU(approximate="tanh"), "silu": nn.SiLU}


def make_transcoder(act, encoders, half_rule=None, bias=False, **kwargs):
    torch.manual_seed(123)
    W_up, W_gate, W_down = (torch.randn(D_MLP, D_MODEL) for _ in range(3))
    b_up = torch.randn(D_MLP) if bias else None
    relp = encoders == "relp"
    act_fn = GatedActivationFunction(W_gate, ACTIVATIONS[act](), relp=relp, half_rule=half_rule)
    transcoder = MLPNeuronTranscoder(
        W_up, b_up, W_down, None, act_fn, layer_idx=0, encoders=encoders, **kwargs
    )
    return transcoder, torch.randn(N_POS, D_MODEL)


def autograd_encoder_rows(transcoder, input_acts, pos_idx, feat_idx):
    """d act[p, s] / d input[p] via autograd through the activation function's forward.

    The forward uses the frozen derivative with relp and the true one otherwise,
    and applies half_rule, so this is the reference for both encoder modes.
    """
    x = input_acts.detach().requires_grad_(True)
    transcoder.activation_function.set_original_inputs(x)
    acts = transcoder.activation_function(F.linear(x, transcoder.W_enc, transcoder.b_enc))
    rows = [
        torch.autograd.grad(acts[p, s], x, retain_graph=True)[0][p]
        for p, s in zip(pos_idx.tolist(), feat_idx.tolist())
    ]
    return torch.stack(rows)


@pytest.mark.parametrize("act", ACTIVATIONS)
@pytest.mark.parametrize(
    "encoders,half_rule,bias",
    [
        ("relp", False, False),
        ("relp", True, False),
        ("relp", True, True),
        ("jacobian", False, False),
        ("jacobian", True, True),
    ],
    ids=["relp", "relp-half_rule", "relp-half_rule-bias", "jacobian", "jacobian-half_rule-bias"],
)
def test_encoder_rows_match_autograd(act, encoders, half_rule, bias):
    transcoder, input_acts = make_transcoder(act, encoders, half_rule, bias=bias)
    sparse_acts, encoders = transcoder.encode_sparse(input_acts, zero_positions=slice(0, 0))
    pos_idx, feat_idx = sparse_acts.indices()
    assert len(pos_idx) > N_POS * D_MLP // 2  # no threshold: only exact zeros drop out

    expected = autograd_encoder_rows(transcoder, input_acts, pos_idx, feat_idx)
    torch.testing.assert_close(encoders, expected, atol=1e-5, rtol=1e-5)


def test_default_encoders_are_up_rows():
    transcoder, input_acts = make_transcoder("gelu_tanh", "up")
    sparse_acts, encoders = transcoder.encode_sparse(input_acts)
    _, feat_idx = sparse_acts.indices()
    assert torch.equal(encoders, transcoder.W_enc[feat_idx])


def test_no_active_neurons():
    transcoder, input_acts = make_transcoder("gelu_tanh", "relp", activation_threshold=1e6)
    sparse_acts, encoders = transcoder.encode_sparse(input_acts)
    assert sparse_acts._nnz() == 0
    assert encoders.shape == (0, D_MODEL)


@pytest.mark.parametrize("encoders,relp", [("jacobian", True), ("relp", False)])
def test_encoders_must_match_activation_function(encoders, relp):
    act_fn = GatedActivationFunction(torch.randn(D_MLP, D_MODEL), nn.SiLU(), relp=relp)
    with pytest.raises(ValueError, match="needs a GatedActivationFunction"):
        MLPNeuronTranscoder(
            torch.randn(D_MLP, D_MODEL),
            None,
            torch.randn(D_MLP, D_MODEL),
            None,
            act_fn,
            0,
            encoders=encoders,
        )


def test_relp_accepts_activation_functions():
    """TransformerLens passes activation functions, not modules."""
    assert GatedActivationFunction(torch.randn(D_MLP, D_MODEL), F.silu, relp=True).kind == "silu"


@pytest.mark.parametrize("act_fn", [nn.ReLU(), F.gelu], ids=["relu", "gelu_exact"])
def test_relp_rejects_activation_without_frozen_form(act_fn):
    with pytest.raises(ValueError, match="RelP requires"):
        GatedActivationFunction(torch.randn(D_MLP, D_MODEL), act_fn, relp=True)


@pytest.mark.parametrize("act", ACTIVATIONS)
def test_relp_half_rule_conserves_activation(act):
    """With relp and half_rule (and no up bias), encoder row . input = activation.

    row . x = 0.5 * (act(g) * up + up * gate(g) * g) = act(g) * up, since act(g) = g * gate(g).
    """
    transcoder, input_acts = make_transcoder(act, "relp", half_rule=True)
    sparse_acts, encoders = transcoder.encode_sparse(input_acts, zero_positions=slice(0, 0))
    pos_idx, _ = sparse_acts.indices()
    torch.testing.assert_close(
        (encoders * input_acts[pos_idx]).sum(-1), sparse_acts.values(), atol=1e-5, rtol=1e-5
    )


def test_threshold_and_topk():
    transcoder = MLPNeuronTranscoder(
        torch.eye(6), None, torch.zeros(6, 6), None, nn.Identity(), layer_idx=0, activation_topk=3
    )
    x = torch.tensor([[3.0, -1.0, 0.5, 2.0, -4.0, 0.1]])
    assert torch.equal(transcoder.encode(x), torch.tensor([[3.0, 0.0, 0.0, 2.0, -4.0, 0.0]]))

    # the threshold drops |a| <= 1.5 first; top-2 then selects among {3, 2, -4}
    transcoder.activation_threshold = 1.5
    transcoder.activation_topk = 2
    assert torch.equal(transcoder.encode(x), torch.tensor([[3.0, 0.0, 0.0, 0.0, -4.0, 0.0]]))

    # k >= d_transcoder keeps everything
    transcoder.activation_threshold = None
    transcoder.activation_topk = 6
    assert torch.equal(transcoder.encode(x), x)


def check_sparse_matches_dense(transcoder, device):
    """encode_sparse/decode_sparse agree with encode/decode (used by the backend tests)."""
    torch.manual_seed(42)
    x = torch.randn(5, transcoder.d_model, device=device)
    with torch.no_grad():
        dense = transcoder.encode(x)
        dense[0] = 0
        sparse_acts, _ = transcoder.encode_sparse(x, zero_positions=slice(0, 1))
        reconstruction, _ = transcoder.decode_sparse(sparse_acts)
    torch.testing.assert_close(sparse_acts.to_dense(), dense)
    torch.testing.assert_close(reconstruction, transcoder.decode(dense))


def check_activation_paths_agree_with_topk(transcoders, device):
    """encode, encode_sparse and the set-level activation function apply the same top-k
    (the transcoders were built with activation_topk=4; used by the backend tests)."""
    transcoder = transcoders[0]
    torch.manual_seed(0)
    x = torch.randn(5, transcoder.d_model, device=device)
    with torch.no_grad():
        acts = transcoder.encode(x)
        assert ((acts != 0).sum(-1) == 4).all()

        pre_acts = transcoder.encode(x, apply_activation_function=False)
        torch.testing.assert_close(transcoders.apply_activation_function(0, pre_acts), acts)

        sparse_acts, _ = transcoder.encode_sparse(x, zero_positions=slice(0, 0))
        torch.testing.assert_close(sparse_acts.to_dense(), acts)
