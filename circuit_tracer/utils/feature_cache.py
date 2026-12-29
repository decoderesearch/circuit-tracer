"""Build feature examples for the circuit-tracer frontend from any ReplacementModel.

For every feature of the model's transcoders (or a chosen subset) this collects, in one pass
over a token stream, the top-k activating contexts with the feature's activations around each
peak, the activation frequency, and the tokens the feature's decoder promotes and suppresses
(through the unembedding; norm scales are left out). It writes them in the binary format the
frontend reads:

    <output_dir>/index.json.gz   {"version", "format", "signed", "n_features",
                                  "<layer>": {"filename", "offsets"}, ...}
    <output_dir>/layer_<L>.bin   records back to back; each is a 4-byte little-endian length
                                 followed by gzip-compressed JSON (frontend.feature_models.Model)

`offsets` has one entry per feature index plus one; a feature without a record has an empty
range. Graphs whose scan name starts with "/" load features from a local server started with
`features_dir=<output_dir>`; a Hugging Face repo with this folder as `features/` serves
graphs whose scan name is the repo id.

Signed features (MLP neurons, whose activations take both signs) get two records: index f
(the positive side) and f + n_features (the negated feature: its most negative contexts, sign
flipped, and the top and bottom logits swapped). This matches
create_graph_files(split_signs=True), which points negative nodes at f + n_features.

quantile_values and histogram are written empty (not computed).
"""

from __future__ import annotations

import gzip
import json
import logging
import struct
import time
from collections.abc import Iterable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from circuit_tracer.replacement_model.replacement_model_nnsight import NNSightReplacementModel
    from circuit_tracer.replacement_model.replacement_model_transformerlens import (
        TransformerLensReplacementModel,
    )

logger = logging.getLogger(__name__)

FORMAT_VERSION = "1.0"
FORMAT = "variable_chunks"


def token_batches(
    tokenizer, texts: Iterable[str], seq_len: int, batch_size: int, n_tokens: int | None = None
) -> Iterator[torch.Tensor]:
    """(batch_size, seq_len) token batches: the first seq_len tokens of each text that has at
    least that many (shorter texts are skipped), until n_tokens tokens."""
    batch, total = [], 0
    for text in texts:
        ids = tokenizer(text, truncation=True, max_length=seq_len)["input_ids"]
        if len(ids) < seq_len:
            continue
        batch.append(ids)
        if len(batch) == batch_size:
            yield torch.tensor(batch)
            total += batch_size * seq_len
            batch = []
            if n_tokens is not None and total >= n_tokens:
                return
    if batch:
        yield torch.tensor(batch)


def _transcoders(model):
    transcoders = model.transcoders
    return getattr(transcoders, "_module", transcoders)  # nnsight wraps modules in an Envoy


def _mlp_inputs(model, tokens: torch.Tensor) -> list[torch.Tensor]:
    """The transcoders' inputs at every layer, (batch, pos, d_model) each."""
    if model.backend == "transformerlens":
        names = [
            f"blocks.{layer}.{model.feature_input_hook}" for layer in range(model.cfg.n_layers)
        ]
        wanted = set(names)
        _, cache = model.run_with_cache(tokens, names_filter=lambda name: name in wanted)
        return [cache[name] for name in names]
    from nnsight import save

    inputs = []  # assigned outside the trace: nnsight runs the trace body separately
    with model.trace(tokens):
        for loc in model.feature_input_locs:
            inputs.append(save(loc.output))  # type: ignore
    return inputs


def _activations(transcoders, x: torch.Tensor, layer: int) -> torch.Tensor:
    """Feature activations at one layer, without the graph-node thresholding of MLP neurons."""
    pre_acts = transcoders.encode_layer(x, layer, apply_activation_function=False)
    if getattr(transcoders, "uses_model_mlps", False):
        return transcoders[layer].activation_function(pre_acts)
    return transcoders.apply_activation_function(layer, pre_acts)


def _decoder_vectors(transcoders, layer: int, features: torch.Tensor) -> torch.Tensor:
    vectors = transcoders._get_decoder_vectors(layer, features)
    if vectors.ndim == 3:  # cross-layer transcoder: (features, output layers, d_model)
        vectors = vectors.sum(1)
    return vectors


def _unembedding(model) -> torch.Tensor:
    """(d_model, vocab)."""
    if model.backend == "transformerlens":
        return model.W_U
    return model.unembed_weight.T  # type: ignore


class _TopK:
    """Running top-k contexts per feature and sign, with activation windows."""

    def __init__(self, features, k, left, right, signs, device):
        self.idx = torch.as_tensor(features, device=device)
        n, w = len(self.idx), left + 1 + right
        self.k, self.left, self.right, self.signs = k, left, right, signs
        self.vals = torch.full((signs, n, k), -float("inf"), device=device)
        self.seq = torch.zeros((signs, n, k), dtype=torch.long, device=device)
        self.pos = torch.zeros((signs, n, k), dtype=torch.long, device=device)
        self.win = torch.zeros((signs, n, k, w), device=device)
        self.counts = torch.zeros((signs, n), dtype=torch.long, device=device)

    def update(self, acts, seq_offset, zero_positions, chunk):
        # acts: (batch, pos, d_transcoder)
        a_all = acts[..., self.idx].float()
        a_all[:, zero_positions] = 0
        B, S, n = a_all.shape
        excluded = torch.zeros(S, dtype=torch.bool, device=a_all.device)
        excluded[zero_positions] = True
        offsets = torch.arange(self.left + 1 + self.right, device=a_all.device)
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            a = a_all[..., sl]
            padded = torch.nn.functional.pad(a, (0, 0, self.left, self.right))
            for sign in range(self.signs):
                x = a if sign == 0 else -a
                self.counts[sign, sl] += (x > 0).sum((0, 1))
                x = x.masked_fill(excluded[None, :, None], -float("inf"))
                v, flat = x.reshape(B * S, -1).T.topk(min(self.k, B * S), dim=1)
                b, p = flat // S, flat % S
                feature = torch.arange(a.shape[-1], device=a.device)[:, None, None]
                win = padded[b[..., None], p[..., None] + offsets, feature]
                if sign == 1:
                    win = -win
                top, j = torch.cat([self.vals[sign, sl], v], 1).topk(self.k, dim=1)
                self.vals[sign, sl] = top
                self.seq[sign, sl] = torch.cat([self.seq[sign, sl], b + seq_offset], 1).gather(1, j)
                self.pos[sign, sl] = torch.cat([self.pos[sign, sl], p], 1).gather(1, j)
                self.win[sign, sl] = torch.cat([self.win[sign, sl], win], 1).gather(
                    1, j[..., None].expand(-1, -1, win.shape[-1])
                )


def _pack(record: dict[str, Any]) -> bytes:
    data = gzip.compress(json.dumps(record).encode(), compresslevel=6, mtime=0)
    return struct.pack("<I", len(data)) + data


@torch.no_grad()
def build_feature_cache(
    model: NNSightReplacementModel | TransformerLensReplacementModel,
    tokens: Iterable[torch.Tensor],
    output_dir: str | Path,
    features: Mapping[int, Sequence[int]] | None = None,
    top_k: int = 20,
    context: tuple[int, int] = (16, 8),
    n_logits: int = 10,
    zero_positions: slice = slice(0, 1),
    signed: bool | None = None,
    transcoder_id: str | None = None,
    chunk_size: int = 4096,
) -> None:
    """Write feature examples for `model`'s transcoders to `output_dir` (see the module docstring).

    Args:
        model: a ReplacementModel (either backend), with any transcoders or MLP neurons.
        tokens: (batch, pos) token batches, e.g. from token_batches(). The whole stream is
            kept on the CPU to cut the contexts.
        output_dir: where index.json.gz and layer_<L>.bin are written.
        features: {layer: feature indices} to cache; None caches every feature.
        top_k: contexts kept per feature (and per sign).
        context: (tokens before, tokens after) the peak in each context.
        n_logits: top and bottom logits per feature.
        zero_positions: positions excluded as peaks and zeroed in the contexts (the BOS, by
            default).
        signed: write a negated-side record per feature (index + n_features). None: on for
            MLP neurons, off for transcoders.
        transcoder_id: written into each record; defaults to the transcoders' scan name.
        chunk_size: features processed at once in the top-k update (memory).
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    transcoders = _transcoders(model)
    signed = getattr(transcoders, "uses_model_mlps", False) if signed is None else signed
    signs = 2 if signed else 1
    n_layers = model.cfg.n_layers
    device = model.device if model.backend == "nnsight" else model.cfg.device
    transcoder_id = transcoder_id or str(getattr(transcoders, "scan_name", None) or "")
    left, right = context

    trackers: dict[int, _TopK] = {}
    n_features = None
    kept = []
    start_time = time.time()
    n_seqs = 0
    for batch in tokens:
        batch = batch.long()
        kept.append(batch.cpu())
        inputs = _mlp_inputs(model, batch.to(device))
        for layer in range(n_layers):
            acts = _activations(transcoders, inputs[layer], layer)
            if n_features is None:
                n_features = acts.shape[-1]
            if layer not in trackers:
                scope = range(n_features) if features is None else features.get(layer, [])
                if len(scope) == 0:
                    continue
                trackers[layer] = _TopK(list(scope), top_k, left, right, signs, acts.device)
            trackers[layer].update(acts, n_seqs, zero_positions, chunk_size)
        n_seqs += batch.shape[0]
        logger.info(
            f"{n_seqs} sequences, {n_seqs * batch.shape[1] / (time.time() - start_time):,.0f} tokens/s"
        )
    if n_features is None:
        raise ValueError("no token batches")
    all_tokens = torch.cat(kept).numpy()
    n_tokens = all_tokens.size - all_tokens.shape[0] * len(
        range(all_tokens.shape[1])[zero_positions]
    )

    tokenizer = model.tokenizer
    assert tokenizer is not None
    token_str: dict[int, str] = {}

    def decode(ids):
        out = []
        for t in ids:
            s = token_str.get(t)
            if s is None:  # decode each token id once
                s = token_str[t] = str(tokenizer.decode([t]))
            out.append(s)
        return out

    W_U = _unembedding(model).float()
    index: dict[str, Any] = {
        "version": FORMAT_VERSION,
        "format": FORMAT,
        "signed": signed,
        "n_features": n_features,
    }
    seq_len = all_tokens.shape[1]
    for layer in range(n_layers):
        filename = f"layer_{layer}.bin"
        offsets = [0] * (signs * n_features + 1)
        records: dict[int, dict[str, Any]] = {}
        tr = trackers.get(layer)
        if tr is not None:
            top_ids, bottom_ids = [], []
            for start in range(0, len(tr.idx), 1024):
                dec = _decoder_vectors(transcoders, layer, tr.idx[start : start + 1024]).float()
                logits = dec @ W_U.to(dec.device)
                top_ids += logits.topk(n_logits, dim=1).indices.tolist()
                bottom_ids += (-logits).topk(n_logits, dim=1).indices.tolist()
            # numpy once per layer: per-example tensor indexing dominates the write time
            vals, seq, pos = (x.cpu().numpy() for x in (tr.vals, tr.seq, tr.pos))
            win = tr.win.cpu().numpy().round(4)
            counts = tr.counts.cpu().numpy()
            for slot, feature in enumerate(tr.idx.tolist()):
                sides = []
                for sign in range(signs):
                    examples = []
                    for k in range(top_k):
                        if not vals[sign, slot, k] > 0:  # also -inf (fewer than top_k contexts)
                            continue
                        s, p = int(seq[sign, slot, k]), int(pos[sign, slot, k])
                        lo, hi = max(0, p - left), min(seq_len, p + right + 1)
                        acts = win[sign, slot, k, lo - (p - left) : hi - (p - left)]
                        examples.append(
                            {
                                "tokens": decode(all_tokens[s, lo:hi].tolist()),
                                "tokens_acts_list": acts.tolist(),
                                "train_token_ind": p - lo,
                                "is_repeated_datapoint": False,
                            }
                        )
                    sides.append(examples)
                top, bottom = decode(top_ids[slot]), decode(bottom_ids[slot])
                for sign in range(signs):
                    act_max = float(vals[sign, slot, 0]) if sides[sign] else 0.0
                    if sign == 0:
                        quantiles = [{"quantile_name": "Top activations", "examples": sides[0]}]
                        if signed:
                            quantiles.append(
                                {
                                    "quantile_name": "Most negative activations (sign flipped)",
                                    "examples": sides[1],
                                }
                            )
                    else:
                        quantiles = [
                            {
                                "quantile_name": "Most negative activations (sign flipped)",
                                "examples": sides[1],
                            },
                            {"quantile_name": "Top positive activations", "examples": sides[0]},
                        ]
                    records[feature + sign * n_features] = {
                        "transcoder_id": transcoder_id,
                        "index": feature + sign * n_features,
                        "examples_quantiles": quantiles,
                        "top_logits": bottom if sign else top,
                        "bottom_logits": top if sign else bottom,
                        "act_min": 0.0,
                        "act_max": act_max if act_max > 0 else 1.0,
                        "quantile_values": [],
                        "histogram": [],
                        "activation_frequency": int(counts[sign, slot]) / n_tokens,
                    }
        with open(output_dir / filename, "wb") as f:
            position = 0
            for i in range(signs * n_features):
                offsets[i] = position
                if i in records:
                    data = _pack(records[i])
                    f.write(data)
                    position += len(data)
            offsets[signs * n_features] = position
        index[str(layer)] = {"filename": filename, "offsets": offsets}
        logger.info(f"layer {layer}: {len(records)} records, {position / 1e6:.1f} MB")
    with gzip.open(output_dir / "index.json.gz", "wt") as f:
        json.dump(index, f)


def load_feature(features_dir: str | Path, layer: int, index: int) -> dict[str, Any] | None:
    """Read one record written by build_feature_cache (None if the feature has none)."""
    features_dir = Path(features_dir)
    with gzip.open(features_dir / "index.json.gz", "rt") as f:
        entry = json.load(f)[str(layer)]
    start, end = entry["offsets"][index], entry["offsets"][index + 1]
    if end == start:
        return None
    with open(features_dir / entry["filename"], "rb") as f:
        f.seek(start)
        raw = f.read(end - start)
    (length,) = struct.unpack("<I", raw[:4])
    return json.loads(gzip.decompress(raw[4 : 4 + length]))


def graph_scope(graph_files: Iterable[str | Path], n_features: int) -> dict[int, list[int]]:
    """{layer: feature indices} of the feature nodes in frontend graph files; with split_signs,
    a negated node (index >= n_features) counts as its feature."""
    scope: dict[int, set[int]] = {}
    for path in graph_files:
        graph = json.loads(Path(path).read_text())
        for node in graph["nodes"]:
            if node.get("feature_type") != "cross layer transcoder":
                continue
            layer, feature, _ = map(int, node["node_id"].split("_"))
            scope.setdefault(layer, set()).add(feature % n_features)
    return {layer: sorted(features) for layer, features in scope.items()}
