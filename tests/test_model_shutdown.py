import subprocess
import sys


def test_transformerlens_model_shutdown():
    result = subprocess.run([sys.executable, __file__], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert result.stderr == ""


if __name__ == "__main__":
    import torch

    from circuit_tracer import ReplacementModel
    from circuit_tracer.transcoder import SingleLayerTranscoder, TranscoderSet

    # Keep the model alive until interpreter shutdown.
    cfg = dict(n_layers=1, d_model=8, d_head=8, n_ctx=8, d_vocab=8, act_fn="relu", device="cpu")
    tc = SingleLayerTranscoder(8, 8, torch.nn.ReLU(), 0, device=torch.device("cpu"))
    transcoders = TranscoderSet({0: tc}, "ln2.hook_normalized", "hook_mlp_out")
    model = ReplacementModel.from_config(cfg, transcoders)
