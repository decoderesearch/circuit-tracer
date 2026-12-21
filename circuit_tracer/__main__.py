import argparse
import logging
import os
import time
import warnings


def main():
    # Configure logging
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    parser = argparse.ArgumentParser(
        description="CLI for attribution, graph file creation, and server hosting.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Create subparsers
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    subparsers.required = True

    # Attribution subcommand
    attr_parser = subparsers.add_parser("attribute", help="Run attribution analysis on a prompt")

    # Arguments from attribute_batch.py
    attr_parser.add_argument(
        "-m",
        "--model",
        type=str,
        help=("Model architecture to use for attribution. Can be inferred from transcoder config."),
    )
    attr_parser.add_argument(
        "-t",
        "--transcoder_set",
        required=True,
        help=(
            "HuggingFace repository ID containing transcoders "
            "(e.g. username/repo-name, username/repo-name@revision)."
        ),
    )
    attr_parser.add_argument("-p", "--prompt", required=True, help="Input prompt text to analyze.")
    attr_parser.add_argument(
        "-o",
        "--graph_output_path",
        help=(
            "Path where to save the attribution graph (.pt file). Required if not "
            "creating graph files."
        ),
    )
    attr_parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "bfloat16", "float16", "fp32", "bf16", "fp16"],
        default="float32",
        help="Data type for model weights (default: float32).",
    )
    attr_parser.add_argument(
        "--device",
        type=str,
        default=None,
        help=(
            "Device to load the model and transcoders on (e.g. cuda, cuda:1, mps, cpu). "
            "Defaults to cuda if available, else cpu."
        ),
    )
    attr_parser.add_argument(
        "--max_n_logits", type=int, default=10, help="Maximum number of logit nodes."
    )
    attr_parser.add_argument(
        "--desired_logit_prob",
        type=float,
        default=0.95,
        help="Cumulative probability threshold for top logits.",
    )
    attr_parser.add_argument(
        "--batch_size", type=int, default=256, help="Batch size for backward passes."
    )
    attr_parser.add_argument(
        "--offload",
        choices=["cpu", "disk", None],
        default=None,
        help="Offload model parameters to save memory.",
    )
    attr_parser.add_argument(
        "--max_feature_nodes",
        type=int,
        default=7500,
        help="Maximum number of feature nodes.",
    )
    attr_parser.add_argument("--verbose", action="store_true", help="Display progress information.")
    attr_parser.add_argument(
        "--lazy-encoder",
        action="store_true",
        help="Enable lazy loading for encoder weights to save memory.",
    )
    attr_parser.add_argument(
        "--lazy-decoder",
        action="store_true",
        default=True,
        help="Enable lazy loading for decoder weights to save memory (default: True).",
    )
    attr_parser.add_argument(
        "--backend",
        type=str,
        choices=["transformerlens", "nnsight"],
        default="transformerlens",
        help="Backend to use for the replacement model (default: transformerlens).",
    )

    # Arguments for graph creation
    attr_parser.add_argument(
        "--slug",
        type=str,
        help=(
            "Slug for the model metadata (used for graph files). Required if creating "
            "graph files or starting server."
        ),
    )
    attr_parser.add_argument(
        "--graph_file_dir",
        type=str,
        help=(
            "Path to save the output JSON graph files, and also used as data dir for "
            "server. Required if creating graph files or starting server."
        ),
    )
    attr_parser.add_argument(
        "--node_threshold",
        type=float,
        default=0.8,
        help="Node threshold for pruning graph files.",
    )
    attr_parser.add_argument(
        "--edge_threshold",
        type=float,
        default=0.98,
        help="Edge threshold for pruning graph files.",
    )

    # Server arguments
    attr_parser.add_argument(
        "--split_signs",
        action="store_true",
        help=(
            "Write each negatively activating feature as its negated feature (index + d_mlp), so "
            "the frontend shows its negative-side examples. For MLP-neuron graphs."
        ),
    )
    attr_parser.add_argument(
        "--server",
        action="store_true",
        help="Start a local server to visualize graphs after processing.",
    )
    attr_parser.add_argument("--port", type=int, default=8041, help="Port for the local server.")
    attr_parser.add_argument(
        "--features_dir",
        type=str,
        default=None,
        help="Path to the directory containing feature files for local server, if using local transcoders (default: None)",
    )

    # Start-server subcommand
    server_parser = subparsers.add_parser(
        "start-server", help="Start a local server to visualize existing graphs"
    )
    server_parser.add_argument(
        "--graph_file_dir",
        type=str,
        required=True,
        help="Path to the directory containing graph JSON files.",
    )
    server_parser.add_argument(
        "--features_dir",
        type=str,
        default=None,
        help="Path to the directory containing feature files for local server, if using local transcoders (default: None)",
    )
    server_parser.add_argument("--port", type=int, default=8041, help="Port for the local server.")

    # Feature-examples subcommand
    feat_parser = subparsers.add_parser(
        "features",
        help="Build feature examples (max-activating contexts, logits) for the frontend",
    )
    feat_parser.add_argument(
        "-t", "--transcoder_set", required=True, help="Transcoders (HF repo, local path or alias)."
    )
    feat_parser.add_argument(
        "-m", "--model", type=str, help="Model; else from the transcoder config."
    )
    feat_parser.add_argument(
        "-o", "--output_dir", required=True, help="Where to write the features."
    )
    feat_parser.add_argument(
        "--texts", type=str, help="Text source: a .txt file (one document per line) or .jsonl."
    )
    feat_parser.add_argument(
        "--dataset", type=str, help="Text source: a Hugging Face dataset (needs `datasets`)."
    )
    feat_parser.add_argument("--dataset_config", type=str, default=None)
    feat_parser.add_argument("--dataset_split", type=str, default="train")
    feat_parser.add_argument("--text_column", type=str, default="text")
    feat_parser.add_argument("--n_tokens", type=int, default=10_000_000)
    feat_parser.add_argument("--seq_len", type=int, default=128)
    feat_parser.add_argument("--batch_size", type=int, default=32)
    feat_parser.add_argument(
        "--top_k", type=int, default=20, help="Contexts per feature (and sign)."
    )
    feat_parser.add_argument(
        "--context", type=int, nargs=2, default=(16, 8), help="Tokens before and after the peak."
    )
    feat_parser.add_argument(
        "--scope_graph_files",
        type=str,
        nargs="*",
        default=None,
        help="Only cache the features in these frontend graph files.",
    )
    feat_parser.add_argument(
        "--dtype",
        type=str,
        choices=["float32", "bfloat16", "float16", "fp32", "bf16", "fp16"],
        default="bfloat16",
    )
    feat_parser.add_argument("--device", type=str, default=None)
    feat_parser.add_argument(
        "--backend", type=str, choices=["transformerlens", "nnsight"], default="transformerlens"
    )

    args = parser.parse_args()

    if args.command == "attribute":
        run_attribution(args, attr_parser)
    if args.command == "features":
        run_features(args, feat_parser)
    if args.command == "start-server" or getattr(args, "server", False):
        run_server(args)


def run_attribution(args, parser):
    # Check if one of slug/graph_file_dir is provided but not the other
    if bool(args.slug) != bool(args.graph_file_dir):
        which_one = "slug" if args.slug else "graph_file_dir"
        missing_one = "graph_file_dir" if args.slug else "slug"
        warnings.warn(
            (
                f"You provided --{which_one} but not --{missing_one}. Both are required "
                "for creating graph files."
            ),
            UserWarning,
        )

    # Determine if we're creating graph files
    create_graph_files_enabled = args.slug is not None and args.graph_file_dir is not None

    # Validate arguments
    if args.server and (not args.slug or not args.graph_file_dir):
        parser.error("Both --slug and --graph_file_dir are required when using --server")

    if not create_graph_files_enabled and not args.graph_output_path:
        parser.error(
            "--graph_output_path is required when not creating graph files "
            "(--slug and --graph_file_dir)"
        )

    # Ensure graph output directory exists if needed
    if create_graph_files_enabled:
        assert isinstance(args.graph_file_dir, str)
        os.makedirs(args.graph_file_dir, exist_ok=True)

    import torch

    dtype = args.dtype
    # Convert short dtype string to long dtype string
    dtype_mapping = {
        "fp32": "float32",
        "bf16": "bfloat16",
        "fp16": "float16",
    }
    if dtype in dtype_mapping:
        dtype = dtype_mapping[dtype]
    dtype = getattr(torch, dtype)

    device = None
    if args.device is not None:
        try:
            device = torch.device(args.device)
        except RuntimeError:
            parser.error(f"--device: invalid device string {args.device!r}")

    # Run attribution
    logging.info(f"Generating attribution graph for model: {args.model}")
    logging.info(f"Loading model with dtype: {dtype}")
    if device is not None:
        logging.info(f"Loading model on device: {device}")
    logging.info(f'Input prompt: "{args.prompt}"')
    if args.graph_output_path:
        logging.info(f"Output will be saved to: {args.graph_output_path}")
    logging.info(
        f"Including logits with cumulative probability >= {args.desired_logit_prob} "
        f"(max {args.max_n_logits})"
    )
    logging.info(f"Using batch size of {args.batch_size} for backward passes")

    from circuit_tracer import ReplacementModel, attribute
    from circuit_tracer.utils.create_graph_files import create_graph_files
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

    transcoder, config = load_transcoder_from_hub(
        args.transcoder_set,
        device=device,
        dtype=dtype,
        lazy_encoder=args.lazy_encoder,
        lazy_decoder=args.lazy_decoder,
    )
    args.model = args.model or config.get("model_name", None)
    if not args.model:
        parser.error("--model must be specified when not provided in transcoder config")

    model_instance = ReplacementModel.from_pretrained_and_transcoders(
        args.model, transcoder, device=device, dtype=dtype, backend=args.backend
    )

    logging.info("Running attribution...")
    graph = attribute(
        prompt=args.prompt,
        model=model_instance,  # type:ignore
        max_n_logits=args.max_n_logits,
        desired_logit_prob=args.desired_logit_prob,
        batch_size=args.batch_size,
        verbose=args.verbose,
        offload=args.offload,
        max_feature_nodes=args.max_feature_nodes,
    )

    # Save to file if output path specified
    if args.graph_output_path:
        logging.info(f"Saving graph to {args.graph_output_path}")
        graph.to_pt(args.graph_output_path)

    # Create graph files if both slug and graph_file_dir are provided
    if create_graph_files_enabled:
        assert isinstance(args.slug, str)
        logging.info(f"Creating graph files with slug: {args.slug}")
        create_graph_files(
            graph_or_path=graph,  # Use the graph object directly
            slug=args.slug,
            scan_name=None,  # No scan_name argument needed
            output_path=args.graph_file_dir,
            node_threshold=args.node_threshold,
            edge_threshold=args.edge_threshold,
            device=device,
            split_signs=args.split_signs,
        )
        logging.info(f"Graph JSON files written to {args.graph_file_dir}")


def _texts(args, parser):
    if bool(args.texts) == bool(args.dataset):
        parser.error("give exactly one of --texts and --dataset")
    if args.texts:
        import json

        with open(args.texts) as f:
            for line in f:
                if line.strip():
                    yield (
                        json.loads(line)[args.text_column]
                        if args.texts.endswith(".jsonl")
                        else line
                    )
        return
    try:
        from datasets import load_dataset
    except ImportError as e:
        raise SystemExit("--dataset needs the `datasets` package (pip install datasets)") from e
    dataset = load_dataset(
        args.dataset, args.dataset_config, split=args.dataset_split, streaming=True
    )
    for row in dataset:
        yield row[args.text_column]  # type: ignore


def run_features(args, parser):
    import torch

    from circuit_tracer import ReplacementModel
    from circuit_tracer.utils.feature_cache import build_feature_cache, graph_scope, token_batches
    from circuit_tracer.utils.hf_utils import load_transcoder_from_hub

    short = {"fp32": "float32", "bf16": "bfloat16", "fp16": "float16"}
    dtype_name = str(short.get(args.dtype, args.dtype))
    dtype = getattr(torch, dtype_name)
    device = torch.device(args.device) if args.device else None
    transcoder, config = load_transcoder_from_hub(args.transcoder_set, device=device, dtype=dtype)
    args.model = args.model or config.get("model_name", None)
    if not args.model:
        parser.error("--model must be specified when not provided in transcoder config")
    model = ReplacementModel.from_pretrained_and_transcoders(
        args.model, transcoder, device=device, dtype=dtype, backend=args.backend
    )
    features = None
    if args.scope_graph_files:
        if not getattr(model.transcoders, "uses_model_mlps", False):
            parser.error("--scope_graph_files is only implemented for MLP neurons")
        d_mlp = model.cfg.d_mlp
        assert d_mlp is not None
        features = graph_scope(args.scope_graph_files, d_mlp)
    batches = token_batches(
        model.tokenizer, _texts(args, parser), args.seq_len, args.batch_size, args.n_tokens
    )
    build_feature_cache(
        model,  # type: ignore
        batches,
        args.output_dir,
        features=features,
        top_k=args.top_k,
        context=tuple(args.context),
    )
    logging.info(f"Feature examples written to {args.output_dir}")


def run_server(args):
    from circuit_tracer.frontend.local_server import serve

    logging.info(f"Starting server on port {args.port}...")
    logging.info(f"Serving data from: {os.path.abspath(args.graph_file_dir)}")
    if args.features_dir:
        if not os.path.isdir(args.features_dir):
            raise ValueError(f"features_dir does not exist: {args.features_dir}")
        logging.info(f"Using features directory: {os.path.abspath(args.features_dir)}")
    server = serve(data_dir=args.graph_file_dir, port=args.port, features_dir=args.features_dir)
    try:
        logging.info("Press Ctrl+C to stop the server.")
        while True:
            time.sleep(1)  # Keep the main thread alive
    except KeyboardInterrupt:
        logging.info("Stopping server...")
        server.stop()


if __name__ == "__main__":
    main()
