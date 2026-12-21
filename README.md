# circuit-tracer

This library implements tools for finding circuits using features from (cross-layer) MLP transcoders, as originally introduced by [Ameisen et al. (2025)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) and [Lindsey et al. (2025)](https://transformer-circuits.pub/2025/attribution-graphs/biology.html).

Our library performs three main tasks. 
1. Given a model with pre-trained transcoders, it finds the circuit / attribution graph; i.e., it computes the direct effect that each non-zero transcoder feature, transcoder error node, and input token has on each other non-zero transcoder feature and output logit.
2. Given an attribution graph, it visualizes this graph and allows you to annotate these features.
3. Enables interventions on a model's transcoder features using the insights gained from the attribution graph; i.e. you can set features to arbitrary values, and observe how model output changes.

## Getting Started
One quick way to start is to try our [tutorial notebook](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb)! 

You can also find circuits and visualize them in one of three ways:
1. Use `circuit-tracer` on [Neuronpedia](https://www.neuronpedia.org/gemma-2-2b/graph?slug=gemma-fact-dallas-austin&pinnedIds=27_22605_10%2C20_15589_10%2CE_26865_9%2C21_5943_10%2C23_12237_10%2C20_15589_9%2C16_25_9%2C14_2268_9%2C18_8959_10%2C4_13154_9%2C7_6861_9%2C19_1445_10%2CE_2329_7%2CE_6037_4%2C0_13727_7%2C6_4012_7%2C17_7178_10%2C15_4494_4%2C6_4662_4%2C4_7671_4%2C3_13984_4%2C1_1000_4%2C19_7477_9%2C18_6101_10%2C16_4298_10%2C7_691_10&supernodes=%5B%5B%22state%22%2C%226_4012_7%22%2C%220_13727_7%22%5D%2C%5B%22preposition+followed+by+place+name%22%2C%2219_1445_10%22%2C%2218_6101_10%22%5D%2C%5B%22Texas%22%2C%2220_15589_10%22%2C%2220_15589_9%22%2C%2219_7477_9%22%2C%2216_25_9%22%2C%224_13154_9%22%2C%2214_2268_9%22%2C%227_6861_9%22%5D%2C%5B%22capital+%2F+capital+cities%22%2C%2215_4494_4%22%2C%226_4662_4%22%2C%224_7671_4%22%2C%223_13984_4%22%2C%221_1000_4%22%2C%2221_5943_10%22%2C%2217_7178_10%22%2C%227_691_10%22%2C%2216_4298_10%22%5D%5D&pruningThreshold=0.6&clickedId=21_5943_10&densityThreshold=0.99) - no installation required! Just click on `+ New Graph` to create your own, or use the drop-down menu to select an existing graph.
2. Run `circuit-tracer` via a Python script or Jupyter notebook. Start with our [tutorial notebook](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb). This will work on Colab with the GPU resources provided for free by default - just click on the Colab badge! Check out the **Demos** section below for more tutorials. You can also run these demo notebooks locally, with your own compute.
3. Run `circuit-tracer` via the command-line interface. This can only be done with your own compute. For more on how to do that, see **Command-Line Interface**. 

Working with Gemma-2 (2B) is possible with relatively limited GPU resources; Colab GPUs have 15GB of RAM. More GPU RAM will allow you to do less offloading, and to use a larger batch size. 

Currently, intervening on models with respect to the transcoder features you discover in your graphs is possible both when using `circuit-tracer` in a script or notebook, or on Neuronpedia for Gemma-2 (2B). To perform interventions on Neuronpedia, ensure at least one node is pinned, then click "Steer" in the subgraph.

### Installation
To install this library, use `pip install circuit-tracer`! Alternatively, you can clone it and run the command  `pip install .` in its directory.

### Demos
We include some demos showing how to use our library in the `demos` folder. The main demo is [`demos/circuit_tracing_tutorial.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb), which replicates two of the findings from [this paper](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) using Gemma 2 (2B). All demos except for the Llama demo can be run on Colab.

We also make two simple demos of attribution and intervention available, for those who want to learn more about how to use the library:
- [`demos/attribute_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/attribute_demo.ipynb): Demonstrates how to find circuits and visualize them. 
- [`demos/attribution_targets_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/attribution_targets_demo.ipynb): Demonstrates how to find circuits by specifying attribution targets, i.e. specific logits (or related quantities) that you wish to attribute from. 
- [`demos/intervention_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/intervention_demo.ipynb): Demonstrates how to perform interventions on models. 

We finally provide demos that dig deeper into specific, pre-computed and pre-annotated attribution graphs, performing interventions to demonstrate the correctness of the annotated graph:
- [`demos/gemma_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/gemma_demo.ipynb): Explores graphs from Gemma 2 (2B).
- [`demos/gemma_it_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/gemma_it_demo.ipynb): Explores graphs from instruction-tuned Gemma 2 (2B), using transcoders from the base model.
- [`demos/llama_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/llama_demo.ipynb): Explores graphs from Llama 3.2 (1B). Not supported on Colab.

We also provide a number of annotated attribution graphs for both models, which can be found at the top of their two demo notebooks.

## Usage
### Available Transcoders

**On HuggingFace**

The following transcoders are available for use with `circuit-tracer`; this means that the transcoder weights and features are both available (so features will load properly when you run the visualization server). You can use the HuggingFace repo name (e.g. `mntss/gemma-scope-transcoders`) as the `transcoders` argument of `ReplacementModel.from_pretrained`, or as the argument of `--transcoder_set` in the CLI. 
- Gemma-2 (2B): [PLTs](https://huggingface.co/mntss/gemma-scope-transcoders) (originally from [GemmaScope](https://huggingface.co/google/gemma-scope)) and CLTs with 2 feature counts: [426K](https://huggingface.co/mntss/clt-gemma-2-2b-426k) and [2.5M](https://huggingface.co/mntss/clt-gemma-2-2b-2.5M)
- Llama-3.2 (1B): [PLTs](https://huggingface.co/mntss/transcoder-Llama-3.2-1B) and [CLTs](https://huggingface.co/mntss/clt-llama-3.2-1b-524k)
- Qwen-3 PLTs: for Qwen-3 [0.6B](https://huggingface.co/mwhanna/qwen3-0.6b-transcoders-lowl0), [1.7B](https://huggingface.co/mwhanna/qwen3-1.7b-transcoders-lowl0), [4B](https://huggingface.co/mwhanna/qwen3-4b-transcoders), [8B](https://huggingface.co/mwhanna/qwen3-8b-transcoders), and [14B](https://huggingface.co/mwhanna/qwen3-14b-transcoders-lowl0)
- [GPT-OSS (20B) CLT](https://huggingface.co/mntss/clt-131k)
- Gemma-3 PLTs (originally from [GemmaScope-2](https://huggingface.co/google/gemma-scope-2)) can be found [here for models of size 270M, 1B, 4B, 12B, and 27B, PT and IT](https://huggingface.co/collections/mwhanna/gemma-scope-2-transcoders-circuit-tracer). These require using the `nnsight` backend.
- Llama 3.1 (8B) Instruct: [TopK PLTs](https://huggingface.co/facebook/crv-8b-instruct-transcoders)

**Locally Saved Transcoders**

Locally saved transcoders can be loaded by using `ReplacementModel.from_pretrained` and including the full root path (not relative path) as the `transcoders` argument (e.g. `/path/to/local_transcoders/`). To enable feature visualizations in this case, you must direct the visualization server to the local feature data by setting the optional `features_dir` argument in `serve` to the same directory; for example: 

`serve(data_dir=graph_path, port=port, features_dir='/path/to/local_transcoders/')`

### MLP Neurons
Instead of a trained transcoder, a model's own MLP neurons can be the graph's features: pass an `MLPNeuronConfig` where a transcoder set goes.

```python
from circuit_tracer import ReplacementModel
from circuit_tracer.transcoder import MLPNeuronConfig

model = ReplacementModel.from_pretrained_and_transcoders(
    "meta-llama/Llama-3.2-1B",
    MLPNeuronConfig(activation_topk=64, activation_threshold=None, scan_name="/path/to/features"),
)
```

The reconstruction is exact (without thresholding, error nodes are zero). Things to know:
- `activation_topk` / `activation_threshold` choose which active neurons become graph-node candidates; both must be given (`None` disables either). Prefer `activation_topk`: activation scales differ between models and layers.
- `encoders` sets what the edges into a neuron explain. The default (`None`) is `"relp"` for gated MLPs: the [RelP](https://arxiv.org/abs/2508.21258) rows (activation derivative frozen at the gate value, halved) sum to the activation itself, so incoming edges have the neuron's sign. `"up"` (the default for ungated MLPs, and the only option there) uses the up-projection rows; for gated MLPs its incoming edges explain the up projection, whose sign is opposite to the activation's wherever the gate value is negative. `"jacobian"` uses exact local Jacobian rows.
- Neurons activate with both signs. `create_graph_files(..., split_signs=True)` (CLI: `--split_signs`) writes a negative node as the negated neuron, index `neuron + d_mlp`, with its activation and incoming edges negated, so the frontend shows the examples of its negative side (see Feature Examples).
- Neuron graphs keep many more nodes than transcoder graphs. With the default pruning (`node_threshold=0.8`, `edge_threshold=0.98`), 7B-model graphs reached 190-418 MB, too large for the browser; `0.5` / `0.95` gave a few hundred neurons (1.7-4.3 MB).
- `create_graph_files` needs a scan name: set `scan_name` in the config (a path starting with `/` for local features).
- A `config.yaml` with `model_kind: mlp` (keys: `activation_topk` / `activation_threshold`, optionally `encoders`, `half_rule`, `scan_name`, `model_name`) can stand in for a transcoder set, as a Hugging Face repo or a local folder; a local folder's absolute path is then the default scan name.

### Feature Examples
The frontend shows each feature's max-activating contexts and the tokens its decoder promotes. Where it reads them is decided by the graph's scan name: a Hugging Face repo id (`repo` or `repo//subfolder@revision`) loads them from that repo's `features/` folder; a path starting with `/` loads them from the local server's `features_dir`.

`circuit_tracer.utils.feature_cache.build_feature_cache` writes them for any `ReplacementModel` (transcoders, cross-layer transcoders or MLP neurons) in that format: `index.json.gz` plus one `layer_<L>.bin` per layer. It makes one pass over a token stream and keeps, per feature, the top-k contexts with the activations around each peak, the activation frequency, and the top/bottom logits of the decoder. Features with both signs (MLP neurons) get a second record at `index + d_mlp` for the negative side, matching `split_signs`. `features` limits it to chosen features (`graph_scope` reads them from graph files).

```python
from circuit_tracer.utils.feature_cache import build_feature_cache, token_batches

batches = token_batches(model.tokenizer, texts, seq_len=128, batch_size=32, n_tokens=20_000_000)
build_feature_cache(model, batches, "/path/to/features")
```

From the CLI: `circuit-tracer features --transcoder_set /path/to/neurons --output_dir /path/to/neurons --texts docs.jsonl` (or `--dataset HuggingFaceFW/fineweb`, which needs `datasets`). Writing into the folder that holds the `config.yaml` makes it the scan name and the `features_dir` at once. As a measure of cost: all 131,072 neurons of Llama-3.2-1B (both signs), over 200k tokens, took 8 minutes on one H200 and 2.2 GB; at that token count, writing the records takes most of the time, not the forward pass (about 32k tokens/s).

### Choosing a Backend
By default, `circuit-tracer` creates a `ReplacementModel` that inherits from the `TransformerLens` `HookedTransformer` class. However, `TransformerLens` does not support all HuggingFace models; it only supports those implemented in `TransformerLens`. 

Creating a `ReplacementModel` with `backend='nnsight'` will create an `nnsight`-backed `ReplacementModel` that inherits from its `TransformersModel` class; this supports most HuggingFace models. That is, you can create an `nnsight` `ReplacementModel` using `ReplacementModel.from_pretrained(model_name, backend='nnsight')`. Note, however, that the `nnsight` backend is still experimental: it is slower and less memory-efficient, and may not provide all of the functionality of the `TransformerLens` version.

### Caching
In order to use the `lazy_decoder` and `lazy_encoder` options on transcoders, they must be stored in `circuit-tracer`-compatible format. While many transcoders have been uploaded in that format to HuggingFace, this requires large amounts of storage. `circuit-tracer` now supports instead creating a local cache of models, by calling e.g.

```python
from circuit_tracer.utils.caching import save_transcoders_to_cache

hf_ref = "mwhanna/gemma-scope-2-27b-pt/transcoder_all/width_262k_l0_small"
cache_dir = "~/.cache/"
save_transcoders_to_cache(hf_ref, cache_dir=cache_dir)
```

You can also empty the cache using `circuit_tracer.utils.caching.empty_cache`.

## Command-Line Interface

The unified CLI performs the complete 3-step process for finding and visualizing circuits:

### 3-Step Process
1. **Attribution**: Runs the attribution algorithm to find the circuit/attribution graph, computing direct effects between transcoder features, error nodes, tokens, and output logits.
2. **Graph File Creation**: Prunes the attribution graph to remove low-effect nodes and edges, then converts it to JSON format suitable for visualization.
3. **Local Server**: Starts a local web server to visualize and interact with the graph in your browser.

### Basic Usage
To find a circuit, create the graph files, and start up a local server, use the command:

```
circuit-tracer attribute --prompt [prompt] --transcoder_set [transcoder_set] --slug [slug] --graph_file_dir [directory] --slug [slug] --graph_file_dir [graph_file_dir] --server
```

It will tell you where the server is serving (something like `localhost:[port]`). If you run this command on a remote machine, make sure to enable port forwarding, so you can see the graphs locally!

### Mandatory Arguments
**Attribution**
- `--prompt` (`-p`): The input prompt to analyze
- `--transcoder_set` (`-t`): The set of transcoders to use for attribution. Options:
  - HuggingFace repository ID (e.g., `mntss/gemma-scope-transcoders`, `username/repo-name@revision`)
  - Convenience shortcuts: `gemma` (GemmaScope transcoders) or `llama` (ReLU transcoders)
  - Path to locally saved transcoders: `/path/to/local_transcoders/`

**Graph File Creation**

These are required if you want to run a local web server for visualization:
- `--slug`: A name/identifier for your analysis run
- `--graph_file_dir`: Directory path where JSON graph files will be saved

You can also save the raw attribution graph (to be loaded and used in Python later):
- `--graph_output_path` (`-o`): Path to save the raw attribution graph (`.pt` file)

You must set `--slug` and `--graph_file_dir`, or `--graph_output_path`, or both! Otherwise the CLI will output nothing.

**Local Server**
- `--server`: Start a local web server for graph visualization

### Optional Arguments

**Attribution Parameters:**
- `--model` (`-m`): Model architecture (auto-inferred for `gemma` and `llama` presets)
- `--max_n_logits` (default: 10): Maximum number of logit nodes to attribute from
- `--desired_logit_prob` (default: 0.95): Cumulative probability threshold for top logits
- `--batch_size` (default: 256): Batch size for backward passes
- `--max_feature_nodes`: Maximum number of feature nodes (defaults to 7500)
- `--dtype`: Datatype in which to load the model / transcoders (allowed: `float32/fp32`, `float16/fp16`, `bfloat16/bf16`)
- `--device`: Device to load the model / transcoders on (e.g. `cuda`, `cuda:1`, `mps`, `cpu`; defaults to `cuda` if available, else `cpu`)
- `--offload`: Memory optimization option (`cpu`, `disk`, or `None`)
- `--verbose`: Display detailed progress information

**Graph Pruning Parameters:**
- `--node_threshold` (default: 0.8): Keeps minimum nodes with cumulative influence ≥ threshold
- `--edge_threshold` (default: 0.98): Keeps minimum edges with cumulative influence ≥ threshold
- `--split_signs`: Write negatively activating features as their negated feature (for MLP neurons; see MLP Neurons)

**Server Parameters:**
- `--port` (default: 8041): Port for the local server
- `--features_dir` (default: None): Path to the directory containing feature files for local server, if using local transcoders

### Examples

**Complete workflow with visualization:**
```
circuit-tracer attribute \
  --prompt "The International Advanced Security Group (IAS" \
  --transcoder_set gemma \
  --slug gemma-demo \
  --graph_file_dir ./graph_files \
  --server
```

**Attribution only (save raw graph):**
```
circuit-tracer attribute \
  --prompt "The capital of France is" \
  --transcoder_set llama \
  --graph_output_path france_capital.pt
```

### Graph Annotation
When using the `--server` option, your browser will open to a local visualization interface. The interface is the same as in [the original papers](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) (frontend available [here](https://github.com/anthropics/attribution-graphs-frontend)).
- **Select a node**: Click on a node.
- **Pin / unpin a node to subgraph pane**: Ctrl+click/Command+click the node.
- **Annotate a node**: Click on the "Edit" button on the right side of the window while a node is selected to edit its annotation.
- **Group nodes**: Hold G and click on nodes to group them together into a supernode. Hold G and click on the x next to a supernode to ungroup all of them.
- **Annotate supernode / node group**: click on the label below the supernode to edit the supernode annotation.

## Cite
You can cite this library as follows:
```
@misc{circuit-tracer,
  author = {Hanna, Michael and Piotrowski, Mateusz and Lindsey, Jack and Ameisen, Emmanuel},
  title = {circuit-tracer},
  howpublished = {\url{https://github.com/decoderesearch/circuit-tracer}},
  note = {The first two authors contributed equally and are listed alphabetically.},
  year = {2025}
}
```
or cite the paper [here](https://aclanthology.org/2025.blackboxnlp-1.14/) as 

```
@inproceedings{hanna-etal-2025-circuit,
    title = "Circuit-Tracer: A New Library for Finding Feature Circuits",
    author = "Hanna, Michael and Piotrowski, Mateusz and Lindsey, Jack and Ameisen, Emmanuel",
    editor = "Belinkov, Yonatan and Mueller, Aaron and Kim, Najoung and Mohebbi, Hosein and Chen, Hanjie and Arad, Dana and Sarti, Gabriele",
    booktitle = "Proceedings of the 8th {B}lackbox{NLP} Workshop: Analyzing and Interpreting Neural Networks for {NLP}",
    month = nov,
    year = "2025",
    address = "Suzhou, China",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2025.blackboxnlp-1.14/",
    doi = "10.18653/v1/2025.blackboxnlp-1.14",
    pages = "239--249",
    ISBN = "979-8-89176-346-3",
}
```
