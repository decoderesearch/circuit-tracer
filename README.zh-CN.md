# circuit-tracer

[English](README.md) | 简体中文

本库实现了一套工具，用于利用（跨层）MLP 转码器（transcoder）的特征来寻找电路（circuit），这一思路最初由 [Ameisen 等人 (2025)](https://transformer-circuits.pub/2025/attribution-graphs/methods.html) 和 [Lindsey 等人 (2025)](https://transformer-circuits.pub/2025/attribution-graphs/biology.html) 提出。

我们的库主要完成三项任务。
1. 给定带有预训练转码器的模型，找到电路 / 归因图（attribution graph）；即计算每个非零转码器特征、转码器误差节点以及输入 token 对彼此之间以及输出 logit 的直接影响。
2. 给定归因图，对其进行可视化，并允许你为这些特征添加标注。
3. 利用从归因图中获得的洞察，对模型的转码器特征进行干预；即你可以把特征设为任意值，并观察模型输出的变化。

## 入门
最简单的上手方式之一，是试试我们的[教程 notebook](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb)！

你也可以通过以下三种方式之一来寻找电路并可视化：
1. 在 [Neuronpedia](https://www.neuronpedia.org/gemma-2-2b/graph?slug=gemma-fact-dallas-austin&pinnedIds=27_22605_10%2C20_15589_10%2CE_26865_9%2C21_5943_10%2C23_12237_10%2C20_15589_9%2C16_25_9%2C14_2268_9%2C18_8959_10%2C4_13154_9%2C7_6861_9%2C19_1445_10%2CE_2329_7%2CE_6037_4%2C0_13727_7%2C6_4012_7%2C17_7178_10%2C15_4494_4%2C6_4662_4%2C4_7671_4%2C3_13984_4%2C1_1000_4%2C19_7477_9%2C18_6101_10%2C16_4298_10%2C7_691_10&supernodes=%5B%5B%22state%22%2C%226_4012_7%22%2C%220_13727_7%22%5D%2C%5B%22preposition+followed+by+place+name%22%2C%2219_1445_10%22%2C%2218_6101_10%22%5D%2C%5B%22Texas%22%2C%2220_15589_10%22%2C%2220_15589_9%22%2C%2219_7477_9%22%2C%2216_25_9%22%2C%224_13154_9%22%2C%2214_2268_9%22%2C%227_6861_9%22%5D%2C%5B%22capital+%2F+capital+cities%22%2C%2215_4494_4%22%2C%226_4662_4%22%2C%224_7671_4%22%2C%223_13984_4%22%2C%221_1000_4%22%2C%2221_5943_10%22%2C%2217_7178_10%22%2C%227_691_10%22%2C%2216_4298_10%22%5D%5D&pruningThreshold=0.6&clickedId=21_5943_10&densityThreshold=0.99) 上使用 `circuit-tracer` —— 无需安装！点击 `+ New Graph` 即可创建你自己的图，或通过下拉菜单选择已有的图。
2. 通过 Python 脚本或 Jupyter notebook 运行 `circuit-tracer`。可以先从我们的[教程 notebook](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb)开始。它默认可以在 Colab 上使用免费的 GPU 资源运行——点击 Colab 徽章即可！更多教程见下方的 **Demos** 一节。你也可以在自己的算力上本地运行这些示例 notebook。
3. 通过命令行界面运行 `circuit-tracer`。这只能在你自己的算力上完成。具体方法见 **Command-Line Interface** 一节。

处理 Gemma-2 (2B) 所需的 GPU 资源相对有限；Colab 的 GPU 有 15GB 内存。GPU 内存越多，你就可以减少 offload，并使用更大的 batch size。

目前，无论是通过脚本或 notebook 使用 `circuit-tracer`，还是在 Neuronpedia 上针对 Gemma-2 (2B) 使用，都可以根据你在图中发现的转码器特征对模型进行干预。要在 Neuronpedia 上进行干预，请确保至少固定（pin）一个节点，然后在子图中点击 “Steer”。

### 安装
要安装本库，请使用 `pip install circuit-tracer`！或者你也可以克隆仓库，在仓库目录中运行 `pip install .`。

### 示例（Demos）
我们在 `demos` 文件夹中提供了一些演示，展示如何使用本库。主示例是 [`demos/circuit_tracing_tutorial.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/circuit_tracing_tutorial.ipynb)，它使用 Gemma 2 (2B) 复现了[这篇论文](https://transformer-circuits.pub/2025/attribution-graphs/biology.html)中的两个发现。除 Llama 示例之外，所有示例都可以在 Colab 上运行。

我们还提供了两个简单的归因与干预示例，供想进一步了解如何使用本库的人参考：
- [`demos/attribute_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/attribute_demo.ipynb)：演示如何寻找电路并将其可视化。
- [`demos/attribution_targets_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/attribution_targets_demo.ipynb)：演示如何通过指定归因目标（即你希望归因于其上的特定 logit 或相关量）来寻找电路。
- [`demos/intervention_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/intervention_demo.ipynb)：演示如何对模型进行干预。

最后，我们还提供了一些更深入地挖掘特定的、预先计算并预先标注好的归因图的示例，通过对这些图进行干预来验证标注的正确性：
- [`demos/gemma_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/gemma_demo.ipynb)：探索 Gemma 2 (2B) 的图。
- [`demos/gemma_it_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/gemma_it_demo.ipynb)：探索指令微调版 Gemma 2 (2B) 的图，使用基础模型的转码器。
- [`demos/llama_demo.ipynb`](https://github.com/safety-research/circuit-tracer/blob/main/demos/llama_demo.ipynb)：探索 Llama 3.2 (1B) 的图。Colab 不支持。

我们还为两个模型提供了若干已标注的归因图，可以在它们对应的两个示例 notebook 的顶部找到。

## 用法
### 可用的转码器

**在 HuggingFace 上**

以下转码器可与 `circuit-tracer` 一起使用；这意味着转码器的权重和特征都可用（因此运行可视化服务器时特征会正常加载）。你可以把 HuggingFace 仓库名（例如 `mntss/gemma-scope-transcoders`）作为 `ReplacementModel.from_pretrained` 的 `transcoders` 参数，或作为 CLI 中 `--transcoder_set` 的参数。
- Gemma-2 (2B)：[PLTs](https://huggingface.co/mntss/gemma-scope-transcoders)（源自 [GemmaScope](https://huggingface.co/google/gemma-scope)）以及两种特征数量的 CLT：[426K](https://huggingface.co/mntss/clt-gemma-2-2b-426k) 和 [2.5M](https://huggingface.co/mntss/clt-gemma-2-2b-2.5M)
- Llama-3.2 (1B)：[PLTs](https://huggingface.co/mntss/transcoder-Llama-3.2-1B) 和 [CLTs](https://huggingface.co/mntss/clt-llama-3.2-1b-524k)
- Qwen-3 PLTs：适用于 Qwen-3 [0.6B](https://huggingface.co/mwhanna/qwen3-0.6b-transcoders-lowl0)、[1.7B](https://huggingface.co/mwhanna/qwen3-1.7b-transcoders-lowl0)、[4B](https://huggingface.co/mwhanna/qwen3-4b-transcoders)、[8B](https://huggingface.co/mwhanna/qwen3-8b-transcoders) 和 [14B](https://huggingface.co/mwhanna/qwen3-14b-transcoders-lowl0)
- [GPT-OSS (20B) CLT](https://huggingface.co/mntss/clt-131k)
- Gemma-3 PLTs（源自 [GemmaScope-2](https://huggingface.co/google/gemma-scope-2)）可在[这里找到，覆盖 270M、1B、4B、12B 和 27B 模型，包含 PT 与 IT](https://huggingface.co/collections/mwhanna/gemma-scope-2-transcoders-circuit-tracer)。这些需要使用 `nnsight` 后端。
- Llama 3.1 (8B) Instruct：[TopK PLTs](https://huggingface.co/facebook/crv-8b-instruct-transcoders)

**本地保存的转码器**

本地保存的转码器可以通过 `ReplacementModel.from_pretrained` 加载：把完整的根路径（不是相对路径）作为 `transcoders` 参数传入（例如 `/path/to/local_transcoders/`）。在这种情况下，要启用特征可视化，你必须把可视化服务器指向本地特征数据：把 `serve` 的可选参数 `features_dir` 设为同一个目录，例如：

`serve(data_dir=graph_path, port=port, features_dir='/path/to/local_transcoders/')`

### 选择后端
默认情况下，`circuit-tracer` 会创建一个继承自 `TransformerLens` 的 `HookedTransformer` 类的 `ReplacementModel`。然而，`TransformerLens` 并不支持所有 HuggingFace 模型；它只支持那些在 `TransformerLens` 中实现了的模型。

使用 `backend='nnsight'` 创建 `ReplacementModel` 会得到一个基于 `nnsight`、继承自其 `TransformersModel` 类的 `ReplacementModel`，它支持大多数 HuggingFace 模型。也就是说，你可以用 `ReplacementModel.from_pretrained(model_name, backend='nnsight')` 来创建 `nnsight` 版本的 `ReplacementModel`。但请注意，`nnsight` 后端仍处于实验阶段：速度更慢、内存效率更低，且可能不具备 `TransformerLens` 版本的全部功能。

### 缓存
要使用转码器上的 `lazy_decoder` 和 `lazy_encoder` 选项，转码器必须以 `circuit-tracer` 兼容的格式存储。虽然许多转码器已经以该格式上传到了 HuggingFace，但这需要大量存储空间。现在 `circuit-tracer` 支持改为创建模型的本地缓存，例如：

```python
from circuit_tracer.utils.caching import save_transcoders_to_cache

hf_ref = "mwhanna/gemma-scope-2-27b-pt/transcoder_all/width_262k_l0_small"
cache_dir = "~/.cache/"
save_transcoders_to_cache(hf_ref, cache_dir=cache_dir)
```

你也可以用 `circuit_tracer.utils.caching.empty_cache` 清空缓存。

## 命令行界面（CLI）

统一的 CLI 可以完成寻找并可视化电路的完整三步流程：

### 三步流程
1. **归因（Attribution）**：运行归因算法，找到电路/归因图，计算转码器特征、误差节点、token 与输出 logit 之间的直接影响。
2. **生成图文件**：对归因图进行剪枝，去掉影响较小的节点和边，然后转换为适合可视化的 JSON 格式。
3. **本地服务器**：启动一个本地 Web 服务器，在浏览器中可视化并与图交互。

### 基本用法
要找到电路、创建图文件并启动本地服务器，可以使用以下命令：

```
circuit-tracer attribute --prompt [prompt] --transcoder_set [transcoder_set] --slug [slug] --graph_file_dir [directory] --slug [slug] --graph_file_dir [graph_file_dir] --server
```

它会告诉你服务器正在哪里提供服务（类似于 `localhost:[port]`）。如果你在远程机器上运行该命令，请务必开启端口转发，以便在本地查看图！

### 必需参数
**归因（Attribution）**
- `--prompt` (`-p`)：要分析的输入 prompt
- `--transcoder_set` (`-t`)：用于归因的转码器集合。可选：
  - HuggingFace 仓库 ID（例如 `mntss/gemma-scope-transcoders`、`username/repo-name@revision`）
  - 便捷简称：`gemma`（GemmaScope 转码器）或 `llama`（ReLU 转码器）
  - 本地保存的转码器路径：`/path/to/local_transcoders/`

**生成图文件**

如果你想运行本地 Web 服务器进行可视化，这些参数是必需的：
- `--slug`：本次分析运行的名称/标识
- `--graph_file_dir`：保存 JSON 图文件的目录路径

你也可以保存原始归因图（以便之后在 Python 中加载和使用）：
- `--graph_output_path` (`-o`)：保存原始归因图的路径（`.pt` 文件）

你必须设置 `--slug` 和 `--graph_file_dir`，或者设置 `--graph_output_path`，或者两者都设置！否则 CLI 不会输出任何内容。

**本地服务器**
- `--server`：启动用于图可视化的本地 Web 服务器

### 可选参数

**归因参数：**
- `--model` (`-m`)：模型架构（`gemma` 和 `llama` 预设会自动推断）
- `--max_n_logits`（默认：10）：最多归因的 logit 节点数
- `--desired_logit_prob`（默认：0.95）：前几个 logit 的累积概率阈值
- `--batch_size`（默认：256）：反向传播的 batch size
- `--max_feature_nodes`：特征节点数上限（默认 7500）
- `--dtype`：加载模型/转码器所用的数据类型（可选：`float32/fp32`、`float16/fp16`、`bfloat16/bf16`）
- `--device`：模型/转码器加载到的设备（例如 `cuda`、`cuda:1`、`mps`、`cpu`；默认有 `cuda` 时用 `cuda`，否则用 `cpu`）
- `--offload`：内存优化选项（`cpu`、`disk` 或 `None`）
- `--verbose`：显示详细的进度信息

**图剪枝参数：**
- `--node_threshold`（默认：0.8）：保留累积影响 ≥ 阈值的最少节点数
- `--edge_threshold`（默认：0.98）：保留累积影响 ≥ 阈值的最少边数

**服务器参数：**
- `--port`（默认：8041）：本地服务器的端口
- `--features_dir`（默认：None）：使用本地转码器时，本地服务器所需特征文件所在目录的路径

### 示例

**带可视化的完整流程：**
```
circuit-tracer attribute \
  --prompt "The International Advanced Security Group (IAS" \
  --transcoder_set gemma \
  --slug gemma-demo \
  --graph_file_dir ./graph_files \
  --server
```

**仅归因（保存原始图）：**
```
circuit-tracer attribute \
  --prompt "The capital of France is" \
  --transcoder_set llama \
  --graph_output_path france_capital.pt
```

### 图标注
使用 `--server` 选项时，浏览器会打开一个本地可视化界面。该界面与[原论文](https://transformer-circuits.pub/2025/attribution-graphs/methods.html)中的一致（前端代码见[这里](https://github.com/anthropics/attribution-graphs-frontend)）。
- **选择节点**：点击一个节点。
- **将节点固定/取消固定到子图面板**：Ctrl+点击（Mac 上为 Command+点击）节点。
- **标注节点**：选中节点后，点击窗口右侧的 “Edit” 按钮来编辑其标注。
- **将节点分组**：按住 G 并点击节点，可把它们组合成一个超节点（supernode）。按住 G 并点击超节点旁边的 x，可取消全部分组。
- **标注超节点/节点组**：点击超节点下方的标签即可编辑超节点标注。

## 引用
你可以按如下方式引用本库：
```
@misc{circuit-tracer,
  author = {Hanna, Michael and Piotrowski, Mateusz and Lindsey, Jack and Ameisen, Emmanuel},
  title = {circuit-tracer},
  howpublished = {\url{https://github.com/decoderesearch/circuit-tracer}},
  note = {The first two authors contributed equally and are listed alphabetically.},
  year = {2025}
}
```
或者引用[这里的论文](https://aclanthology.org/2025.blackboxnlp-1.14/)：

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
