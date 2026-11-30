# nano-infer

A small PyTorch inference engine for Llama and Qwen2 models: safetensors weight
loading, KV-cached generation, top-k/top-p/temperature sampling, streaming
output, and a command-line interface.

## Setup

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync                # runtime dependencies
uv sync --extra dev    # plus pytest and transformers (for the tests)
```

Get a model into a local directory (needs `config.json`, `tokenizer.json`,
`tokenizer_config.json` and `*.safetensors`; `generation_config.json` is
optional). For example:

```bash
uv run hf download Qwen/Qwen2.5-0.5B-Instruct --local-dir model_files/qwen2.5_0.5B-instruct
```

Supported `model_type` values are `llama` and `qwen2`. The `model` argument
below can also be a Hugging Face repo ID, which is downloaded to the Hugging Face
cache.

## Command line

Run `uv run python -m nano_infer <command> <model> [options]` (`python main.py`
works too).

**Interactive chat** (keeps history; `/reset` clears it, `/exit` or Ctrl-D quits):

```bash
uv run python -m nano_infer chat model_files/qwen2.5_0.5B-instruct
uv run python -m nano_infer chat model_files/qwen2.5_0.5B-instruct --system "Answer briefly."
```

**One chat message, then exit:**

```bash
uv run python -m nano_infer chat model_files/qwen2.5_0.5B-instruct -m "Say hello."
```

**Raw text completion** (prompt as an argument, or piped through stdin):

```bash
uv run python -m nano_infer complete model_files/qwen2.5_0.5B-instruct "Hello, my name is"
echo "Once upon a time" | uv run python -m nano_infer complete model_files/qwen2.5_0.5B-instruct
```

Options (both commands):

| Option | Default | Meaning |
| --- | --- | --- |
| `--device` | `auto` | `cpu`, `mps`, `cuda`, or `auto` (CUDA, then Apple GPU, then CPU) |
| `--dtype` | `bfloat16` | `bfloat16`, `float16`, or `float32` |
| `--max-new-tokens` | `256` | Maximum tokens to generate |
| `--temperature` | from `generation_config.json` | `0` is greedy |
| `--top-k` | from `generation_config.json` | `0` disables |
| `--top-p` | from `generation_config.json` | `1` disables |
| `--seed` | none | Makes sampling reproducible |
| `--prefill-chunk-size` | `512` | Prompt tokens processed per forward pass |
| `--memory-report [PATH]` | off | Print a memory report at exit, or write it to `PATH` (see below) |

If the model directory's `generation_config.json` enables sampling, its
temperature, top-k and top-p are the defaults; otherwise decoding is greedy.
Flags always override. In chat, the oldest exchanges are dropped when the
conversation would exceed the model's context window. Repetition penalties from
`generation_config.json` are not applied. Progress messages go to stderr, so
stdout contains only the model output.

## Python API

```python
from nano_infer.engine import Engine
from nano_infer.sampler import Sampler

engine = Engine.from_pretrained("model_files/qwen2.5_0.5B-instruct")
prompt = engine.tokenizer.apply_chat_template(
    [{"role": "user", "content": "Explain what a KV cache does."}]
)

# Chat templates already contain their special tokens.
print(engine.generate(prompt, max_new_tokens=64, add_special_tokens=False))

sampler = Sampler(temperature=0.7, top_k=20, top_p=0.8)
for chunk in engine.stream(prompt, max_new_tokens=64, sampler=sampler, add_special_tokens=False):
    print(chunk, end="", flush=True)
```

`Engine.from_pretrained` accepts a local model directory or a Hugging Face model
ID. It defaults to CPU and `torch.bfloat16`; pass `device` and `dtype` to change
them. Generation returns only the continuation, stops at any configured EOS
token, and defaults to greedy decoding. Supply a `Sampler` for temperature,
top-k, and top-p sampling; pass a device-matched `torch.Generator` to make
sampling reproducible. `top_k=0` and `top_p=1.0` disable their respective filters, and
`temperature=0` selects the most likely token. Other settings from a model's
`generation_config.json`, such as repetition penalties, are not applied.

For already-tokenized prompts, `Engine.generate_tokens` yields generated token
IDs. Each request gets a fresh KV cache, and long prompts are prefilled in
chunks (adjustable with `prefill_chunk_size`). Prompts must be nonempty and the
requested prompt plus continuation must fit the model's context length.

## Memory profiling

Add `--memory-report` to any command to print a memory report to stderr when it
exits (for chat, it covers the whole session). Pass a path to write it to a file
instead, as JSON if the path ends in `.json`:

```bash
uv run python -m nano_infer complete model_files/qwen2.5_0.5B-instruct "Hello" --dtype float32 --memory-report
uv run python -m nano_infer chat model_files/qwen2.5_0.5B-instruct -m "Hi" --memory-report memory.json
```

The report lists the precision, the number of requests, prompt and generated
tokens, and the prefill and decode forward passes. It also shows the peak
tracked memory and the phase where it happened (prefill, decode or sampling),
plus the peak KV cache (allocated and filled). For each part it gives the dtypes
seen, the size at the overall peak, its own peak, and the total bytes allocated
over the run:

| Part | What it covers |
| --- | --- |
| Model weights | Parameters and buffers (tied weights counted once) |
| KV cache | The preallocated key/value buffers |
| Activations | Outputs of model sub-modules (projections, norms, blocks) |
| Temporary tensors | Other intermediates in the forward pass (RoPE, casts, masks, residual sums) |
| Logits | The model output and the engine's copy of the last position |
| Sampling | Sampler workspace and token-id tensors |

Every tensor storage created during generation is tracked until it is freed,
the same way on CPU, MPS and CUDA. Workspaces inside fused kernels (such as
attention) and allocator overhead are not visible at this level. The
device-reported line covers them: allocator peaks on CUDA and MPS, and the
process peak RSS (including model loading) on CPU. Profiling adds per-operation
Python overhead, so do not use it for speed measurements. From Python:

```python
from nano_infer.profiler import MemoryProfiler

with MemoryProfiler(engine) as profiler:
    engine.generate(prompt, max_new_tokens=64)
print(profiler.report().format())  # or .to_dict()
```

## Shortcuts

A `Makefile` wraps the common commands. Each target calls a script in `tasks/`,
which can also be run directly.

| Command | What it does |
| --- | --- |
| `make setup` | `uv sync --locked --extra dev` |
| `make test` | Run the test suite (`make test ARGS=tests/test_sampler.py` for one file) |
| `make chat` | Interactive chat with `MODEL` (default `model_files/qwen2.5_0.5B-instruct`) |
| `make complete PROMPT="Hello"` | Raw completion; omit `PROMPT` to read stdin |
| `make download-model` | Download `MODEL_REPO` (default `Qwen/Qwen2.5-0.5B-Instruct`) into `MODEL` |
| `make clean` | Remove `__pycache__` and `.pytest_cache` |

Pass extra CLI options with `ARGS`, e.g. `make chat ARGS="--temperature 0.7"`.

## Tests

Run `uv run --locked --extra dev python -m pytest -q` to install the development
dependencies and run the tests. Tests that need the Qwen checkpoint use the local
`model_files/qwen2.5_0.5B-instruct` directory and skip if it is absent; they do
not download model files.