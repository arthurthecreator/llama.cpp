# Dory 2.0 (Looped Hybrid Architecture)

Support for **NVIDIA Nemotron-Labs Dory 2.0** (`dory2` architecture), a looped hybrid language model combining Gated Delta Product (GDP / rectangular Gated Delta Net), dense self-attention, and MLP layers.

## Looped Architecture Overview

Unlike a standard feed-forward stack where each layer executes once per token, Dory 2.0 reuses a shared recurrent block of physical layers **N times** (`dory2.num_loops`, 1 to 4) per forward pass:

- **Shared recurrent weights**: Physical layer weights are mapped across virtual execution layers for each loop iteration, supporting partial GPU offload, multi-GPU placement, and automatic memory fitting.
- **Loop conditioning**: Each iteration receives a conditioning signal encoding loop progress and total loop budget (`build_condition(progress, budget)`).
- **KV cache modes**: Controlled via `dory2.recurrent_kv_cache_mode` (`per_loop` or `last_loop`).
- **Rectangular Gated Delta Net**: Relies on rectangular state support in `GGML_OP_GATED_DELTA_NET` (where `key_size != head_size`).

## Usage

Select the number of loops at runtime with `--override-kv dory2.num_loops=int:<N>` (`N` from `1` to `4`; default is `4`, NVIDIA recommends `2` for a speed/quality balance).

### Interactive / Single-turn CLI

```bash
./build/bin/llama-cli \
  -m /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --override-kv dory2.num_loops=int:2 \
  --jinja --reasoning on \
  -c 32768
```

### OpenAI-compatible Server

```bash
./build/bin/llama-server \
  -m /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --override-kv dory2.num_loops=int:2 \
  --jinja --reasoning on \
  --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0 \
  -c 32768 --port 8080
```

### Non-interactive Completion

```bash
./build/bin/llama-completion \
  -m /path/to/NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf \
  --override-kv dory2.num_loops=int:2 \
  -p "Explain what a looped transformer is." \
  -n 64 --temp 0 --seed 42
```

## Building

`llama.cpp` uses CMake (the legacy `Makefile` is deprecated):

```bash
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target llama-cli llama-completion llama-server
```
