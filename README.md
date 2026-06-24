# Lemonade vLLM: Qwen3.5 FP16 Setup and Benchmark

How to configure and run the built-in `Qwen3.5-*B-FP16-vLLM` models on lemonade with the ROCm vLLM backend, including the GPU memory fix required on Strix Halo (96 GiB UMA) and a sequential-vs-simultaneous throughput benchmark.

---

## Models

These are **built-in** catalog entries — no `user_models.json` entry needed.

| Model id | Checkpoint | Size |
|----------|------------|------|
| `Qwen3.5-0.8B-FP16-vLLM` | `Qwen/Qwen3.5-0.8B` | 1.77 GiB |
| `Qwen3.5-4B-FP16-vLLM`   | `Qwen/Qwen3.5-4B`   | 9.34 GiB |
| `Qwen3.5-9B-FP16-vLLM`   | `Qwen/Qwen3.5-9B`   | 19.3 GiB |

Both the 0.8B and 4B have `max_position_embeddings: 262144` (256k tokens) in their `text_config`.

Pull:

```bash
lemonade pull Qwen3.5-0.8B-FP16-vLLM
lemonade pull Qwen3.5-4B-FP16-vLLM
```

---

## Required configuration

### Problem: GPU memory utilization too high

On this host (Strix Halo, 96 GiB BIOS UMA), the vLLM default `gpu_memory_utilization=0.92` demands **88.3 GiB** on startup:

```
ValueError: Free memory on device cuda:0 (76.45/96.0 GiB) on startup
is less than desired GPU memory utilization (0.92, 88.32 GiB).
```

~20 GiB is already consumed by the desktop environment, display driver, and ROCm runtime before vLLM starts. The default leaves no headroom.

### Fix: `recipe_options.json`

Add entries for each vLLM model in `/var/lib/lemonade/.cache/lemonade/recipe_options.json`:

```json
{
  "builtin.Qwen3.5-0.8B-FP16-vLLM": {
    "ctx_size": 8192,
    "vllm_args": "--gpu-memory-utilization 0.78 --max-num-seqs 10"
  },
  "builtin.Qwen3.5-4B-FP16-vLLM": {
    "ctx_size": 32768,
    "vllm_args": "--gpu-memory-utilization 0.78 --max-num-seqs 5"
  }
}
```

Then restart the service:

```bash
sudo systemctl restart lemond
```

### Why these values

| Parameter | Value | Reason |
|-----------|-------|--------|
| `--gpu-memory-utilization` | `0.78` | 0.78 × 96 GiB = 74.9 GiB — fits within the ~76.5 GiB that is actually free at daemon startup. The default 0.92 (88.3 GiB) always fails on this host due to ~20 GiB of system VRAM usage. |
| `--max-num-seqs` | `5-10` | Find the point of diminishing returns for simultaneous requests on your machine and your workload. 5-10 worked best in my testing. |
| `ctx_size` (0.8B) | `8192` | Conservative limit for a small fast-inference model. The model supports 256k natively; smaller context reduces KV cache reservation and speeds cold start. |
| `ctx_size` (4B) | `32768` | Balanced — enough for long coding/chat sessions without reserving excessive KV cache memory. |

> If you see the same error on a different host, calculate: `(free_vram_at_boot / total_vram) × 0.95` and round down to two decimal places. That is your safe `gpu_memory_utilization` ceiling.

---

## Sequential vs simultaneous throughput benchmark

Script: [`lemonade-vllm-benchmark.py`](lemonade-vllm-benchmark.py)

```bash
python3 lemonade-vllm-benchmark.py                          # default: 0.8B, 10 requests, 1000 tok
python3 lemonade-vllm-benchmark.py --model Qwen3.5-4B-FP16-vLLM --max-tokens 400
```

### What it measures

- **Sequential**: requests sent one at a time, each waits for the previous to finish.
- **Simultaneous**: requests sent all at once using threads. vLLM's continuous batching processes them together.
- If you set `LITELLM_URL` and `LITELLM_API_KEY` it will run the simultaneous requests through LiteLLM in addition to Lemonade Server for comparison.
- Metrics: per-request latency, completion tokens/second, and aggregate wall-time throughput.

### Results (Qwen3.5-0.8B-FP16-vLLM, 5 × 250 max tokens)

**Hardware:** Strix Halo, 96 GiB UMA, ROCm 7.12, vLLM 0.20.1

| | Wall time | Completion tokens | Aggregate tok/s |
|---|---|---|---|
| Sequential   | 13.07 s | 1250 | 95.6  |
| Simultaneous |  4.18 s | 1250 | 299.3 |
| **Speedup**  | **3.13×** | — | **3.13×** |

Individual request detail:

**Sequential**

| Req | Time | Tokens | Tok/s |
|-----|------|--------|-------|
| 1 | 2.80 s | 250 | 89.2 |
| 2 | 2.59 s | 250 | 96.5 |
| 3 | 2.58 s | 250 | 97.1 |
| 4 | 2.56 s | 250 | 97.5 |
| 5 | 2.54 s | 250 | 98.4 |

**Simultaneous**

| Req | Time | Tokens | Tok/s |
|-----|------|--------|-------|
| 1–5 | 4.17 s | 250 ea. | ~60.0 ea. |

### Interpretation

vLLM's continuous batching processes all 5 requests in parallel on the GPU. Each individual request is slower (60 tok/s vs 95–98 tok/s sequential) because GPU compute is shared, but wall-clock time drops from 13 s to 4 s. The GPU is doing **3× more total work per second**.

This is the primary use case for vLLM over llama.cpp: **multi-user or pipeline scenarios** where multiple requests arrive concurrently. For single-user interactive use, llama.cpp with ROCm typically delivers higher per-request throughput and lower first-token latency.

---

## Troubleshooting

| Symptom | Check |
|---------|-------|
| `vllm-server process has terminated with exit code: 1` | `journalctl -u lemond -n 100 --no-pager \| grep -E "Error\|ValueError"` — usually the memory error above |
| `Engine core initialization failed` | Same memory error; lower `gpu_memory_utilization` |
| Recipe options ignored | Key must be `builtin.ModelName` not bare `ModelName` |
| Slow first load (~4 min for 4B) | Normal — FP16 weights load from disk to VRAM; subsequent loads from same session are faster |
| Model not listed | `lemonade list` — confirm downloaded; check `disable_model_filtering` in `config.json` |
