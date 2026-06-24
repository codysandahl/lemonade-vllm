#!/usr/bin/env python3
"""
Benchmark sequential vs simultaneous vLLM requests via lemonade.
Shows whether vLLM batch processing improves throughput.

Usage:
    python3 lemonade-vllm-benchmark.py [--model MODEL] [--url URL] [--n N] [--max-tokens N]

Defaults to Qwen3.5-0.8B-FP16-vLLM on localhost:13305.
"""

import argparse
import json
import os
import sys
import threading
import time

import requests
from dotenv import load_dotenv

load_dotenv()

DEFAULT_API_KEY   = os.getenv("DEFAULT_API_KEY", "sk-no-key-required")
LITELLM_URL       = os.getenv("LITELLM_URL")
LITELLM_API_KEY   = os.getenv("LITELLM_API_KEY")

DEFAULT_URL   = "http://localhost:13305/v1"
DEFAULT_MODEL = "Qwen3.5-0.8B-FP16-vLLM"
DEFAULT_N     = 10
DEFAULT_TOKENS = 1000

PROMPTS = [
    "Explain how a transformer neural network works, focusing on the attention mechanism.",
    "What are the key differences between TCP and UDP protocols? Give examples of when each is used.",
    "Describe the main steps of the Agile software development process.",
    "Explain the concept of a hash table and how collision resolution works.",
    "What is the CAP theorem in distributed systems and why does it matter?",
    "Describe how public-key cryptography works in simple terms.",
    "What are the trade-offs between microservices and monolithic architectures?",
    "Explain gradient descent and why learning rate matters.",
]

def chat(url, api_key, model, prompt, max_tokens, result_slot, idx):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "stream": False,
    }
    t0 = time.perf_counter()
    try:
        resp = requests.post(
            f"{url}/chat/completions",
            json=payload,
            headers={"Authorization": "Bearer " + api_key},
            timeout=300,
        )
        resp.raise_for_status()
        data = resp.json()
        elapsed = time.perf_counter() - t0
        usage = data.get("usage", {})
        prompt_tokens     = usage.get("prompt_tokens", 0)
        completion_tokens = usage.get("completion_tokens", 0)
        result_slot[idx] = {
            "idx":     idx + 1,
            "elapsed": elapsed,
            "prompt_tokens":     prompt_tokens,
            "completion_tokens": completion_tokens,
            "tps": completion_tokens / elapsed if elapsed > 0 else 0,
            "error": None,
        }
    except Exception as e:
        elapsed = time.perf_counter() - t0
        result_slot[idx] = {
            "idx": idx + 1, "elapsed": elapsed,
            "prompt_tokens": 0, "completion_tokens": 0, "tps": 0,
            "error": str(e),
        }

def print_results(results, wall_time):
    total_completion = 0
    for r in results:
        if r["error"]:
            print(f"  [{r['idx']}] ERROR: {r['error']}")
        else:
            print(f"  [{r['idx']}] {r['elapsed']:6.2f}s | "
                  f"{r['prompt_tokens']:4d}+{r['completion_tokens']:4d} tok | "
                  f"{r['tps']:6.1f} completion tok/s")
            total_completion += r["completion_tokens"]
    agg_tps = total_completion / wall_time if wall_time > 0 else 0
    print(f"  ── wall {wall_time:.2f}s | {total_completion} completion tokens | "
          f"{agg_tps:.1f} tok/s aggregate")
    return wall_time, total_completion, agg_tps

def run_sequential(url, api_key, model, prompts, max_tokens, label="LEMONADE"):
    print(f"\n{'='*60}")
    print(f"  SEQUENTIAL {label} ({len(prompts)} requests, one at a time)")
    print(f"{'='*60}")
    results = [None] * len(prompts)
    t0 = time.perf_counter()
    for i, prompt in enumerate(prompts):
        chat(url, api_key, model, prompt, max_tokens, results, i)
        r = results[i]
        if r["error"]:
            print(f"  [{r['idx']}] ERROR: {r['error']}")
        else:
            print(f"  [{r['idx']}] {r['elapsed']:6.2f}s | "
                  f"{r['prompt_tokens']:4d}+{r['completion_tokens']:4d} tok | "
                  f"{r['tps']:6.1f} completion tok/s")
    wall = time.perf_counter() - t0
    total = sum(r["completion_tokens"] for r in results if not r["error"])
    agg   = total / wall if wall > 0 else 0
    print(f"  ── wall {wall:.2f}s | {total} completion tokens | {agg:.1f} tok/s aggregate")
    return wall, total, agg

def run_simultaneous(url, api_key, model, prompts, max_tokens, label="LEMONADE"):
    print(f"\n{'='*60}")
    print(f"  SIMULTANEOUS {label} ({len(prompts)} requests, all at once)")
    print(f"{'='*60}")
    results = [None] * len(prompts)
    threads = [
        threading.Thread(target=chat, args=(url, api_key, model, prompts[i], max_tokens, results, i))
        for i in range(len(prompts))
    ]
    t0 = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return print_results(results, wall)

def main():
    parser = argparse.ArgumentParser(description="vLLM sequential vs simultaneous benchmark")
    parser.add_argument("--url",        default=DEFAULT_URL,   help="OpenAI-compat base URL")
    parser.add_argument("--model",      default=DEFAULT_MODEL, help="Model id")
    parser.add_argument("--n",          default=DEFAULT_N,     type=int, help="Number of requests")
    parser.add_argument("--max-tokens", default=DEFAULT_TOKENS, type=int, dest="max_tokens",
                        help="Max completion tokens per request")
    args = parser.parse_args()

    prompts = PROMPTS[:args.n]
    if len(prompts) < args.n:
        # cycle if caller asks for more than we have
        while len(prompts) < args.n:
            prompts += PROMPTS
        prompts = prompts[:args.n]

    print(f"Target : {args.url}")
    print(f"Model  : {args.model}")
    print(f"N      : {args.n} requests  |  max_tokens: {args.max_tokens}")

    # Warm-up: one throw-away request so model is hot
    print("\nWarming up...", end="", flush=True)
    warm = [None]
    chat(args.url, DEFAULT_API_KEY, args.model, "Say hi.", 10, warm, 0)
    if warm[0] and warm[0]["error"]:
        print(f"\nWarm-up failed: {warm[0]['error']}")
        sys.exit(1)
    print(f" done ({warm[0]['elapsed']:.2f}s)\n")

    # run the benchmarks
    seq_wall,  seq_tokens,  seq_tps  = run_sequential(args.url, DEFAULT_API_KEY, args.model, prompts, args.max_tokens)
    sim_wall,  sim_tokens,  sim_tps  = run_simultaneous(args.url, DEFAULT_API_KEY, args.model, prompts, args.max_tokens)
    if LITELLM_API_KEY and LITELLM_URL:
        sim_wall_litellm,  sim_tokens_litellm,  sim_tps_litellm  = run_simultaneous(LITELLM_URL, LITELLM_API_KEY, args.model, prompts, args.max_tokens, label="LITELLM")

    print(f"\n{'='*60}")
    print(f"  SUMMARY")
    print(f"{'='*60}")
    print(f"  {'':20s} {'Wall':>8}  {'Tokens':>8}  {'Agg tok/s':>10}")
    print(f"  {'Sequential':20s} {seq_wall:>7.2f}s  {seq_tokens:>8d}  {seq_tps:>9.1f}")
    print(f"  {'Simultaneous':20s} {sim_wall:>7.2f}s  {sim_tokens:>8d}  {sim_tps:>9.1f}")
    if LITELLM_API_KEY and LITELLM_URL:
        print(f"  {'Simultaneous (LiteLLM)':20s} {sim_wall_litellm:>7.2f}s  {sim_tokens_litellm:>8d}  {sim_tps_litellm:>9.1f}")
    if seq_wall > 0 and sim_wall > 0:
        wall_speedup       = seq_wall / sim_wall
        throughput_speedup = sim_tps / seq_tps if seq_tps > 0 else 0
        print(f"\n  Wall-time speedup  : {wall_speedup:.2f}x")
        print(f"  Throughput speedup : {throughput_speedup:.2f}x")

if __name__ == "__main__":
    main()
