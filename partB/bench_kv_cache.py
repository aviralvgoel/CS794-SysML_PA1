"""
Part B testbench to quantify KV-cache speedup.
Compares generation with and without cache on identical prompts.
"""
import csv
import time
from contextlib import nullcontext

import torch
import tiktoken

from model import GPT

# -----------------------------------------------------------------------------
init_from = "gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
seed = 1337
temperature = 0.8
top_k = 200
num_repeats = 3
force_slow_attention = True
prompt_token_lengths = [32, 64, 128, 256, 512]
output_token_lengths = [64, 128, 256, 384]
out_csv = "part_b_kv_speedup.csv"
exec(open("configurator.py").read())
# -----------------------------------------------------------------------------

torch.manual_seed(seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed(seed)
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
device_type = "cuda" if "cuda" in device else "cpu"
ptdtype = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[dtype]
ctx = nullcontext() if device_type == "cpu" else torch.amp.autocast(device_type=device_type, dtype=ptdtype)

print(f"Loading model: {init_from}")
model = GPT.from_pretrained(init_from, dict(dropout=0.0))
model.eval().to(device)
if force_slow_attention:
    for block in model.transformer.h:
        block.attn.flash = False

enc = tiktoken.get_encoding("gpt2")
base_prompt = (
    "KV caching speeds up autoregressive decoding by reusing keys and values "
    "from previous tokens. "
)
base_tokens = enc.encode(base_prompt)


def make_prompt_tensor(num_tokens: int) -> torch.Tensor:
    reps = (num_tokens + len(base_tokens) - 1) // len(base_tokens)
    toks = (base_tokens * reps)[:num_tokens]
    return torch.tensor([toks], dtype=torch.long, device=device)


def run_once(prompt_len: int, out_len: int, use_cache: bool) -> tuple[float, float]:
    x = make_prompt_tensor(prompt_len)
    with torch.no_grad():
        if device_type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with ctx:
            _ = model.generate(x, out_len, temperature=temperature, top_k=top_k, use_cache=use_cache)
        if device_type == "cuda":
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        peak = torch.cuda.max_memory_allocated() / (1024 ** 2) if device_type == "cuda" else 0.0
    return (t1 - t0), peak


rows = []
print("\nKV cache speedup benchmark")
for p in prompt_token_lengths:
    for o in output_token_lengths:
        no_cache_times, no_cache_mems = [], []
        cache_times, cache_mems = [], []
        for _ in range(num_repeats):
            t, m = run_once(p, o, use_cache=False)
            no_cache_times.append(t)
            no_cache_mems.append(m)
            t, m = run_once(p, o, use_cache=True)
            cache_times.append(t)
            cache_mems.append(m)

        t_no = sum(no_cache_times) / len(no_cache_times)
        t_yes = sum(cache_times) / len(cache_times)
        m_no = sum(no_cache_mems) / len(no_cache_mems)
        m_yes = sum(cache_mems) / len(cache_mems)
        speedup = t_no / t_yes if t_yes > 0 else float("inf")
        print(
            f"prompt={p:4d}, output={o:4d} | "
            f"no_cache={t_no:.4f}s, cache={t_yes:.4f}s, speedup={speedup:.2f}x | "
            f"mem_no={m_no:.1f}MB, mem_cache={m_yes:.1f}MB"
        )
        rows.append(
            {
                "prompt_tokens": p,
                "output_tokens": o,
                "no_cache_total_s": f"{t_no:.6f}",
                "cache_total_s": f"{t_yes:.6f}",
                "speedup_x": f"{speedup:.6f}",
                "no_cache_peak_gpu_mem_mb": f"{m_no:.3f}",
                "cache_peak_gpu_mem_mb": f"{m_yes:.3f}",
            }
        )

with open(out_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "prompt_tokens",
            "output_tokens",
            "no_cache_total_s",
            "cache_total_s",
            "speedup_x",
            "no_cache_peak_gpu_mem_mb",
            "cache_peak_gpu_mem_mb",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved speedup table to {out_csv}")
