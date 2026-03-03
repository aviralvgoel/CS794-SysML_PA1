"""
Part A benchmark:
- total inference time vs prompt length
- per-token inference time vs prompt length
- total inference time vs output length
- per-token inference time vs output length
- peak GPU memory for each run
"""
import csv
import time
from contextlib import nullcontext

import torch
import tiktoken

from model import GPT

# -----------------------------------------------------------------------------
init_from = "gpt2"  # gpt2, gpt2-medium, gpt2-large, gpt2-xl
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
seed = 1337
temperature = 0.8
top_k = 200
num_repeats = 3
force_slow_attention = True
prompt_token_lengths = [8, 16, 32, 64, 128, 256, 512]
output_token_lengths = [16, 32, 64, 128, 256, 512]
fixed_prompt_tokens = 64
fixed_output_tokens = 128
out_csv = "part_a_results.csv"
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
    # Assignment asks to inspect slower/manual attention path.
    for block in model.transformer.h:
        block.attn.flash = False

enc = tiktoken.get_encoding("gpt2")
base_prompt = (
    "Large language models are useful because they can model token distributions "
    "for many natural language tasks. "
)
base_tokens = enc.encode(base_prompt)
if not base_tokens:
    raise RuntimeError("Failed to tokenize base prompt.")


def make_prompt_tensor(num_tokens: int) -> torch.Tensor:
    reps = (num_tokens + len(base_tokens) - 1) // len(base_tokens)
    toks = (base_tokens * reps)[:num_tokens]
    return torch.tensor([toks], dtype=torch.long, device=device)


def measure(prompt_len: int, out_len: int) -> tuple[float, float, float]:
    x = make_prompt_tensor(prompt_len)
    total_times = []
    mem_peaks = []
    with torch.no_grad():
        for _ in range(num_repeats):
            if device_type == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with ctx:
                _ = model.generate(x, out_len, temperature=temperature, top_k=top_k)
            if device_type == "cuda":
                torch.cuda.synchronize()
            t1 = time.perf_counter()
            total_times.append(t1 - t0)
            peak = torch.cuda.max_memory_allocated() / (1024 ** 2) if device_type == "cuda" else 0.0
            mem_peaks.append(peak)
    avg_total = sum(total_times) / len(total_times)
    avg_per_token_ms = (avg_total / out_len) * 1000.0
    avg_mem_mb = sum(mem_peaks) / len(mem_peaks)
    return avg_total, avg_per_token_ms, avg_mem_mb


rows = []
print("\nBenchmark 1/2: vary prompt length (fixed output length)")
for p in prompt_token_lengths:
    total_s, per_tok_ms, mem_mb = measure(p, fixed_output_tokens)
    print(
        f"prompt={p:4d}, output={fixed_output_tokens:4d}, "
        f"total={total_s:.4f}s, per_token={per_tok_ms:.3f}ms, peak_mem={mem_mb:.1f}MB"
    )
    rows.append(
        {
            "experiment": "vary_prompt",
            "prompt_tokens": p,
            "output_tokens": fixed_output_tokens,
            "total_time_s": f"{total_s:.6f}",
            "time_per_output_token_ms": f"{per_tok_ms:.6f}",
            "peak_gpu_mem_mb": f"{mem_mb:.3f}",
        }
    )

print("\nBenchmark 2/2: vary output length (fixed prompt length)")
for o in output_token_lengths:
    total_s, per_tok_ms, mem_mb = measure(fixed_prompt_tokens, o)
    print(
        f"prompt={fixed_prompt_tokens:4d}, output={o:4d}, "
        f"total={total_s:.4f}s, per_token={per_tok_ms:.3f}ms, peak_mem={mem_mb:.1f}MB"
    )
    rows.append(
        {
            "experiment": "vary_output",
            "prompt_tokens": fixed_prompt_tokens,
            "output_tokens": o,
            "total_time_s": f"{total_s:.6f}",
            "time_per_output_token_ms": f"{per_tok_ms:.6f}",
            "peak_gpu_mem_mb": f"{mem_mb:.3f}",
        }
    )

with open(out_csv, "w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(
        f,
        fieldnames=[
            "experiment",
            "prompt_tokens",
            "output_tokens",
            "total_time_s",
            "time_per_output_token_ms",
            "peak_gpu_mem_mb",
        ],
    )
    writer.writeheader()
    writer.writerows(rows)

print(f"\nSaved benchmark table to {out_csv}")
