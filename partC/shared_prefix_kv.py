"""
Part C: shared-prefix KV reuse across a prompt batch.
This script compares:
1) independent prompt processing (per prompt generate with KV cache only)
2) shared-prefix processing (reusing prefix KV cache across prompts)
"""
import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import tiktoken

from model import GPT

# -----------------------------------------------------------------------------
init_from = "gpt2"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = "bfloat16" if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else "float16"
seed = 1337
temperature = 0.0  # greedy for stable correctness checks
top_k = 200
max_new_tokens = 64
force_slow_attention = True
exec(open("configurator.py").read())
# -----------------------------------------------------------------------------


@dataclass
class TrieNode:
    children: dict[int, "TrieNode"] = field(default_factory=dict)
    past_kv: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    depth: int = 0


class PrefixKVCache:
    def __init__(self):
        self.root = TrieNode(depth=0)

    def longest_prefix(self, tokens: list[int]):
        node = self.root
        i = 0
        while i < len(tokens) and tokens[i] in node.children:
            node = node.children[tokens[i]]
            i += 1
        return node, i


def sample_next(logits: torch.Tensor, temperature: float, top_k: int | None):
    logits = logits[:, -1, :]
    if temperature == 0.0:
        return torch.argmax(logits, dim=-1, keepdim=True)
    logits = logits / temperature
    if top_k is not None:
        v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
        logits[logits < v[:, [-1]]] = -float("Inf")
    probs = torch.softmax(logits, dim=-1)
    return torch.multinomial(probs, num_samples=1)


def run_shared_batch(model, prompts_tokens, max_new_tokens, ctx):
    trie = PrefixKVCache()
    outputs = []
    reuse_tokens = 0
    fresh_tokens = 0
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        with ctx:
            for tokens in prompts_tokens:
                node, prefix_len = trie.longest_prefix(tokens)
                past = node.past_kv
                reuse_tokens += prefix_len
                fresh_tokens += len(tokens) - prefix_len

                cur_node = node
                logits = None
                for tok in tokens[prefix_len:]:
                    x = torch.tensor([[tok]], dtype=torch.long, device=device)
                    logits, _, past = model(x, past_kv=past, use_cache=True)
                    nxt = TrieNode(depth=cur_node.depth + 1, past_kv=past)
                    cur_node.children[tok] = nxt
                    cur_node = nxt

                if logits is None:
                    # Full prompt reused; run one step on final prompt token to get logits.
                    x = torch.tensor([[tokens[-1]]], dtype=torch.long, device=device)
                    prev = None if past is None else model._truncate_past_kv(past, past[0][0].size(2) - 1)
                    logits, _, past = model(x, past_kv=prev, use_cache=True)
                    cur_node.past_kv = past

                generated = list(tokens)
                for _ in range(max_new_tokens):
                    idx_next = sample_next(logits, temperature=temperature, top_k=top_k)
                    next_tok = idx_next.item()
                    generated.append(next_tok)
                    logits, _, past = model(idx_next, past_kv=past, use_cache=True)
                outputs.append(generated)
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    return outputs, (t1 - t0), peak_mb, reuse_tokens, fresh_tokens


def run_independent_batch(model, prompts_tokens, max_new_tokens, ctx):
    outputs = []
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.no_grad():
        with ctx:
            for tokens in prompts_tokens:
                x = torch.tensor([tokens], dtype=torch.long, device=device)
                y = model.generate(x, max_new_tokens=max_new_tokens, temperature=temperature, top_k=top_k, use_cache=True)
                outputs.append(y[0].tolist())
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    t1 = time.perf_counter()
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2) if torch.cuda.is_available() else 0.0
    return outputs, (t1 - t0), peak_mb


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
prompts = [
    "You are a helpful assistant. Summarize this user request: explain kv cache in transformers.",
    "You are a helpful assistant. Summarize this user request: explain rotary embeddings simply.",
    "You are a helpful assistant. Summarize this user request: explain attention masks in decoding.",
    "You are a helpful assistant. List 3 reasons why kv caching helps with long generation.",
]
prompts_tokens = [enc.encode(p) for p in prompts]

ind_out, ind_t, ind_mem = run_independent_batch(model, prompts_tokens, max_new_tokens, ctx)
shared_out, shared_t, shared_mem, reused, fresh = run_shared_batch(model, prompts_tokens, max_new_tokens, ctx)

same = ind_out == shared_out
speedup = ind_t / shared_t if shared_t > 0 else float("inf")

print("\nPart C shared-prefix KV cache benchmark")
print(f"batch_size={len(prompts_tokens)}, max_new_tokens={max_new_tokens}")
print(f"independent_time={ind_t:.4f}s, shared_prefix_time={shared_t:.4f}s, speedup={speedup:.2f}x")
print(f"independent_peak_mem={ind_mem:.1f}MB, shared_prefix_peak_mem={shared_mem:.1f}MB")
print(f"prefix_reused_tokens={reused}, prefix_fresh_tokens={fresh}")
print(f"output_match={same}")
