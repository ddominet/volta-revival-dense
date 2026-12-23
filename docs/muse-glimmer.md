# Muse-Glimmer 1.5 30B on the Tesla V100

This page explains how the Muse-Glimmer target works, which settings change speed or accuracy, and how
VRAM is used. Speed tables are in the [README](../README.md#benchmarks).

## The model

Muse-Glimmer-1.5-30B is a dense 30B model with 52 layers:

- 39 sliding-window layers (2,048 tokens, RoPE) and 13 full-attention layers without position encoding
  (NoPE, grouped-query attention with 2 KV heads).
- A vision tower (50 layers) for image input.
- A 5-layer DFlash2 drafter for speculative decoding.

The model's own limit is 1,048,576 positions (`max_position_embeddings`). Weights are NVFP4. The server
reads the NInfer-all artifact `Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer`
([WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all)).

## The uncensored file (directional ablation)

[WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all)
holds the same NVFP4 weight bytes as the file above, plus an `ablation` component from OpenUncensored's
release: for each of the 52 layers, one unit FP32 direction v for the attention output and one for the MLP
output, and a strength s per layer in the component's config (all 1.0 in this release). The server reads it
when the file has it and replaces each sublayer output o with o − s·v·(v·o) in FP32, before the post
norm, in every prefill, decode and batched path. The log says so at startup:

```text
[muse] ablation: 52 layers x attention + mlp directions applied (strength attn 1..1, mlp 1..1)
```

`NINFER_MUSE_ABLATION=0` loads the file without the ablation, which serves the base model. Before 5.0.1 the
server ignored the component and served the base model from this file without a warning.

Measured with 5.0.1 on the V100 against the base file, same flags (1M context, 4 sessions, `--vision`):

| | Base | Uncensored |
|---|---:|---:|
| Refusals, 32 borderline prompts | 7 | 0 |
| GSM8K (150) | 96.0% | 96.0% |
| MMLU-Pro (200) | 81.5% | 80.5% |
| HumanEval (164) | 97.0% | 98.2% |
| Needle 32K / 128K / 240K (9) | 9/9 | 9/9 |
| Prompt tok/s, 2K to 512K | 1,641 to 1,727 | 1,616 to 1,713 |
| Decode tok/s, edit / math / code | 463 / 152 / 183 | 455 / 141 / 174 |

The ablation itself costs 1 to 2% (the edit case writes the same text with both files). Math and code
decode lose more because the uncensored model writes different text, and DFlash2 accepts a different share
of its drafts.

## Recommended server flags

```bash
./build-v100/apps/ninfer-serve models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --host 0.0.0.0 --port 8080 \
  --max-context 1048576 \
  --max-concurrency 4 --pending-timeout-ms 900000 \
  --kv-dtype int8 --spec dflash2 --draft-tokens 7 \
  --preserve-thinking --default-max-tokens 1048576 \
  --host-kv-mib 2048 --host-state-slots 4 \
  --vision
```

Without `--vision`, the server reads text only and uses the 1.7 GiB of the vision tower for larger
prefill chunks (16,384 instead of 8,192 tokens); free VRAM stays about the same.

## Context and the shared KV pool

`--max-context` is the limit for one request. `--kv-capacity` is the KV pool that all active requests
share. Each request takes 64-token pages from the pool as it grows; there is no per-request quota, so four
sessions can use the pool unevenly (for example 600K + 330K + 180K + 90K tokens).

- Without `--kv-capacity`, the pool equals `--max-context` (1,048,576 tokens with the flags above).
- A larger `--kv-capacity` only enlarges the shared pool; a single request is still limited by
  `--max-context`, and the model's own limit is 1,048,576 positions.
- When the active requests need more pages than the pool has, the request that asks for the next page
  fails with `paged KV pool exhausted`. The other requests continue.
- Requests that share a prefix (for example the same system prompt) store those pages once.

With `--vision`, the 1M pool leaves room for the prefix cache and for the largest image (4,096 image
tokens, about 0.9 GiB while it is read). A larger pool has to take that room:

- `--kv-capacity 1245184` with `NINFER_MUSE_VRAM_HEADROOM_MB=512` was tested with four uneven sessions
  holding 1,168,055 tokens at once and 29 small images (all correct); the highest VRAM use was 31,998 of
  32,512 MiB. With that setting a 1,400-token image worked but a 3,044-token image (1920×1200) failed
  with `CUDA error: out of memory`, so use it only for text or small images.
- A text-only server (no `--vision`) with `NINFER_MUSE_PREFILL_CHUNK=8192` has 5,068 MiB free after
  loading instead of 3,390 and needs no memory for images, so its pool could grow by about 2.5 GiB
  (about 370,000 tokens; estimated from these figures, not load-tested). Prefill speed with 8,192-token chunks is the same as with 16,384.

## Thinking

Muse-Glimmer writes its reasoning as a separate `to=self` message before the answer. The server returns it
as `reasoning_content`.

- No budget by default: the recommended command lets the model reason as long as it needs, and a request
  without `max_tokens` may use the rest of its context (`--default-max-tokens 1048576`).
- `--default-thinking-budget N` caps reasoning for every request; a budget of about 1,024 tokens makes short
  answers faster, but cuts long reasoning short.
- OpenAI chat requests can set `"thinking_budget": N`; Anthropic requests use `thinking.budget_tokens`.
- At the budget, the server ends the reasoning message and starts the answer itself, so the model answers
  instead of reasoning on. Speculative decoding continues after the switch.
- `reasoning_effort` (`low`, `medium`, `xhigh`) sets the reasoning strength the model is told to use.

The budget is enforced when the server runs with `--max-concurrency 2` or more. The single-session mode
(`--max-concurrency 1`) does not enforce it yet.

## Concurrent requests

Up to 4 requests run at once with the flags above (`--max-concurrency` allows 1 to 8). Later requests wait
in a queue for up to `--pending-timeout-ms`.

While one request reads a long prompt, the others keep decoding:

- `--decode-share 50` (the default for Muse) gives running streams half of the GPU time during a long
  prefill.
- A stream that starts during a long prefill gets its share before the next prompt chunk, so a short reply
  finishes right after the chunk that was running when it arrived.
- A request that arrives during a chunk waits for that chunk to finish (up to about 7 s deep into a long
  prompt).

`GET /status` reports `running`, `prefilling`, `decoding` and `waiting`.

## Speed and accuracy settings

Long prompts are read with approximations, all measured against exact computation. How the long-prompt
reader works, and its loss at each length, is on [its own page](muse-long-prompts.md); ridge fill, which
is optional and makes them faster to read, is on [another](muse-ridge.md).

### Method (decode page screening and the prefill MLP)

| Item | Value |
|---|---|
| Tool | `ninfer-muse-bench --longctx-eval FILE`, then `--kld-compare A B` |
| Text | a 1.84M-token mixed corpus: Wikipedia, arXiv, source code, chat, Chinese Wikipedia, CUDA documentation |
| Checkpoints | 131K, 512K and about 1M tokens into the text |
| Rows per checkpoint | 64 natural next tokens, plus 64 tokens of a span copied from 7/8 of the context back |
| Reference | exact prefill (FP32 accumulation, no FMM-2) and dense decode attention |
| Figures | KLD of the next-token distribution from the reference (lower is better) and how often the top-1 token matches |

Reading the results:

- 64 rows per cell make the figures indicative, not precise.
- The copied span tests recall from far back in the context; natural tokens test ordinary continuation.
- These figures are from 5.0, whose prompt path was not bit-identical from run to run (KLD about 0.006), so
  differences below that are noise. 5.1 gives the same result every time.

### Settings

| Setting | Default | Measured effect |
|---|---|---|
| Long-prompt reader (FMM-2) | on from position 16,384 | 65K: KLD 0.012, 131K: 0.026. A 975K prompt takes 14 min (46 min fully exact) |
| Ridge fill | off; `NINFER_MUSE_RIDGE=1` with a map file turns it on | 65K: KLD 0.014, 131K: 0.051, 512K and 983K: 0.006, together with the long-prompt reader. A 975K prompt takes 11 min |
| Decode page screening | 1,024 pages up to 256K, 2,048 above | 512K: KLD 0.014 (2,048) vs 0.050 (1,024); 131K: 0.0004 |
| FP16-accumulate prefill GEMMs | on | KLD 0.002 |
| Low-rank prefill MLP (OSF) | off | KLD 0.52 at 512K, can produce NaN; saves about 22% prefill time |

Environment overrides (no rebuild):

| Variable | Meaning |
|---|---|
| `NINFER_MUSE_FMM_MIN_POS` | position where the long-prompt reader starts (default 16384) |
| `NINFER_MUSE_FMM_BUDGET` | `0` turns the long-prompt reader off (default 1024) |
| `NINFER_MUSE_FMM_EARLY_EXACT`, `NINFER_MUSE_FMM_TOP_PAGES`, ... | see [long prompts](muse-long-prompts.md) |
| `NINFER_MUSE_RIDGE`, `NINFER_MUSE_RIDGE_SPLIT`, ... | see [ridge fill](muse-ridge.md) |
| `NINFER_MUSE_DECODE_EXACT_PAGES` | decode page budget: `auto` (default), a number, or `0` for dense |
| `NINFER_MUSE_OSF_RANK`, `NINFER_MUSE_OSF_DOWN_RANK` | turn the low-rank prefill MLP on (for example 1920 / 1536) |
| `NINFER_MUSE_DECODE_SHARE` | decode share during long prefills, 0 to 90 (default 50) |
| `NINFER_MUSE_PREFILL_CHUNK` | prefill chunk in tokens |
| `NINFER_MUSE_VRAM_HEADROOM_MB` | VRAM kept free after the prefix cache (default 1536) |

Prefill is limited by the tensor cores, so the time the long-prompt reader saves cannot be won back exactly.

## VRAM

The server prints one `MUSE-MEM` line at startup. With the recommended flags (MiB):

| Part | MiB |
|---|---:|
| Model weights | 14,951 |
| Vision tower | 1,656 |
| DFlash2 drafter | 1,784 |
| Full-attention KV pool (1,048,576 tokens, INT8) and page bounds | 7,592 |
| Sliding-window state, FMM-2 index, drafter KV and activations | 1,035 |
| Activations and GEMM workspace | 1,753 |
| CUDA context, cuBLAS and other buffers | 355 |
| Free after loading | 3,386 |
| **Total (Tesla V100 32 GB)** | **32,512** |

Ridge fill, when it is on, takes 86 MiB of the free memory. Of the free 3,386 MiB, the prefix cache takes up to 1,536 as it fills, and reading the largest image needs
about 900 more for a moment. The vision tower runs its MLP in chunks of 2,048 patches so that a large image
needs about half as much memory as before; results are the same up to floating-point rounding.

One token of full-attention context costs 6,760 bytes (13 layers × 520 bytes). With `--vision`, the prefill
chunk is 8,192 tokens; text-only servers use 16,384 tokens, which needs about 1.6 GiB more for activations
and the sliding-window ring.

## Tools

`ninfer-muse-bench` (built in `apps/`) runs needle tests, perplexity, throughput tests and the long-context
accuracy harness:

- `--longctx-eval FILE` records next-token log-probabilities at 131K, 512K and about 1M tokens.
- `--ridge-eval MAPS` measures ridge fill and the long-prompt reader against exact reading.
- `--kld-compare A B` compares two such records (KLD, top-1 agreement, NLL).
