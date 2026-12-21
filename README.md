# volta-revival-dense

**Dense language models on one Tesla V100 32 GB.** This C++/CUDA inference server runs
**Muse-Glimmer 1.5 30B** with a **1,048,576-token context** and image input, and **Qwen3.8-27B** with a
262,144-token context, on a single NVIDIA Tesla V100 (`sm_70`). It serves OpenAI- and
Anthropic-compatible HTTP APIs and a local CLI.

With Muse-Glimmer, one card reads prompts at about **1,700 tokens/s at every length up to 1M**, decodes
73–463 tokens/s on short prompts, and serves four sessions at once that share one
**1,048,576-token KV pool**.

Version `5.0`. This repository continues [volta-revival-27B](https://github.com/ddominet/volta-revival-27B)
(Qwen3.8-27B only, up to v4.0). [Muse-Glimmer guide](docs/muse-glimmer.md) ·
[Documentation](docs/README.md) · [HTTP serving](docs/serving.md) · [CLI guide](docs/cli.md) ·
[v4.0 README](docs/history/README-v4.0.md)

## Benchmarks

Muse-Glimmer figures were measured on one Tesla V100-PCIe-32GB with CUDA 12.8 and raised clocks: SM
1,530 MHz and memory 1,107 MHz (stock maximum 1,380 and 877 MHz), power limit 250 W, ECC
off. A stock card was not measured. Flags: the [recommended set](#muse-glimmer-15-30b)
(`--vision`, 4 sessions, INT8 KV, DFlash2 `K=7`). Prompts are natural text with a fact placed in the
middle; every answer below found it. Greedy decoding, thinking off, 256 output tokens.

### Muse-Glimmer: prompt length

One request at a time, cold (nothing cached):

| Prompt (tokens) | Prompt reading, tok/s | Time to first token | Decode, tok/s |
|---|---:|---:|---:|
| 2K (2,080) | 1,641 | 1.3 s | 163.9 |
| 8K (7,929) | 1,725 | 4.6 s | 124.1 |
| 15K (15,130) | 1,727 | 8.8 s | 98.7 |
| 30K (29,513) | 1,703 | 17.3 s | 94.1 |
| 60K (58,189) | 1,698 | 34.3 s | 84.3 |
| 121K (117,778) | 1,703 | 1.2 min | 78.3 |
| 261K (253,553) | 1,692 | 2.5 min | 72.7 |
| 512K (486,363) | 1,689 | 4.8 min | 76.1 |
| 1M (961,501) | 1,659 | 9.7 min | 61.7 |

Prompt reading stays at about 1,700 tokens/s up to 1M tokens because the long-prompt attention (FMM-2)
keeps its cost almost flat; see [accuracy settings](docs/muse-glimmer.md#speed-and-accuracy-settings).
Decode speed depends on how many drafted tokens are accepted, so single answers vary by about ±10%.

### Muse-Glimmer: follow-up turns

A follow-up adds about 4,100 tokens to a conversation that is already cached:

| Conversation so far | New tokens | Time to first token | Reading, tok/s | Decode, tok/s |
|---|---:|---:|---:|---:|
| 8K | 4,144 | 2.65 s | 1,566 | 92.2 |
| 30K | 4,134 | 2.87 s | 1,441 | 107.3 |
| 121K | 4,099 | 3.45 s | 1,188 | 76.3 |

### Muse-Glimmer: short prompts

Decode speed by task, median of 3 runs:

| Task | Decode, tok/s |
|---|---:|
| Edit a 98-line file | 463.0 |
| Write code | 182.2 |
| Math derivation (thinking on) | 152.1 |
| Write a story | 73.2 |

### Muse-Glimmer: several sessions at once

Short prompts (one-line story requests), 256 output tokens per request, mean of 3 runs:

| Sessions | Total tokens/s (wall clock) | Decode per session, tok/s |
|---|---:|---:|
| 1 | 68 | 72 |
| 2 | 114 | 62 |
| 4 | 199 | 57 |

Four sessions of very different length (560K, 220K, 110K and 55K tokens), all sent at once:

| Session | Prompt tokens | Time to first token | Found the fact |
|---|---:|---:|---:|
| 560K | 543,526 | 9.2 min | yes |
| 220K | 213,744 | 3.7 min | yes |
| 110K | 107,290 | 1.6 min | yes |
| 55K | 53,487 | 32 s | yes |
| all four | 918,047 | 9.3 min (last) |  |

The card reads the four prompts together at about 1,670 tokens/s in total. A short request that arrives
while a 500K prompt is being read decodes at 294–297 tokens/s once the chunk that was running ends.

### Muse-Glimmer: images

Time to first token for one image and a question (the image is scaled to at most 4,096 image tokens). The same image sent again is answered from the image cache.

| Image | Prompt tokens | First time | Same image again | Correct |
|---|---:|---:|---:|---:|
| 640×400 | 384 | 0.45 s | 0.13 s | yes |
| 1280×800 | 1,335 | 0.95 s | 0.14 s | yes |
| 1920×1200 | 3,043 | 1.89 s | 0.15 s | yes |
| 3840×2160 | 4,157 | 2.48 s | 0.15 s | yes |

### Compared with Qwen3.8-27B

Both models on the same card. The Qwen3.8-27B figures are from the
[v4.0 tables](docs/history/README-v4.0.md#benchmarks) (its own client and prompts, memory clock 1,053
MHz, 8 sessions, 262,144 context); the Muse-Glimmer figures are from the tables above, at the nearest prompt length.

| Prompt | Qwen3.8-27B reading | Muse-Glimmer reading | Qwen3.8-27B decode | Muse-Glimmer decode |
|---|---:|---:|---:|---:|
| ~6K (Muse: 8K) | 1,364 | 1,725 | 110.5 | 124.1 |
| ~24K (Muse: 30K) | 1,243 | 1,703 | 95.5 | 94.1 |
| ~90K (Muse: 121K) | 901 | 1,703 | 78.4 | 78.3 |
| ~250K (Muse: 261K) | 551 | 1,692 | 59.6 | 72.7 |
| 512K | not supported | 1,689 |  | 76.1 |
| 1M | not supported | 1,659 |  | 61.7 |

Tokens per second. Several sessions with short prompts (total tokens/s): Qwen3.8-27B 120 (1), 175 (2), 203 (4); Muse-Glimmer 68 (1), 114 (2), 199 (4). Largest context: 262,144 vs 1,048,576 tokens.

Muse-Glimmer reads long prompts much faster because only 13 of its 52 layers attend to the whole context
and FMM-2 keeps that attention cheap. Decode speeds are close at matching lengths; both depend mostly on how
many drafted tokens are accepted, which changes with the text. The session totals are not directly
comparable: the Muse-Glimmer run writes stories, which accept few drafted tokens.

## Getting started

Requirements: 64-bit Linux, a Tesla V100 32 GB, CUDA Toolkit 12.8 (the last toolkit with `sm_70` support),
CMake 3.28 or newer, a C++20 compiler, Ninja, `pkg-config`, FFmpeg development libraries
(`libavformat >= 60`, `libavcodec >= 60`, `libavutil >= 58`, `libswscale >= 7`) and `libcurl >= 7.85`.

### Build

```bash
cmake -S . -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-v100 -j
```

### Muse-Glimmer 1.5 30B

Download the NInfer-all artifact (18.0 GiB):

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all \
  Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer --local-dir models
```

Serve:

```bash
./build-v100/apps/ninfer-serve models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --host 0.0.0.0 --port 8080 \
  --max-context 1048576 \
  --max-concurrency 4 --pending-timeout-ms 900000 \
  --kv-dtype int8 --spec dflash2 --draft-tokens 7 \
  --preserve-thinking --default-thinking-budget 1024 --default-max-tokens 16384 \
  --host-kv-mib 2048 --host-state-slots 4 \
  --vision
```

With Docker: `docker compose -f docker-compose.muse.yml up -d`.

Quick check:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "muse-glimmer-1.5-30b",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}],
    "max_tokens": 64,
    "thinking_budget": 256
  }'
```

The [Muse-Glimmer guide](docs/muse-glimmer.md) explains the shared KV pool, the thinking budget, the
settings that trade accuracy for speed, and VRAM use.

### Qwen3.8-27B

Download the NVFP4 QAD artifact (16.8 GiB VRAM):

```bash
hf download WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100 \
  qwen3_8_27b_nvfp4_qad.ninfer --local-dir models
```

Serve with the v4.0 prefill flags:

```bash
export NINFER_GDN_VOLTA_CHUNKED=1
export NINFER_NVFP4_FUSED_MLP=1
export NINFER_NVFP4_FUSED_RESIDUAL=1
export NINFER_NVFP4_DIRECT_SPLIT=1

./build-v100/apps/ninfer-serve models/qwen3_8_27b_nvfp4_qad.ninfer \
  --host 0.0.0.0 --port 8080 \
  --max-context 262144 --kv-capacity 262144 \
  --prefill-chunk 2048 --max-concurrency 8 \
  --device-state-slots 16 --host-kv-mib 6144 --host-state-slots 16 \
  --decode-share 50 --no-cuda-graph --kv-dtype int8 \
  --spec dflash2 --draft-tokens 7 --lm-head-draft
```

Add `--vision` for image and video input. With Docker: `docker compose up -d`. Conversion from NVIDIA
ModelOpt and the older artifacts are covered in the [v4.0 README](docs/history/README-v4.0.md).

## What is new in 5.0

- **Muse-Glimmer 1.5 30B:** NVFP4 weights on Volta tensor cores, paged INT8 KV cache, FMM-2 long-prompt
  attention, page-screened decode attention, batched DFlash2 speculative decoding for up to 8 sessions and
  a tensor-core vision tower.
- **Shared KV pool:** `--kv-capacity` larger than `--max-context` lets concurrent sessions hold more context
  in total (useful for text-only servers; see the [guide](docs/muse-glimmer.md#context-and-the-shared-kv-pool)).
- **Large images:** the vision tower needs about half as much memory for a large image.
- **Thinking budget:** enforced for Muse-Glimmer; OpenAI chat requests accept `thinking_budget`.
- **Fair sharing during long prompts:** a short request that starts while a long prompt is being read
  decodes at full speed between prompt chunks.
- **Live status:** `/status` and the throughput log report running, prefilling, decoding and waiting
  requests for Muse-Glimmer.
- Qwen3.8-27B is unchanged from v4.0.

## Limits

- One Tesla V100 and one model per process.
- Muse-Glimmer: one request can use at most 1,048,576 tokens, the model's own limit.
- Muse-Glimmer reads prompts longer than 16,384 tokens with FMM-2, an approximation (512K: 91% of next
  tokens match exact attention). It can be turned off, at about 7 times the prompt time at 1M.
- Muse-Glimmer decodes about 5% slower near 1M tokens with `--vision` than without; below 512K there is no
  difference.
- A request that arrives while a long prompt is being read waits for the current chunk (up to about 5 s).
- The Muse-Glimmer thinking budget is not enforced with `--max-concurrency 1`.
- Under concurrency, the exact greedy text of a request can depend on what it is batched with.
- All figures were measured with raised SM and memory clocks and ECC off; a stock card was not measured.

## Thanks

- [Neroued/ninfer](https://github.com/Neroued/ninfer) — original NInfer engine, artifact container and
  serving stack.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) — original Tesla V100 (`sm_70`) port,
  software NVFP4 on Volta tensor cores, load-time prepacking and INT8 paged KV cache.
- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) — the NInfer-all artifact format and
  Muse-Glimmer documentation this port reads; [WaveCut](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all)
  — the Muse-Glimmer artifact.
- [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) — Volta chunked Gated
  DeltaNet kernels.
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and
  [WarlaxZ](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100) — Qwen3.8-27B NVFP4 QAD
  quantization and V100 artifact packaging.
- [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) — inspiration for Volta QPN prepacking.
- [syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090) — inspiration for
  context-lookup MTP.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). Model artifacts keep their own licences: the Muse-Glimmer artifact
is published under Apache-2.0 and derives from `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (see its model
card); Qwen3.8-27B artifacts derive from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B) and
[nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) (Apache-2.0). Vendored
dependencies retain their own licences under `third_party/`.
