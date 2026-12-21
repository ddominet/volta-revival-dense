# volta-revival-dense

**Muse-Glimmer 1.5 30B and Qwen3.8-27B on one Tesla V100.** This C++/CUDA inference server runs **Muse-Glimmer 1.5 30B** with a **1,048,576-token context** and **Qwen3.8-27B** with a **262,144-token context** on a single NVIDIA Tesla V100 32 GB (`sm_70`). It serves text and images through OpenAI- and Anthropic-compatible HTTP APIs and a local CLI.

This repository is version 5.0.1 of volta-revival-dense (until 5.0 named volta-revival-27B, and before 4.0 ninfer-v100-fast), forked from [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), which ported [Neroued/ninfer](https://github.com/Neroued/ninfer) to the V100. Version 5.0 adds Muse-Glimmer 1.5 30B, read from the NInfer-all artifact format of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all). Qwen3.8-27B serving is unchanged from 4.0; the v4.0 README, with its Qwen3.8-27B benchmark tables, is kept at [docs/history/README-v4.0.md](docs/history/README-v4.0.md). The sibling Qwen4 project is [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B).

Version `5.0`. [Muse-Glimmer guide](docs/muse-glimmer.md) · [Qwen3.8-27B benchmarks (v4.0)](docs/history/README-v4.0.md) · [Documentation](docs/README.md) · [HTTP serving](docs/serving.md) · [CLI guide](docs/cli.md)

## Benchmarks

All Muse-Glimmer figures below were measured on one Tesla V100-PCIe-32GB with CUDA 12.8, ECC off, the SM clock at 1,530 MHz and the memory clock at 1,107 MHz (stock 1,380 MHz and 877 MHz) and the power limit at 250 W. A stock card was not measured. The server used the [recommended flags](#serve): NInfer-all NVFP4 artifact, DFlash2 `K=7`, INT8 KV cache, 1,048,576 context, 4 sessions and `--vision`.

The client is [`tools/bench/run_muse_glimmer_bench.py`](tools/bench/run_muse_glimmer_bench.py): cold prompts of WikiText-2 test text over HTTP with one fact placed in the middle, greedy decoding, thinking off, 256 output tokens per request, one request per row. Every answer repeated the fact correctly.

### Prompt processing by context length

| Prompt (tokens) | tok/s | Time to first token |
|---|---:|---:|
| 2K (2,080) | 1,641 | 1.3 s |
| 8K (7,929) | 1,725 | 4.6 s |
| 15K (15,130) | 1,727 | 8.8 s |
| 30K (29,513) | 1,703 | 17.3 s |
| 60K (58,189) | 1,698 | 34.3 s |
| 121K (117,778) | 1,703 | 1.2 min |
| 261K (253,553) | 1,692 | 2.5 min |
| 512K (486,363) | 1,689 | 4.8 min |
| 1M (961,501) | 1,659 | 9.7 min |

Prompt processing stays at about 1,700 tok/s all the way to 1M tokens. Only 13 of the 52 layers attend to the whole context, and past 16,384 tokens they use FMM-2, an approximate long-prompt attention whose cost grows slowly with the context; see [Accuracy](#accuracy).

### Decoding by context length

Single request, tokens per second, same prompts as above:

| Prompt | tok/s |
|---|---:|
| 2K | 163.9 |
| 8K | 124.1 |
| 15K | 98.7 |
| 30K | 94.1 |
| 60K | 84.3 |
| 121K | 78.3 |
| 261K | 72.7 |
| 512K | 76.1 |
| 1M | 61.7 |

Decode speed depends mostly on how many drafted tokens are accepted, so single answers vary by about ±10%. Near 1M tokens, decoding is about 5% slower with `--vision` loaded than without (36.1 vs 33.9 ms per round on a fixed prompt); at 250K there is no difference.

### Follow-up turns

A follow-up adds about 4,100 tokens to a conversation that is already cached:

| Conversation | New tokens | Time to first token | Prompt tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| 8K | 4,144 | 2.65 s | 1,566 | 92.2 |
| 30K | 4,134 | 2.87 s | 1,441 | 107.3 |
| 121K | 4,099 | 3.45 s | 1,188 | 76.3 |

### Decoding by task

Short prompts, median of 4 runs:

| Task | tok/s |
|---|---:|
| Edit a 98-line file (returns the whole file) | 463.0 |
| Write code | 182.2 |
| Math derivation (thinking on) | 152.1 |
| Write a story | 73.2 |

The file edit is fast because DFlash2 drafts the unchanged lines from the prompt.

### Concurrent requests

One-line story requests, 256 output tokens each, mean of 3 runs:

| Sessions | Total tok/s | Per session tok/s |
|---:|---:|---:|
| 1 | 68 | 72 |
| 2 | 114 | 62 |
| 4 | 199 | 57 |

Four sessions of very different length, sent at once, share one KV pool:

| Session | Prompt tokens | Time to first token | Fact found |
|---|---:|---:|---|
| 560K | 543,526 | 9.2 min | yes |
| 220K | 213,744 | 3.7 min | yes |
| 110K | 107,290 | 1.6 min | yes |
| 55K | 53,487 | 31.8 s | yes |

The card reads the four prompts together at about 1,670 tok/s. A short request that arrives while a 500K-token prompt is being read decodes at 294–297 tok/s; it only waits for the prompt chunk that is running when it arrives.

### Images

One image and a question, time to first token. Images are scaled to at most 4,096 image tokens; an image sent again comes from the image cache.

| Image | Prompt tokens | First time | Again |
|---|---:|---:|---:|
| 640 × 400 | 384 | 0.45 s | 0.13 s |
| 1280 × 800 | 1,335 | 0.95 s | 0.14 s |
| 1920 × 1200 | 3,043 | 1.89 s | 0.15 s |
| 3840 × 2160 | 4,157 | 2.48 s | 0.15 s |

All eight answers named both shapes, their colours and the text correctly.

### Compared with Qwen3.8-27B

The Qwen3.8-27B figures are from the [v4.0 tables](docs/history/README-v4.0.md#benchmarks): same card, its own client and prompts, memory clock 1,053 MHz, 8 sessions, 262,144 context. Muse-Glimmer figures are from the tables above, at the nearest prompt length.

| Prompt | Qwen3.8-27B prompt tok/s | Muse-Glimmer prompt tok/s | Qwen3.8-27B decode tok/s | Muse-Glimmer decode tok/s |
|---|---:|---:|---:|---:|
| 6K (Muse-Glimmer 8K) | 1,364 | 1,725 | 110.5 | 124.1 |
| 24K (Muse-Glimmer 30K) | 1,243 | 1,703 | 95.5 | 94.1 |
| 90K (Muse-Glimmer 121K) | 901 | 1,703 | 78.4 | 78.3 |
| 250K (Muse-Glimmer 261K) | 551 | 1,692 | 59.6 | 72.7 |
| 512K | — | 1,689 | — | 76.1 |
| 1M | — | 1,659 | — | 61.7 |

Muse-Glimmer reads long prompts much faster; decode speeds are close at matching lengths. Concurrent totals are not compared: the two runs used different prompts, and decode speed depends on the text.

### Accuracy

Long prompts use two approximations. They were measured against exact computation on a 1.84M-token mixed corpus (Wikipedia, arXiv, code, chat, Chinese text, CUDA documentation); KLD is the divergence of the next-token distribution from the exact one (lower is better).

| Setting | Default | Measured at 512K |
|---|---|---|
| FMM-2 long-prompt attention | on past 16,384 tokens | KLD 0.09, 91% same next token; a 1M prompt takes 10 min (68 min fully exact) |
| Decode page screening | 2,048 pages past 256K | KLD 0.014 (1,024 pages: 0.050) |
| FP16-accumulate prefill GEMMs | on | KLD 0.002 |
| Low-rank prefill MLP | off | KLD 0.52; would save about 22% of prompt time |

Each can be changed without rebuilding; see the [Muse-Glimmer guide](docs/muse-glimmer.md#speed-and-accuracy-settings).

## Getting started

Requirements: 64-bit Linux, a Tesla V100 32 GB, CUDA Toolkit 12.8 (the last toolkit with `sm_70` support), CMake 3.28 or newer, a C++20 compiler, Ninja, `pkg-config`, FFmpeg development libraries (`libavformat >= 60`, `libavcodec >= 60`, `libavutil >= 58`, `libswscale >= 7`) and `libcurl >= 7.85`.

### Build

```bash
cmake -S . -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-v100 -j
```

At startup on Volta, NVFP4, FP8, W8, Q4, Q5 and Q6 weights are repacked in place on the GPU into native Volta fragment layouts. The `.ninfer` file on disk is untouched.

### Download the model

Muse-Glimmer 1.5 30B, NInfer-all artifact (18.0 GiB VRAM with the vision tower and the DFlash2 drafter):

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all \
  Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --local-dir models
```

The uncensored release of the same weights (an `ablation` component the server applies at run time, see
[the guide](docs/muse-glimmer.md#the-uncensored-file-directional-ablation)) is served the same way:

```bash
hf download WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all \
  Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer \
  --local-dir models
```

Qwen3.8-27B, NVFP4 QAD artifact (16.8 GiB VRAM):

```bash
hf download WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100 \
  qwen3_8_27b_nvfp4_qad.ninfer \
  --local-dir models
```

Conversion from NVIDIA ModelOpt and the older Qwen3.8-27B artifacts are covered in the [v4.0 README](docs/history/README-v4.0.md).

### Serve

Muse-Glimmer 1.5 30B:

```bash
./build-v100/apps/ninfer-serve models/Muse-Glimmer-1.5-30B-NVFP4-ninferall-v4.ninfer \
  --host 0.0.0.0 --port 8080 \
  --max-context 1048576 \
  --max-concurrency 4 \
  --pending-timeout-ms 900000 \
  --kv-dtype int8 \
  --spec dflash2 --draft-tokens 7 \
  --preserve-thinking \
  --default-thinking-budget 1024 \
  --default-max-tokens 16384 \
  --host-kv-mib 2048 \
  --host-state-slots 4 \
  --vision
```

Drop `--vision` for a text-only server. The [Muse-Glimmer guide](docs/muse-glimmer.md) explains the shared KV pool, the thinking budget, the speed and accuracy settings, and VRAM use.

Qwen3.8-27B, with the four v4.0 prefill flags:

```bash
export NINFER_GDN_VOLTA_CHUNKED=1
export NINFER_NVFP4_FUSED_MLP=1
export NINFER_NVFP4_FUSED_RESIDUAL=1
export NINFER_NVFP4_DIRECT_SPLIT=1

./build-v100/apps/ninfer-serve models/qwen3_8_27b_nvfp4_qad.ninfer \
  --host 0.0.0.0 --port 8080 \
  --max-context 262144 \
  --kv-capacity 262144 \
  --prefill-chunk 2048 \
  --max-concurrency 8 \
  --device-state-slots 16 \
  --host-kv-mib 6144 \
  --host-state-slots 16 \
  --decode-share 50 \
  --no-cuda-graph \
  --kv-dtype int8 \
  --spec dflash2 --draft-tokens 7 \
  --lm-head-draft
```

Add `--vision` to enable image and video input for Qwen3.8-27B.

The server exposes OpenAI Chat Completions, OpenAI Responses and Anthropic Messages APIs (streaming, tool calls, token counting and usage accounting), with thinking and non-thinking modes, chunked prefill, `--decode-share` decode/prefill interleaving, DFlash2 speculative decoding and INT8/FP8/BF16 paged KV caching.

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

### Docker and Kubernetes

The Docker image ([Dockerfile](Dockerfile), [.github/workflows/image.yml](.github/workflows/image.yml)) builds for `sm_70` with CUDA 12.8 and sets the four Qwen3.8-27B prefill flags to `1`.

With the NVIDIA Container Toolkit installed:

```bash
docker compose -f docker-compose.muse.yml up -d   # Muse-Glimmer 1.5 30B
docker compose up -d                              # Qwen3.8-27B
```

Add `--build` to build the image locally. Override settings with `NINFER_MODEL`, `NINFER_GPU`, `NINFER_PORT`, `NINFER_MODELS`, `NINFER_MAX_CONTEXT` and `NINFER_MAX_CONCURRENCY`.

For Kubernetes, [deploy/kubernetes/ninfer.yaml](deploy/kubernetes/ninfer.yaml) defines a PVC, a single-GPU `Recreate` Deployment and a Service for Qwen3.8-27B; replace the model file and flags with the Muse-Glimmer set above to serve it instead.

## What is new in 5.0

- **Muse-Glimmer 1.5 30B:** a new target for the NInfer-all artifact. NVFP4 weights run on Volta FP16 tensor cores; the 13 full-attention layers keep a paged INT8 KV cache; decode attention ranks 64-token pages by an upper bound on their scores and reads only the best ones; FMM-2 handles long prompts; DFlash2 speculative decoding is batched across up to 8 sessions; the 50-layer vision tower runs on tensor cores.
- **Thinking budget:** Muse-Glimmer used to ignore it, so a request could reason until `max_tokens` without answering. At the budget, the server now ends the reasoning message and starts the answer itself; speculative decoding continues afterwards. OpenAI chat requests also accept `"thinking_budget": N` (before, the budget could only be set for the whole server).
- **Decode time during long prompts:** a request that starts while another reads a long prompt now gets its share of GPU time before the next prompt chunk, not after it. A 120-token reply during a 500K-token prompt went from 34–42 to 294–297 tok/s.
- **Shared KV pool:** `--kv-capacity` larger than `--max-context` gives concurrent sessions more context in total; each request is still limited to `--max-context`.
- **Vision memory:** the vision tower runs its MLP in chunks of 2,048 patches. Reading the largest image needs about 950 MiB less VRAM; images up to 2,048 patches give bit-identical results.
- **Measured defaults:** the low-rank prefill MLP is off (the largest accuracy loss, and it could produce NaN at 512K); FMM-2 starts at 16,384 tokens instead of 8,192 (KLD at 40K 0.086 → 0.022, same prompt time); decode page screening keeps 2,048 pages past 256K (KLD at 512K 0.050 → 0.014).
- **Serving fixes:** the server no longer stops when a request generates into the end of the context; an error in one request fails only that request; cache commits of partial pages, slot leaks, penalties, a stale FMM-2 index and drafter resynchronization were fixed.
- **Status:** `/status` and the throughput log report running, prefilling, decoding and waiting Muse-Glimmer requests, and the server prints the VRAM use of every part at startup (`MUSE-MEM`).
- Qwen3.8-27B is unchanged from 4.0.

## Limits

- One Tesla V100 and one resident model per process (no multi-GPU or weight offload).
- Muse-Glimmer: one request can use at most 1,048,576 tokens, the model's own position limit. With `--vision`, the 1M KV pool leaves just enough VRAM for the prefix cache and the largest image, so a larger pool only suits text-only servers.
- Muse-Glimmer reads prompts past 16,384 tokens with FMM-2, an approximation (91% of next tokens match exact attention at 512K). Turning it off makes a 1M prompt take about 7 times longer.
- A request that arrives while a long prompt is being read waits for the running chunk (up to about 5 s deep into a long prompt).
- The Muse-Glimmer thinking budget is not enforced with `--max-concurrency 1`.
- Under concurrency, the exact greedy text of a request can depend on what it is batched with.
- All 5.0 measurements were taken with ECC off and raised SM and memory clocks; a stock card was not measured.

## Thanks

- [Neroued/ninfer](https://github.com/Neroued/ninfer) — original NInfer engine, artifact container, serving stack and published model artifacts.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) — original Tesla V100 (`sm_70`) port, software NVFP4 on Volta tensor cores, quadpair-split-N kernels, load-time prepacking and INT8 paged KV cache.
- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) — the NInfer-all artifact format and Muse-Glimmer model documentation; [WaveCut](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all) — the Muse-Glimmer 1.5 30B artifact.
- [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) — Volta chunked Gated DeltaNet kernels.
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and [WarlaxZ](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100) — Qwen3.8-27B NVFP4 QAD quantization and V100 NInfer v3 artifact packaging.
- [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) — inspiration for Volta QPN prepacking and fragment layouts.
- [syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090) — inspiration for context-lookup MTP.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). The Muse-Glimmer artifact is published under Apache-2.0 and derives from `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (see its model card). Qwen3.8-27B artifacts are derived from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) (Apache-2.0). Vendored dependencies retain their own licences under `third_party/`.
