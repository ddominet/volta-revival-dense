# volta-revival-dense

**Muse-Glimmer 1.5 30B and Qwen3.8-27B on one Tesla V100.** This C++/CUDA inference server runs **Muse-Glimmer 1.5 30B** with a **1,048,576-token context** and **Qwen3.8-27B** with a **262,144-token context** on a single NVIDIA Tesla V100 32 GB (`sm_70`). It serves text and images through OpenAI- and Anthropic-compatible HTTP APIs and a local CLI.

This repository is version 5.1.4 of volta-revival-dense (until 5.0 named volta-revival-27B, and before 4.0 ninfer-v100-fast), forked from [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), which ported [Neroued/ninfer](https://github.com/Neroued/ninfer) to the V100. Version 5.0 added Muse-Glimmer 1.5 30B, read from the NInfer-all artifact format of [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all); version 5.1 makes its long prompts [almost lossless](#accuracy). Qwen3.8-27B serving is unchanged from 4.0; the v4.0 README, with its Qwen3.8-27B benchmark tables, is kept at [docs/history/README-v4.0.md](docs/history/README-v4.0.md). The sibling Qwen4 project is [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B).

Version `5.1`. [Muse-Glimmer guide](docs/muse-glimmer.md) · [Release notes](docs/release-notes/RELEASE_NOTES_5.1.md) ([5.1.1](docs/release-notes/RELEASE_NOTES_5.1.1.md), [5.1.2](docs/release-notes/RELEASE_NOTES_5.1.2.md), [5.1.3](docs/release-notes/RELEASE_NOTES_5.1.3.md), [5.1.4](docs/release-notes/RELEASE_NOTES_5.1.4.md)) · [Qwen3.8-27B benchmarks (v4.0)](docs/history/README-v4.0.md) · [Documentation](docs/README.md) · [Notes for LLM agents](docs/llm-notes.md) · [HTTP serving](docs/serving.md) · [CLI guide](docs/cli.md)

**Almost lossless up to 1M tokens.** Against the same weights reading every token exactly, 97–99% of next tokens are the same, every token copied from far back in the prompt is the same, and 29 of 30 facts hidden in a 975K-token document are found (exact reading finds the same 29). A 1M prompt takes 13 minutes, or 11 with the optional [ridge fill](#ridge-fill-optional); see [Recall](#recall) and [Accuracy](#accuracy).

## Benchmarks

All Muse-Glimmer figures below were measured on one Tesla V100-PCIe-32GB with CUDA 12.8, ECC off, the SM clock at 1,290 MHz and the memory clock at 1,107 MHz (stock 1,380 MHz and 877 MHz) and the power limit at 250 W. A stock card was not measured. The server used the [recommended flags](#serve) and default settings, without [ridge fill](#ridge-fill-optional) unless a column says so: uncensored NInfer-all NVFP4 artifact, DFlash2 `K=7`, INT8 KV cache, 1,048,576 context, 4 sessions and `--vision`. The numbers are lower than in 5.0 for two reasons: 5.0 was measured at an SM clock of 1,530 MHz, while 1,290 MHz is the clock at which this card passed a long check for calculation errors, and 5.1 reads long prompts more thoroughly.

The client is [`tools/bench/run_muse_glimmer_bench.py`](tools/bench/run_muse_glimmer_bench.py): cold prompts of WikiText-2 test text over HTTP with one fact placed in the middle, greedy decoding, thinking off, 256 output tokens per request, one request per row. Every answer repeated the fact correctly.

### Prompt processing by context length

| Prompt (tokens) | tok/s | With ridge fill, tok/s | Gain | Time to first token | With ridge fill |
|---|---:|---:|---:|---:|---:|
| 2K (2,079) | 1,515 | 1,493 | same | 1.4 s | 1.4 s |
| 8K (7,924) | 1,616 | 1,615 | same | 4.9 s | 4.9 s |
| 15K (15,126) | 1,624 | **1,935** | +19% | 9.3 s | **7.8 s** |
| 30K (29,515) | 1,532 | **1,857** | +21% | 19.3 s | **15.9 s** |
| 60K (58,191) | 1,444 | **1,778** | +23% | 40.3 s | **32.7 s** |
| 121K (117,781) | 1,307 | **1,585** | +21% | 1.5 min | **1.2 min** |
| 261K (253,554) | 1,252 | **1,521** | +22% | 3.4 min | **2.8 min** |
| 512K (486,356) | 1,231 | **1,493** | +21% | 6.6 min | **5.4 min** |
| 1M (961,500) | 1,192 | **1,444** | +21% | 13.4 min | **11.1 min** |

[Ridge fill](#ridge-fill-optional) is an optional shortcut, off by default: for text far from the end of the prompt it runs 40 of the 52 layers and predicts what the last 12 would have stored. It starts at 8,192 new tokens, so the 2K and 8K prompts run the same way with it on (the small difference is measurement noise).

Accuracy with and without it, compared with the same weights reading every token exactly:

| Test | Without | With ridge fill |
|---|---:|---:|
| Same next token, 65K | 98.8% | 98.3% |
| Same next token, 131K | 97.3% | 96.6% |
| Same next token, 512K | 97.9% | 96.9% |
| Same token when copying from far back, 65K, 131K and 512K | 100% | 100% |
| Mean KLD, 65K / 131K / 512K (0 is identical) | 0.012 / 0.026 / 0.003 | 0.014 / 0.051 / 0.004 |
| 30 facts found, 12K to 512K | 30/30 | 30/30 |
| 30 facts found, 975K | 29/30 | 30/30 |
| 30 facts found, 1,002K | 30/30 | 30/30 |
| Exact numbers and IDs read back from text | 120/120 | 120/120 |
| Questions about charts and photos answered correctly | 72/96 | 72/96 |

The method is under [Recall](#recall) and [Accuracy](#accuracy).

Only 13 of the 52 layers attend to the whole context, and past 16,384 tokens they read most of it through 64-token page averages. That keeps a 1M prompt at 73% of the highest speed; see [Accuracy](#accuracy).

Against 5.0 on the same card at the same clocks (documents with 30 facts, see [Recall](#recall)):

| Prompt | 5.0 tok/s | 5.1 tok/s |
|---|---:|---:|
| 153K | 1,612 | 1,265 |
| 276K | 1,602 | 1,246 |
| 497K | 1,603 | 1,230 |
| 975K | 1,567 | 1,192 |

5.0 was faster on long prompts because it skipped text it should have read.

### Decoding by context length

Single request, tokens per second, same prompts as above:

| Prompt | tok/s |
|---|---:|
| 2K | 137.1 |
| 8K | 115.5 |
| 15K | 99.9 |
| 30K | 81.8 |
| 60K | 83.7 |
| 121K | 72.1 |
| 261K | 70.7 |
| 512K | 69.9 |
| 1M | 60.6 |

Decode speed depends mostly on how many drafted tokens are accepted, so the same length can differ by up to about 20% between runs.

### Follow-up turns

A follow-up adds about 4,000 tokens to a conversation that is already cached:

| Conversation | New tokens | Time to first token | Prompt tok/s | Decode tok/s |
|---|---:|---:|---:|---:|
| 8K | 3,900 | 2.68 s | 1,457 | 90.8 |
| 30K | 3,890 | 3.26 s | 1,192 | 92.2 |
| 121K | 3,921 | 4.20 s | 934 | 78.2 |

### Decoding by task

Short prompts, median of 4 runs:

| Task | tok/s |
|---|---:|
| Edit a 98-line file (returns the whole file) | 430.9 |
| Write code | 164.1 |
| Math derivation (thinking on) | 132.2 |
| Write a story | 69.2 |

The file edit is fast because DFlash2 drafts the unchanged lines from the prompt.

### Concurrent requests

One-line story requests, 256 output tokens each, mean of 3 runs:

| Sessions | Total tok/s | Per session tok/s |
|---:|---:|---:|
| 1 | 65 | 68 |
| 2 | 107 | 58 |
| 4 | 188 | 53 |

Four sessions of very different length, sent at once, share one KV pool:

| Session | Prompt tokens | Time to first token | Fact found |
|---|---:|---:|---|
| 560K | 543,531 | 12.3 min | yes |
| 220K | 213,746 | 4.9 min | yes |
| 110K | 107,291 | 2.0 min | yes |
| 55K | 53,554 | 37.3 s | yes |

The card reads the four prompts together at about 1,250 tok/s (1,510 with ridge fill). A short request that arrives while a 500K-token prompt is being read decodes at 280–281 tok/s; it only waits for the prompt chunk that is running when it arrives.

### Images

One image and a question, time to first token. Images are scaled to at most 4,096 image tokens; an image sent again comes from the image cache.

| Image | Prompt tokens | First time | Again |
|---|---:|---:|---:|
| 640 × 400 | 385 | 0.51 s | 0.15 s |
| 1280 × 800 | 1,335 | 1.03 s | 0.16 s |
| 1920 × 1200 | 3,041 | 2.02 s | 0.17 s |
| 3840 × 2160 | 4,155 | 2.65 s | 0.17 s |

All eight answers named both shapes, their colours and the text correctly.

### Compared with Qwen3.8-27B

The Qwen3.8-27B figures are from the [v4.0 tables](docs/history/README-v4.0.md#benchmarks): same card, its own client and prompts, memory clock 1,053 MHz, 8 sessions, 262,144 context. Muse-Glimmer figures are from the tables above, at the nearest prompt length.

| Prompt | Qwen3.8-27B prompt tok/s | Muse-Glimmer prompt tok/s | Qwen3.8-27B decode tok/s | Muse-Glimmer decode tok/s |
|---|---:|---:|---:|---:|
| 6K (Muse-Glimmer 8K) | 1,364 | 1,616 | 110.5 | 115.5 |
| 24K (Muse-Glimmer 30K) | 1,243 | 1,532 | 95.5 | 81.8 |
| 90K (Muse-Glimmer 121K) | 901 | 1,307 | 78.4 | 72.1 |
| 250K (Muse-Glimmer 261K) | 551 | 1,252 | 59.6 | 70.7 |
| 512K | — | 1,231 | — | 69.9 |
| 1M | — | 1,192 | — | 60.6 |

Muse-Glimmer reads long prompts much faster; decode speeds are in the same range. Concurrent totals are not compared: the two runs used different prompts, and decode speed depends on the text.

### Recall

One document with 30 look-alike facts spread over it (a name and an access code each); every fact is asked once. 5.0 and 5.1 ran on the same card at the same clocks.

| Prompt | 5.0 | 5.1 |
|---|---:|---:|
| 12K, 44K and 89K | 30/30 | 30/30 |
| 153K | 29/30 | 30/30 |
| 276K | 27/30 | 30/30 |
| 497K | 9/30 | 30/30 |
| 512K | 11/30 | 30/30 |
| 975K | 4/30 | 29/30 |
| 1,002K | — | 30/30 |

The one miss at 975K comes from the model: reading the same document exactly gives the same wrong answer, and takes 46 minutes instead of 14.

### Accuracy

Reading long prompts is almost lossless. Reading a 975K prompt exactly takes 46 minutes; the server takes 14, and its next-token predictions stay very close to the exact ones. Compared with the same NVFP4 weights reading every token exactly:

| Prompt | Documents | Same next token | Same token when copying | Typical KLD (median) | Mean KLD | Perplexity change | Mean KLD, 5.0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 65K | 6 | 98.8% | 100% | <0.0001 | 0.012 | +0.2% | 0.099 |
| 131K | 3 | 97.3% | 100% | 0.0002 | 0.026 | +1.0% | 0.216 |
| 512K | 1 | 97.9% | 100% | 0.0005 | 0.003 | -0.8% | 0.028 |

KLD is the divergence of the next-token distribution from the exact one (0 is identical). "Copying" repeats a span from far back in the prompt. The 65K and 131K rows use 256 next tokens per document; the 512K row uses 96 from one document, so its perplexity change is within the measuring error. The [long-prompt page](docs/muse-long-prompts.md) has the method, and the [Muse-Glimmer guide](docs/muse-glimmer.md#speed-and-accuracy-settings) lists the settings, which can be changed without rebuilding.

### Ridge fill (optional)

Ridge fill is a shortcut that makes long prompts about 20% faster to read. It is off by default.

- **What it does:** normally every prompt token passes through all 52 layers. For text far from the end of the prompt, the model needs from the last 12 layers only what they store for later (their keys and values). Ridge fill runs the first 40 layers and predicts what the last 12 would have stored, with one matrix multiplication per layer.
- **What stays exact:** the last 2,304 prompt tokens and every generated token run all 52 layers. Prompts with fewer than 8,192 new tokens do not use it.
- **Where the predictions come from:** a map file (82 MB), fitted once with ridge regression on what the model really stored for about 725,000 tokens of text and images. The model itself is not changed.
- **What it costs:** a little accuracy.

The speed and accuracy with and without it are compared [at the top](#prompt-processing-by-context-length). A follow-up of about 4,000 tokens after 121K starts just as fast (4.2 s without, 4.2 s with it), decode speed is the same, and it takes 86 MiB more VRAM. The 512K figures use 96 next tokens from one document. At 983K, measured only with ridge fill on, 99.2% of next tokens are the same as with exact reading (mean KLD 0.006, one document).

The map file belongs to one model file. [Turn it on](#serve) with the ready map for WaveCut's uncensored model, or [make a map](docs/muse-ridge.md#making-a-map-file) for another one.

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
  --default-max-tokens 1048576 \
  --host-kv-mib 2048 \
  --host-state-slots 4 \
  --vision
```

[Ridge fill](#ridge-fill-optional) is off by default. It needs a map file beside the model, with the same name and the ending `.ridge`. The [release](https://github.com/ddominet/volta-revival-dense/releases/tag/v5.1.0) has one, only for WaveCut's uncensored file, [Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all). Download it, then start the server with `NINFER_MUSE_RIDGE=1`:

```bash
curl -L -o models/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ridge \
  https://github.com/ddominet/volta-revival-dense/releases/download/v5.1.0/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ridge
export NINFER_MUSE_RIDGE=1
```

For any other model file, including the base one, [make your own map](docs/muse-ridge.md#making-a-map-file).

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

## What is new in 5.1

- **Long-prompt reader:** past 16,384 tokens, every 64-token page now counts through its average, and the pages with the largest share of the attention are read token by token. 5.0 picked pages by their single best match and lost facts past about 150K tokens. The first six full-attention layers read everything exactly up to 131,072 tokens.
- **Ridge fill (optional):** for all but the last 2,304 tokens of a long prompt, only layers 0–39 run; fitted linear maps predict what layers 40–51 would have cached. It works for prompts with images too.
- **Exact totals:** the exact attention kernel added its weighted values in FP16, which V100 tensor cores round toward zero. The totals are now FP32, at about the same speed (exact reading of 65K, same three documents: KLD 0.026 → 0.012).
- **Repeatable results:** long-prompt pages were filled in parallel in random order, so the same prompt could give different results. They are now filled in text order.
- **Prefix cache:** the server also keeps a resume point where prompts start to differ and at the end of each reply, so agents and repeated documents re-read fewer tokens.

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
- Muse-Glimmer reads prompts past 16,384 tokens with an almost lossless approximation; see [Accuracy](#accuracy). Turning it off makes a 975K prompt take 46 minutes instead of 14.
- Follow-up turns in long conversations start later than in 5.0: about 4,000 new tokens after 121K took 4.2 s instead of 3.1 s.
- A request that arrives while a long prompt is being read waits for the running chunk (up to about 7 s deep into a long prompt).
- The Muse-Glimmer thinking budget is not enforced with `--max-concurrency 1`.
- Under concurrency, the exact greedy text of a request can depend on what it is batched with.
- All 5.1 measurements were taken with ECC off, a lowered SM clock (1,290 MHz) and a raised memory clock (1,107 MHz); a stock card was not measured.

## Thanks

- [Neroued/ninfer](https://github.com/Neroued/ninfer) — original NInfer engine, artifact container, serving stack and published model artifacts.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) — original Tesla V100 (`sm_70`) port, software NVFP4 on Volta tensor cores, quadpair-split-N kernels, load-time prepacking and INT8 paged KV cache.
- [iamwavecut/ninfer-all](https://github.com/iamwavecut/ninfer-all) — the NInfer-all artifact format and Muse-Glimmer model documentation; [WaveCut](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all) — the Muse-Glimmer 1.5 30B artifacts, base and uncensored.
- [Meta](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4) — Muse-Glimmer 1.5 30B, its NVFP4 weights and the DFlash2 drafter; [OpenUncensored](https://huggingface.co/OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored) — the ablation in the uncensored file.
- [RidgeFill](https://arxiv.org/abs/2611.09709) — the idea behind ridge fill.
- [andreasknopke/bwe-V100-engine](https://github.com/andreasknopke/bwe-V100-engine) — another Tesla V100 engine that runs Muse-Glimmer 1.5 30B, with its own RidgeFill and a comparison with this project. Thanks to its author, [u/Character-Result-281](https://www.reddit.com/user/Character-Result-281), for pointing me in the RidgeFill direction.
- [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) — Volta chunked Gated DeltaNet kernels.
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and [WarlaxZ](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100) — Qwen3.8-27B NVFP4 QAD quantization and V100 NInfer v3 artifact packaging.
- [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) — inspiration for Volta QPN prepacking and fragment layouts.
- [syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090) — inspiration for context-lookup MTP.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). The Muse-Glimmer artifact is published under Apache-2.0 and derives from `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (see its model card). Qwen3.8-27B artifacts are derived from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) (Apache-2.0). Vendored dependencies retain their own licences under `third_party/`.
