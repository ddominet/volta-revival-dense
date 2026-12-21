# volta-revival-27B v4.0 (archived README)

**Qwen3.8-27B on one Tesla V100.** This C++/CUDA inference server runs **Qwen3.8-27B** with a **262,144-token context** on a single NVIDIA Tesla V100 32 GB (`sm_70`). It serves text, images and video through OpenAI- and Anthropic-compatible HTTP APIs and a local CLI.

This repository is version 4.0 of volta-revival-27B (until 4.0 named ninfer-v100-fast), forked from [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100), which ported [Neroued/ninfer](https://github.com/Neroued/ninfer) to the V100. Earlier releases (v1.0, v2.0 and v3.0) rebuilt V100 attention, DFlash2 speculative decoding and NVIDIA NVFP4 QAD support; the full v3.0 README, including older benchmark tables, the cross-engine comparison and the v1–v3 change lists, is kept at [docs/history/README-v3.0.md](docs/history/README-v3.0.md). The sibling Qwen4 project is [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B), from which version 4.0 ported its Volta Gated DeltaNet kernels.

Version `4.0`. [v3.0 benchmarks & history](docs/history/README-v3.0.md) · [Documentation](docs/README.md) · [HTTP serving](docs/serving.md) · [CLI guide](docs/cli.md)

## Benchmarks

All v4.0 figures below were measured on one Tesla V100-PCIe-32GB with CUDA 12.8, ECC off, the memory clock at 1,053 MHz (stock 877 MHz) and the power limit at 250 W. A stock card was not measured. Both v3.0 and v4.0 used the recommended server flags: NVFP4 QAD artifact, DFlash2 `K=7`, INT8 KV cache, 262,144 context, 8 lanes, prefill chunk 2048, `--no-cuda-graph` and `--vision`.

v3.0 and v4.0 were measured back to back on the same card with the same flags and the same client as the
v3.0 tables: cold natural-text prompts (prose, fiction and source code from `eval/corpora/perplexity-1m`) over
HTTP, greedy decoding, thinking off, 256 output tokens per request; 6 requests per row up to 24K and 3 from 90K.

### Prompt processing by context length

| Prompt (mean tokens) | v3.0 tok/s | v4.0 tok/s | Change | v4.0 time to first token |
|---|---:|---:|---:|---:|
| ~60 | 392 | 393 | 0% | 0.15 s |
| 1K (1,127) | 1,073 | 1,157 | +7.8% | 0.97 s |
| 6K (5,935) | 1,266 | 1,364 | +7.7% | 4.35 s |
| 24K (24,108) | 1,163 | 1,243 | +6.9% | 19.4 s |
| 90K (88,515) | 860 | 901 | +4.8% | 98.4 s |
| 180K (171,901) | 643 | 665 | +3.4% | 260 s |
| 250K (238,455) | 537 | 551 | +2.7% | 435 s |

The gain is largest up to 24K. Past that, attention over the growing context takes a larger share of the time,
and 4.0 does not change the attention kernel. Prefill speed is the same with `--vision` on or off (within 0.5%).

### Decoding by context length

Single request, tokens per second, same prompts as above:

| Prompt | v3.0 | v4.0 |
|---|---:|---:|
| ~60 | 117.5 | 116.4 |
| 1K | 124.0 | 122.0 |
| 6K | 108.6 | 110.5 |
| 24K | 99.2 | 95.5 |
| 90K | 80.3 | 78.4 |
| 180K | 62.4 | 65.4 |
| 250K | 57.0 | 59.6 |

4.0 does not change the decode path; the differences are run-to-run noise. Decode speed depends mostly on how
many drafted tokens are accepted, so single prompts in a row range widely (for example 66.6 to 122.5 tok/s at 24K).

### Concurrent requests

Aggregate decode, short prompts, 256 tokens per request, mean of 3 runs:

| Streams | v3.0 | v4.0 |
|---:|---:|---:|
| 1 | 115.9 | 120.3 |
| 2 | 182.2 | 175.1 |
| 4 | 211.4 | 202.8 |
| 8 | 301.0 | 305.0 |

Also unchanged within run-to-run noise (about ±4% on this test).

### Images and video

The vision encoder now runs on Volta tensor cores:

- A 2,080-token image drops from 11.8 s to 2.55 s to first token; vision attention alone drops from 9.27 s to 0.64 s.
- Smaller images (100–1,000 tokens) take about 0.3 to 1.3 s to first token.
- 18 of 18 test questions about images and a short video were answered correctly.
- With `--vision` enabled, the full 262,144-token INT8 KV cache still fits; free VRAM falls from 1.06 GiB to 584 MiB.

### Accuracy

Perplexity on the bundled `eval/corpora/perplexity-1m` quick corpus with INT8 KV (lower is better):

| Context | v3.0 | v4.0 |
|---|---:|---:|
| 4K | 4.2876 | 4.2877 |
| 64K | 4.0550 | 4.0537 |

The fused GEMM changes produce bit-identical output; only the chunked GDN changes rounding.

## Getting started

Requirements: 64-bit Linux, a Tesla V100 32 GB, CUDA Toolkit 12.8 (the last toolkit with `sm_70` support), CMake 3.28 or newer, a C++20 compiler, Ninja, `pkg-config`, FFmpeg development libraries (`libavformat >= 60`, `libavcodec >= 60`, `libavutil >= 58`, `libswscale >= 7`) and `libcurl >= 7.85`.

### Build

```bash
cmake -S . -B build-v100 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_COMPILER=/usr/local/cuda-12.8/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build build-v100 -j
```

At startup on Volta, NVFP4, FP8, W8, Q4, Q5 and Q6 weights are repacked in place on the GPU into native Volta QPN fragment layouts. The `.ninfer` file on disk is untouched and temporary repack memory is freed before serving begins.

### Download or convert the model

Recommended artifact (`qwen3_8_27b_nvfp4_qad.ninfer`, 16.8 GiB VRAM):

```bash
hf download WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100 \
  qwen3_8_27b_nvfp4_qad.ninfer \
  --local-dir models
```

Or convert directly from NVIDIA ModelOpt (`nvidia/Qwen3.8-27B-NVFP4-QAD`):

```bash
python3 -m tools.convert.qwen3_8_27b.convert_nvfp4_qad \
  --model /path/to/Qwen3.8-27B-base-bf16 \
  --quantized-model /path/to/Qwen3.8-27B-NVFP4-QAD \
  --dflash2-model /path/to/Qwen3.8-27B-DFlash2 \
  --out models/qwen3_8_27b_nvfp4_qad.ninfer
```

The earlier NInfer v2 NVFP4 artifact (`qwen3_8_27b_nvfp4.ninfer`, 20.0 GiB VRAM) remains supported; see [docs/history/README-v3.0.md](docs/history/README-v3.0.md) for its download command.

### Serve

The four v4.0 prefill environment flags are off by default in the binary. Export them before starting a bare binary:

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

Add `--vision` to enable image and video input.

The server exposes OpenAI Chat Completions, OpenAI Responses and Anthropic Messages APIs (streaming, tool calls, token counting and usage accounting), with thinking and non-thinking modes, chunked prefill, `--decode-share` decode/prefill interleaving, DFlash2 with n-gram copy speculation, MTP (`--spec mtp`), and INT8/FP8/BF16 paged KV caching with pinned host RAM overflow (`--host-kv-mib`, `--host-state-slots`).

Quick check:

```bash
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "qwen3.8-27b",
    "messages": [{"role": "user", "content": "Reply with one short sentence."}],
    "max_tokens": 64
  }'
```

One-shot CLI:

```bash
./build-v100/apps/ninfer models/qwen3_8_27b_nvfp4_qad.ninfer \
  --prompt "Explain prefill and decode, then give a concise conclusion." \
  --max-context 32768 \
  --max-new 4096 \
  --kv-dtype int8 \
  --spec dflash2 --draft-tokens 7 \
  --lm-head-draft
```

### Docker and Kubernetes

The Docker image ([Dockerfile](Dockerfile), [.github/workflows/image.yml](.github/workflows/image.yml)) builds for `sm_70` with CUDA 12.8 and sets all four prefill flags to `1`, so `docker compose` and the Kubernetes manifest get them automatically.

With the NVIDIA Container Toolkit installed:

```bash
mkdir -p models
hf download WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100 qwen3_8_27b_nvfp4_qad.ninfer \
  --local-dir models
docker compose up -d            # pull published image
docker compose up -d --build    # or build locally
```

[docker-compose.yml](docker-compose.yml) defaults to the NVFP4 QAD + DFlash2 setup (262,144 context, 8 lanes, 16 GPU state slots, INT8 KV, `--spec dflash2 --draft-tokens 7`). Override settings with `NINFER_MODEL`, `NINFER_GPU`, `NINFER_PORT`, `NINFER_MODELS`, `NINFER_MAX_CONTEXT`, `NINFER_MAX_CONCURRENCY`, `NINFER_DEVICE_STATE_SLOTS`, `NINFER_SPEC` and `NINFER_DRAFT_TOKENS`.

For Kubernetes, [deploy/kubernetes/ninfer.yaml](deploy/kubernetes/ninfer.yaml) defines a PVC, a single-GPU `Recreate` Deployment and a Service. Place `qwen3_8_27b_nvfp4_qad.ninfer` on the `ninfer-models` PVC, then apply it:

```bash
kubectl create namespace ninfer
kubectl -n ninfer apply -f deploy/kubernetes/ninfer.yaml
```

## What is new in 4.0

- **Chunked Volta GDN prefill (`NINFER_GDN_VOLTA_CHUNKED=1`):** Gated DeltaNet prefill now runs whole 64-token chunks on Volta FP16 tensor cores instead of the token-by-token recurrence (ported from [volta-revival-35B](https://github.com/ddominet/volta-revival-35B)). GDN time for a 24K prompt fell from 1.40 s to 0.65 s.
- **Fused prefill MLP (`NINFER_NVFP4_FUSED_MLP=1`):** The prefill MLP runs as one fused function, computing SwiGLU inside the gate/up GEMM epilogue and writing straight into the down projection's FP16 input. This removes two FP32 intermediate planes, a kernel and two copies per layer, cutting the MLP workspace from 591 MB to 469 MB.
- **Fused residual add (`NINFER_NVFP4_FUSED_RESIDUAL=1`):** The residual add is folded into the down-projection and output-projection GEMM epilogues.
- **Direct split projections (`NINFER_NVFP4_DIRECT_SPLIT=1`):** The NVFP4 and FP8 input projections write `q`/`k`/`v`/`gate` (and `qkv`/`z`) directly to their destinations instead of writing one large intermediate buffer followed by a split copy.
- **Tensor-core vision encoder:** Vision attention uses a new FP16 tensor-core flash attention kernel (head dim 72, per-image segments; set `NINFER_VISION_ATTN_TC=0` to use the old kernel). The vision MLP down projection (`K=4304`) now uses the tensor-core Q5 kernel instead of a CUDA-core fallback.
- **Power-limit note:** During prefill the card sits at its 250 W power limit, so overlapping work on a second stream does not help; only removing memory traffic and instructions does.

## Limits

- One Tesla V100 and one resident model per process (no multi-GPU or weight offload, fixed 1–8 active request lanes).
- Tuned and measured for Qwen3.8-27B NVFP4 and NVFP4-QAD only.
- Prefill slows down past about 6K tokens as attention grows with the context; 4.0 did not change the attention kernel.
- With `--vision` enabled, only 584 MiB of VRAM stays free at the full 262,144-token context.
- Long greedy outputs can differ from v3.0 after a few hundred tokens because the chunked GDN rounds differently.
- Under concurrency, the exact greedy text of a request can depend on what it is batched with.
- All v4.0 measurements were taken with ECC off and the memory clock at 1,053 MHz; a stock card (877 MHz) was not measured.

## Thanks

- [Neroued/ninfer](https://github.com/Neroued/ninfer) — original NInfer engine, artifact container, serving stack and published model artifacts.
- [geoffwatts/ninfer-v100](https://github.com/geoffwatts/ninfer-v100) — original Tesla V100 (`sm_70`) port, software NVFP4 on Volta tensor cores, quadpair-split-N kernels, load-time prepacking and INT8 paged KV cache.
- [ddominet/volta-revival-35B](https://github.com/ddominet/volta-revival-35B) — Volta chunked Gated DeltaNet kernels ported into v4.0.
- [NVIDIA](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and [WarlaxZ](https://huggingface.co/WarlaxZ/Qwen3.8-27B-NVFP4-QAD-NInfer-V100) — Qwen3.8-27B NVFP4 QAD quantization and V100 NInfer v3 artifact packaging.
- [dnv2003/v100-skinny](https://github.com/dnv2003/v100-skinny) — inspiration for Volta QPN prepacking and fragment layouts.
- [syv-ai/qwen38-27b-rtx3090](https://github.com/syv-ai/qwen38-27b-rtx3090) — inspiration for context-lookup MTP.

## Licence

Apache License 2.0 ([LICENSE](LICENSE)). Model artifacts are derived from [Qwen/Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B), [nvidia/Qwen3.8-27B-NVFP4-QAD](https://huggingface.co/nvidia/Qwen3.8-27B-NVFP4-QAD) and [unsloth/Qwen3.8-27B-NVFP4](https://huggingface.co/unsloth/Qwen3.8-27B-NVFP4) (Apache-2.0). Vendored dependencies retain their own licences under `third_party/`.
