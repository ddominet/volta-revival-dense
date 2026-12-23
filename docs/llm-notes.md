# Notes for LLM agents: long prompts and ridge fill

Written for a language model (or a person) that has to run, tune, refit or port this code. It gives the facts, the file
formats, the code locations and the mistakes to avoid. Speed and accuracy tables are in the
[README](../README.md#benchmarks); do not repeat them from memory.

## 1. Mental model

Muse-Glimmer 1.5 30B has 52 layers and a hidden size of 6,656.

- Layers 3, 7, ..., 51 (13 layers) use full attention without position encoding. Their KV cache is paged INT8.
- The other 39 layers use a sliding window of 2,048 tokens with RoPE.
- Each layer has 2 KV heads of size 128, so K and V together are 512 numbers per token and layer.

Reading a prompt has two independent shortcuts. Do not mix them up:

| Shortcut | What it saves | Which layers | Needs a file |
|---|---|---|---|
| Page reader (`FMM` in names) | looking back at old tokens | the 13 full-attention layers | no |
| Ridge fill (`RIDGE` in names), off by default | running the last 12 layers | layers 40-51 | yes, `MODEL.ridge` |

The page reader keeps the recall of facts. Ridge fill only adds speed. Generated tokens always run all 52 layers.

## 2. Page reader in short

For each block of 16 prompt tokens, a full-attention layer reads:

1. the first 64 tokens and the latest 1,024 tokens exactly;
2. every other 64-token page through the mean of its keys and values;
3. the pages with the largest attention share, summed over the block, token by token instead of through the mean.

- It starts at position 16,384. The first six full layers (3 to 23) stay fully exact up to position 131,072.
- They need this because their attention is spread over many pages. Picking pages by the single best match fails there.
- Later full layers read 256 pages exactly, the first six read 1,024.
- Settings: [muse-long-prompts.md](muse-long-prompts.md). Kernel: `gqa16_prefill_pages_kernel` in
  `src/ops/muse_glimmer/nope_fmm_volta.cu`. Defaults: `NopeFmmTuning` in `include/ninfer/ops/muse_nope_fmm.h`.

## 3. Ridge fill in full

### What happens

For a prompt with `n` tokens of which `c` are cached:

1. Ridge fill is used only if `n - c >= max(MIN_NEW, TAIL + 1024)` (defaults 8,192 and 2,304).
2. Tokens from `c` to `floor((n - TAIL) / 64) * 64` run layers 0-39 only.
3. At layer 40, the input `x` of that layer (after its input norm, FP16, 6,656 numbers) is multiplied by one matrix per
   later layer:

   ```text
   kv[l] = (W[l] · x) * scale[l] + bias[l]        l = 40..51, W[l] is 512 x 6656, kv[l] is 256 K numbers then 256 V numbers
   ```

4. `kv[l]` replaces the raw K and V projections. The normal code then applies QK norm and RoPE and appends to the cache.
   So the maps predict K and V **before** QK norm and RoPE.
5. The last `TAIL` tokens and all generated tokens run all 52 layers.

### Why it works

- The model needs the late layers of old tokens only for the K and V they leave in the cache.
- Those are close to a linear function of the hidden state at the split layer. On held-out text the maps explain about 84%
  of the variance on average (split 40).
- K and V are linear in the layer input, and a ridge fit is linear in its targets. Fitting K and V directly therefore gives
  the same result as fitting the whole layer input, with a map 13 times smaller.

### Rules that must hold

- `TAIL` must cover the sliding window: the code enforces at least 2,048 + 128. Otherwise window layers near the end would
  see predicted values.
- Layer 39 must run. It is a full-attention layer that verbatim copying depends on. With split 36 the KLD on natural text
  still looks good (0.0017) but copying breaks (KLD 0.14, 96% instead of 100% same tokens).
- A map belongs to one model file. A map for another fine-tune, ablation or quantization gives wrong predictions without
  any error message. Never rename a map to make it load.
- A cached resume point whose window holds predicted values is used only when at least 2,048 exact tokens follow it.

### Code locations

| Part | Where |
|---|---|
| Loading, defaults, `MODEL.ridge` lookup | `Impl` constructor in `src/targets/muse_glimmer/muse_glimmer_engine.cpp`, search `Ridge fill (optional` |
| Map format, sums for fitting, `fill_end()` | `src/targets/muse_glimmer/muse_ridge_state.h` |
| Prediction of K and V | `ridge_fill_layers()` in `muse_glimmer_engine.cpp` |
| Where the layer loop stops | `run_layers()`, `if (ridge.filling && l == ridge.split)` |
| Chunk limits and resume points | `batch_prefill_chunk()` and the slot opening code before it |
| GPU helpers | `src/ops/muse_glimmer/ridge_fill.cu`, `include/ninfer/ops/muse_ridge.h` |
| Fitting and packing | `tools/ridge/` |
| Measuring | `apps/muse_bench/ridge_eval.h` |

### Map file format (little endian)

```text
int32  magic = 0x31474452 ("RDG1")
int32  number of splits
for each split:
  int32    split layer s
  float16  W[52 - s][512][6656]        rows scaled to length 1
  for each layer s..51:
    float32  scale[512]                the row lengths
    float32  bias[512]
```

Rows are scaled to length 1 so that FP16 neither overflows nor loses small values. A file with only split 40 has
81,838,092 bytes.

### Sums file format (from capture)

```text
int64    number of tokens
int64    number of splits, then one int64 per split
float32  XtX[splits][6656][6656]       lower triangle for cuBLAS = upper triangle when read in C order
float32  sum of x[splits][6656]
float32  XtY[pairs][512][6656]         pairs = all (split, layer >= split), in that order
float32  sums of y and y^2 [52][2][512]
```

Sums of several captures can be added, which is how text and image captures are combined.

### The fit

With means `mx`, `my`, covariance `C = XtX/n - mx mx'` and `B = YtX/n - my mx'`:

```text
C += lambda * trace(C) / 6656 * I
A  = B * inverse(C)
bias = my - A * mx
```

`lambda = 0.003`. Values from 0.0003 to 0.03 gave the same held-out quality (R² 0.843), so do not spend time on it.
Solve in FP64. The fit takes 7 seconds with 10 CPU threads and ran within a 9 GB memory limit.

## 4. Build a map for another Muse-Glimmer file

This covers the base model, other fine-tunes and other ablations with the same architecture. No code change is needed.
Follow [making a map file](muse-ridge.md#making-a-map-file). Points that are easy to miss:

- Capture with exact reading (`--fmm-budget 0`). Leave `NINFER_MUSE_RIDGE` unset.
- Give the corpus the languages, code and document types that real prompts have. About 460,000 tokens were enough for text.
- Every fifth block of the corpus is held out. Never fit on it.
- For image prompts, add an image capture (about 270,000 tokens from 190 pictures were used: photos, charts, forms and
  screenshots). Without it, set `NINFER_MUSE_RIDGE_IMAGES=0`.
- Capture and serve with the same weights and the same `NINFER_MUSE_ABLATION` setting.

Accept a map only if all of these hold:

1. Held-out R² is close to 0.84 on average at split 40.
2. `--ridge-eval` with `RIDGE_CFG=40:2304`: KLD about 0.001 on natural text, below 0.01 on copied text, and 100% same tokens
   when copying. Always check copying. Natural text alone hides broken maps.
3. Many similar facts spread over one long prompt are found as often as with `NINFER_MUSE_RIDGE=0`.

## 5. Port ridge fill to another architecture

This needs code. Work in this order and stop when a step fails.

**Check that it can work**

- The layers after the split must leave only per-token K and V behind. Plain attention layers qualify.
- Recurrent layers do not. A Gated DeltaNet or other state-space layer (Qwen3.8-27B has them) keeps a running state that
  depends on all earlier tokens, and a per-token map cannot produce it. This repository has no ridge fill for Qwen3.8-27B.
- For mixture-of-experts models, compare the time of the skipped layers with the cost of the maps first. The late layers may
  be too cheap to be worth skipping.

**Estimate the gain.** The saved time is about the share of prompt time spent after the split, times the share of the prompt
before the tail. For Muse, skipping 12 of 52 layers gives about 20%.

**Implement**

1. Add a capture hook at the input of the split layer (after the input norm) and at the raw K and V projections of every
   later layer. Accumulate the sums in FP32 on the GPU or wider.
2. Change the constants: hidden size `kD`, K plus V size `kOut` (KV heads x head size x 2) and layer count `kLayers` in
   `muse_ridge_state.h`, and `d,o,L` in `tools/ridge/fit_maps.py`.
3. Stop the layer loop at the split for chunks that end before the tail. Predict K and V, then reuse the model's own QK norm,
   position encoding and cache append.
4. Align the end of the filled part to a cache page. Set the tail to at least the largest sliding window plus one page.
5. Do not take logits, drafter inputs or any other output from a filled chunk.
6. Mark cached state that holds predicted values, and require exact tokens after it before resuming.
7. Rebuild anything derived from the cache, such as the page index of the page reader, after K and V were predicted.

**Choose the split**

1. Capture several splits at once (`RIDGE_SPLITS=24,32,40,44`), then fit and measure each.
2. Start late and move earlier. Keep the earliest split whose copying is still perfect.
3. Expect one layer to matter much more than its neighbours, as layer 39 does here. R² does not reveal it; copying does.

Muse, 20K-token documents, KLD natural / copy: split 44 0.0005 / 0.0003 (4 documents, text-only maps), split 40
0.0008 / 0.0029, split 36 0.0017 / 0.14, split 32 0.0033 / 0.046 (4 documents, text-only maps).

## 6. Run it optimally

Start from the [recommended command](../README.md#serve). It is the measured configuration. Then:

1. For the fastest long prompts, put `MODEL.ridge` beside `MODEL.ninfer`, set `NINFER_MUSE_RIDGE=1` and check the log for
   `[muse] ridge fill: prompts with >= 8192`. For the smallest loss, leave it off.
2. Leave the other environment variables alone unless you have a measured reason. The defaults are the best trade-off found.
3. Put what stays the same first in the prompt (system prompt, documents) and what changes last (the question). Follow-ups
   then read only the new part.
4. Do not put a timestamp or a random ID at the start of the prompt. It prevents all reuse.
5. Send very long prompts one at a time. The card reads them no faster together; short requests can run beside them.
6. Leave `--draft-tokens 7`.
7. Do not add `--kv-capacity` with `--vision` and a 1M context. The largest image needs the free memory.

Trade-offs that can be chosen on purpose:

| Goal | Setting | Effect |
|---|---|---|
| Faster 512K to 1M prompts | `NINFER_MUSE_FMM_TOP_PAGES=512` | about 11% less time; KLD at 512K 0.006 → 0.014 |
| Faster follow-ups in long chats | lower `NINFER_MUSE_FMM_EARLY_EXACT` | less accurate between 16K and 131K tokens |
| Faster prompts from 8K tokens | `NINFER_MUSE_RIDGE=1` and a map file | about 20% faster; a little more loss, see the README |
| Exact reading, for references | `NINFER_MUSE_FMM_BUDGET=0`, ridge fill off | a 975K prompt takes 46 minutes |

Hardware: a V100 whose voltage is too low or whose memory clock is too high can compute wrong values without any error.
After changing clocks or voltage, read the same long prompt several times and compare the results. They must be identical.

## 7. Mistakes already made, so you do not repeat them

- **FP16 sums.** V100 tensor cores round toward zero. Adding many products in FP16 drifts with length (KLD 0.026 at 65K instead of 0.012).
  Accumulate in FP32.
- **An "exact" reference that was not exact.** It had the bug above and made good changes look bad. Check the reference first.
- **Order-dependent writes.** Filling pages in parallel made results change from run to run. Repeatable output is worth more
  than a small speed gain, because without it no small loss can be measured.
- **Judging by one number.** Natural-text KLD missed the broken copying at split 36, and a single hidden fact missed the lost
  facts at 500K. Test natural text, copying and many similar facts.
- **Things that did not pay:** correcting page means for their spread, skipping low-weight values, choosing the page count per
  block, and more drafted tokens.
- **Resume points.** One must hold the drafter's whole 2,048-token window. Being 30 tokens short made the server silently
  ignore it and read the prompt again. After cache changes, send the same long prompt three times with different endings and
  check `cache_n` in the response's `timings`.
