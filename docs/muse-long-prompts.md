# Long prompts for Muse-Glimmer on V100: the page reader

Muse has 13 full-attention layers (3, 7, ..., 51). Reading every earlier token exactly makes prompt cost grow with the square
of its length, so beyond a set length these layers read earlier text by pages of 64 tokens:

1. every page counts, through the mean of its keys and values;
2. pages are ranked by their share of the attention, summed over the block being read;
3. the top pages, and the most recent 1,024 tokens, are read token by token.

The reader of version 5.0 picked pages by their single best match. That fails in the first six full layers, whose attention is
spread over many pages, and it lost facts in long prompts.

| Variable | Default | Meaning |
|---|---|---|
| `NINFER_MUSE_FMM_EARLY_EXACT` | 131072 | first six full layers read everything exactly up to this position |
| `NINFER_MUSE_FMM_TOP_PAGES` | 1024 | pages read exactly, full layers below 27 |
| `NINFER_MUSE_FMM_TOP_PAGES_LATE` | 256 | the same, full layers from 27 |
| `NINFER_MUSE_FMM_LOCAL` | 1024 | recent tokens always read exactly |
| `NINFER_MUSE_EXACT_SKIP` | 1000 | exact kernel with FP32 totals; `0` = the old kernel with FP16 totals |

The later full layers use pages from position 16,384. Lowering `EARLY_EXACT` makes follow-up turns start sooner and loses accuracy.

## Two accuracy bugs fixed on the way

- The exact kernel added weighted values in FP16. V100 tensor cores round toward zero, so the error grew with length
  (KLD 0.026 at 65K, now 0.012 on the same documents). Totals are now FP32, at about the same speed.
- Filling pages in parallel raced, so results changed from run to run. Pages are now filled in text order.

## How the loss was measured

The next-token distribution was compared (KLD, lower is better) with the same NVFP4 weights reading every token
exactly, with FP32 totals and an FP16 KV cache; at 983K the reference uses the INT8 KV cache, because FP16 does not
fit. The [README](../README.md#accuracy) also shows the loss with ridge fill. For
the default settings, without it:

| Prompt | Documents | Same next token | Same token when copying | Typical KLD (median) | Mean KLD | Perplexity change |
|---|---:|---:|---:|---:|---:|---:|
| 65K | 6 | 98.8% | 100% | <0.0001 | 0.012 | +0.2% |
| 131K | 3 | 97.3% | 100% | 0.0002 | 0.026 | +1.0% |

Each document gives 256 next tokens of natural text and a span copied from far back in the prompt.

To repeat it, run `ninfer-muse-bench` with `--longctx-eval TEXT --ridge-eval MAPS` and the `FMM_*` variables described in
`apps/muse_bench/ridge_eval.h`.
