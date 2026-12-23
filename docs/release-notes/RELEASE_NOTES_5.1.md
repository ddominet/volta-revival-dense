# volta-revival-dense 5.1

Muse-Glimmer 1.5 30B now reads long prompts [almost losslessly](../../README.md#accuracy) and recalls facts from the
whole 1M context. Qwen3.8-27B is unchanged.

## New

- **Long-prompt reader:** every 64-token page of a long prompt counts, and the pages that matter most are read
  token by token. Of 30 facts in a 975K-token document, 5.0 found 4 and 5.1 finds 29, the
  same 29 as exact reading. See
  [long prompts](../muse-long-prompts.md).
- **Ridge fill (optional, off by default):** a shortcut that makes long prompts about 20% faster to read. It runs 40 of
  the 52 layers for old text and predicts what the others would have stored. See
  [what it is](../../README.md#ridge-fill-optional).

## Fixed

- The exact attention kernel lost accuracy on long prompts, because it added in FP16.
- The same long prompt could give different results from run to run.
- Prompts that shared a long start and then differed re-read more of it than they needed to.

## Upgrade notes

- Long prompts are read more slowly than in 5.0 at the same clocks: 1,192 instead of 1,567 tok/s at 975K
  (1,445 with ridge fill). Decode speed is unchanged.
- Follow-up turns in long conversations start later: about 4,000 new tokens after 121K took 4.2 s instead of
  3.1 s. `NINFER_MUSE_FMM_EARLY_EXACT` trades this against accuracy.
- Ridge fill needs `NINFER_MUSE_RIDGE=1` and a map file beside the model, with the same name and the ending `.ridge`. The
  one attached to this release is only for WaveCut's uncensored file,
  [Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all);
  for other files see [making a map file](../muse-ridge.md#making-a-map-file).
