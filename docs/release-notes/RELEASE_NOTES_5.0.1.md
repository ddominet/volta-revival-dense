# volta-revival-dense 5.0.1

This release serves the uncensored Muse-Glimmer file as it is meant to run.

## Fixed

- **Muse-Glimmer directional ablation.** The uncensored release
  [WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all)
  carries an `ablation` component on top of the base weights. 5.0 loaded the file but ignored the
  component, so it served the base model without a warning. 5.0.1 applies it: each attention and MLP
  output loses its component along the layer's direction, in FP32, before the post norm. On 32 borderline
  prompts the base model refused 7 and the uncensored file now refuses none; GSM8K, MMLU-Pro, HumanEval and
  the needle tests stay within noise of the base model. See the
  [guide](../muse-glimmer.md#the-uncensored-file-directional-ablation).
- `NINFER_MUSE_ABLATION=0` turns the ablation off for comparisons.

## Unchanged

Files without an `ablation` component take the same code path as in 5.0. Qwen3.8-27B serving is the same
as in v4.0.
