# volta-revival-dense 5.0

This release renames volta-revival-27B to volta-revival-dense and adds a second dense model.

## New

- **Muse-Glimmer 1.5 30B** on one Tesla V100: 1,048,576-token context, image input, four sessions at
  once, about 1,700 prompt tokens/s at every length. See the [guide](../muse-glimmer.md).
- **Thinking budget** for Muse-Glimmer, per server (`--default-thinking-budget`) or per request
  (`thinking_budget` in OpenAI chat, `thinking.budget_tokens` in Anthropic Messages).
- **Shared KV pool:** `--kv-capacity` above `--max-context` gives concurrent sessions more context in
  total.
- **Fair sharing during long prompts:** a request that starts while another reads a long prompt gets its
  decode time before the next prompt chunk.
- **Live status** for Muse-Glimmer in `/status` and the throughput log.
- **`MUSE-MEM` startup line** with the VRAM use of every part.

## Unchanged

Qwen3.8-27B serving is the same as in v4.0.

## Upgrade notes

- Muse-Glimmer needs the NInfer-all artifact
  [WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-NVFP4-NInfer-all).
- The Docker image is now `ghcr.io/ddominet/volta-revival-dense`; `docker-compose.muse.yml` starts
  Muse-Glimmer.
