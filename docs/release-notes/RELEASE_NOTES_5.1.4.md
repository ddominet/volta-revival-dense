# volta-revival-dense 5.1.4

## Fixed

- **Muse-Glimmer repeated tool-name namespaces (`read.read`, `shell.shell`).** Because the Meta 1.5
  tool template shows namespaced examples (`example_tool_name_1.example_function_name_1`), the model
  occasionally repeated a loose tool's name as its own namespace. `MusePreparedPrompt` now records all
  declared function names (`declared_tools`) and passes them to `MuseStreamDecoder`. Exact declared
  names (including legitimate namespaced tools like `fs.stat`) are preserved; otherwise, dot-separated
  suffixes are scanned left-to-right so the longest matching declared tool name wins (`read.read` →
  `read`, `shell.shell` → `shell`, `fs.fs.stat` → `fs.stat`, `functions.fs.stat` → `fs.stat`). Applied
  before schema-aware string-parameter typing across ATEM `<invoke>`/`<function>`, bare parameters,
  plain/wrapped JSON, YAML, Python-call fallback, and content-channel ATEM capture.
- **Streaming client disconnect (TCP RST) mid-prefill.**
  - *HTTP serve layer*: All three streaming endpoints (`openai_chat_http.cpp`,
    `anthropic_messages_http.cpp`, `openai_responses_http.cpp`) now pass a value-copied
    `req.is_connection_closed` predicate to `service_->run(...)` (marking `stream->cancelled` on
    disconnect), restoring read-side disconnect parity with non-streaming requests.
  - *Muse-Glimmer engine layer*: Threaded cancellation into `prefill()`, `prefill_cached()`,
    `prefill_multimodal_cached()`, `batch_prefill_chunk()`, and `run_layers_device()`. Wide prefill
    chunks (`> 4096` tokens, e.g. 16K) now poll cancellation every 13 of 52 layers (~2.4 s on V100)
    without shrinking chunk size or regressing normal prefill throughput. In batched mode, mid-chunk
    cancellation preserves all previously completed chunks intact in the CoW Radix prefix cache for
    instant retry resume while discarding only the aborted chunk's uncommitted pages. In single-slot
    mode, non-final chunks synchronize before polling cancellation, cleanly preserving completed chunks
    on chunk-boundary aborts and invalidating partial live KV on mid-layer aborts.

Qwen3.8-27B serving is not affected. The ridge map attached to
[release 5.1.0](https://github.com/ddominet/volta-revival-dense/releases/tag/v5.1.0) works unchanged.
