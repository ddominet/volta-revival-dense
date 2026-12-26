# volta-revival-dense 5.1.2

## Fixed

### Muse-Glimmer tool calling, prompt template, and parser crashes ([#2](https://github.com/ddominet/volta-revival-dense/issues/2))

- **Chat template matches Meta's Muse-Glimmer 1.5 template.** The tool-definition block (ATEM format,
  scalar/list rules, metadata/schema lines, parallel-call examples, and tool-use constraints) and the
  valid-recipients block (including `"commentary"`) now match Meta's `chat_template.jinja` word for word.
  Tool schemas are serialized with `nlohmann::ordered_json` so parameter keys stay in their original order.
- **`reasoning_effort: "high"` (`Reasoning strength: 256.`).** Muse-Glimmer now advertises and accepts
  `low` (8), `medium` (32), `high` (256), and `xhigh` (512).
- **Wrapped JSON arguments safety net.** If the model still sends plain JSON wrapped as
  `{"name": "<tool>", "parameters": {...}}` or `{"name": "<tool>", "arguments": {...}}`, the parser unwraps
  the inner object when the name matches the recipient (or `to=tool`), while leaving genuine `name`+`parameters`
  schemas untouched.
- **No stack overflow on long ATEM tool arguments.** Replaced every `std::regex` in `parse_atem_buffer()`
  with linear plain-string scans (`O(N)` time, `O(1)` stack). Previously, `std::regex` backtracking overflowed
  an 8 MiB stack around 47,000 characters.
- **No crash or HTTP 500 on cut UTF-8 inside tool calls or content.** Invalid or truncated trailing UTF-8
  bytes (for example `max_tokens` cutting inside a multi-byte emoji) are sanitized before JSON serialization,
  and `finalize_session()` wraps `decoder->finish()` in `try`/`catch` so a per-request error cannot terminate
  `worker_loop`.
- **Exact recipient routing.** Header parsing now extracts the exact `to=<recipient>` token before matching
  `self`, `user`, or `commentary`, so tools whose names share those prefixes (such as `user_search`) are parsed
  as tool calls instead of plain text.
- **Schema-aware ATEM string parameters.** Parameters declared `"type": "string"` in the tool's JSONSchema
  are kept as strings verbatim (so `"2026"` stays `"2026"` instead of becoming the number `2026`).
- **No truncated fallback calls on output limit.** Bare-parameter and `key: value` fallback forms are only
  emitted when the message actually ended (`<|eom|>` / `<|eot|>` / `<|eos|>`), not when cut off by `max_tokens`.

### Muse-Glimmer multi-image `--vision` VRAM OOM and server crash ([#3](https://github.com/ddominet/volta-revival-dense/issues/3))

- **Lazy per-chunk vision encoding and host-RAM LRU cache.** Instead of allocating one VRAM buffer for every
  image in a prompt up front (52 MiB per 4,096-token image), images are now encoded lazily when their prefill
  chunk is reached, cached in host RAM (honoring `--media-cache-mb`), and uploaded into a bounded chunk-sized
  device buffer. Under VRAM pressure, stored prefix snapshots are evicted before failing an allocation.
- **Sticky CUDA error cleared on OOM.** `DeviceBuffer`, `DeviceArena`, `PinnedHostBuffer`, and Muse-Glimmer's
  request error paths now clear `cudaGetLastError()` on allocation failure so a refused request cannot leave
  behind `cudaErrorMemoryAllocation` and abort the next request's `CUDA_CHECK`.

Reported, diagnosed, and tested by @MrDefaultUser ([#2](https://github.com/ddominet/volta-revival-dense/issues/2),
[#3](https://github.com/ddominet/volta-revival-dense/issues/3)) and @RodrigoR78
([#2](https://github.com/ddominet/volta-revival-dense/issues/2)).

Qwen3.8-27B serving is not affected. The ridge map attached to
[release 5.1.0](https://github.com/ddominet/volta-revival-dense/releases/tag/v5.1.0) works unchanged.
