# volta-revival-dense 5.1.3

## Fixed

- **Muse-Glimmer ATEM tool-call markup emitted in the content channel.** When tools are active and the model
  writes `<atem:function_calls>...</atem:function_calls>` inside a content-channel message (`to=user`,
  `to=commentary`, or headerless) instead of a `to=<tool>` message, `MuseStreamDecoder` now detects `<atem:`
  across token boundaries, keeps any preceding prose streaming normally, captures the markup fail-closed so raw
  ATEM tags never leak to the user, and drains it through `parse_atem_buffer()`. Non-tool chats bypass capture
  so ordinary prose mentioning `<atem:` is untouched.
- **Muse-Glimmer Python-call syntax fallback (`func(key=value, ...)`).** When the model addresses a tool
  channel (`to=<tool>` or `to=tool`) and formats arguments as Python keyword-argument call syntax instead of
  ATEM or JSON, `parse_atem_buffer()` now extracts the call using a linear plain-string parser (no `std::regex`,
  so arbitrarily long arguments cannot overflow the stack). Handles multiline calls, single/double-quoted
  strings with backslash escapes, nested brackets, trailing commas, `True`/`False`/`None`, schema-aware
  `"type": "string"` parameters, and ignores truncated calls cut off by `max_tokens`.

Qwen3.8-27B serving is not affected. The ridge map attached to
[release 5.1.0](https://github.com/ddominet/volta-revival-dense/releases/tag/v5.1.0) works unchanged.
