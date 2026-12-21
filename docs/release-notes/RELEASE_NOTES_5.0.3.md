# volta-revival-dense 5.0.3

## Fixed

- **Muse-Glimmer tool calls without a wrapper.** In agent sessions the model also addresses a call to a tool
  (`to=<tool>`) and writes only its arguments, as `<atem:parameter name="k">v</atem:parameter>`, with no
  `invoke` or `function` element around them. 5.0.2 logged and dropped such a message, and the agent stopped;
  5.0.3 reads it as the recipient's call. The warning added in 5.0.2 found it during a 48-run comparison of
  opencode and DeepSeek Harness on four coding tasks.

## Changed

- **No output or thinking caps in the recommended Muse-Glimmer command.** `--default-thinking-budget 1024`
  is removed and `--default-max-tokens` is the whole context (1,048,576) instead of 16,384, in the README,
  the guide and `docker-compose.muse.yml`. A request without `max_tokens` can use the rest of its context, and
  the model reasons as long as it needs. Long reasoning was cut off at the old limits: in the comparison,
  two of four failed runs ended at 16,384 output tokens in the middle of the reasoning. Set either option to
  cap them again.
