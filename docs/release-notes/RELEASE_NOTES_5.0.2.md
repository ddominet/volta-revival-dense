# volta-revival-dense 5.0.2

This release makes Muse-Glimmer usable by coding agents.

## Fixed

- **Muse-Glimmer tool calls.** The server read a tool call only in the release's ATEM markup
  (`<atem:invoke name="f"><atem:parameter name="k">…`) and dropped anything else without a warning. In agent
  sessions the model also writes a call addressed to the tool (`to=<tool>`) as
  `<function name=f><parameter name=k>…</parameter></function>`, or as a plain JSON object of arguments.
  Those turns ended with neither an answer nor a call (`finish_reason: stop`, empty content), and an
  agent stopped after its first step. 5.0.2 reads all three forms: `invoke` or `function`, with or without
  the `atem:` prefix, quoted or bare names; a call without a name takes the message's recipient; a plain
  JSON body is the recipient's call.
- **Diagnostics.** A tool message that still yields no call is logged with its recipient and body, and a
  turn the model ends with no answer and no tool call is logged with its raw text.

On the V100, three coding tasks graded with hidden tests (a bug fix, an implementation from a docstring,
a two-file feature), with opencode 2.4.1 and DeepSeek Harness 0.3.0-rc.4: Muse-Glimmer went from 0 of 3 to
3 of 3 with each; Qwen3.8-27B is unchanged.

## Unchanged

Answers without tools and tool calls already written as ATEM markup are parsed as in 5.0.1.
