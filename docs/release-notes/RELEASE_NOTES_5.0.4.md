# volta-revival-dense 5.0.4

## Fixed

- **Muse-Glimmer tool arguments as `key: value` lines.** Without a thinking budget (the recommended setup
  since 5.0.3) the model also writes a call addressed to a tool (`to=<tool>`) as YAML-style lines, one
  argument per line (`file_path: api.py`), often several calls in one turn. 5.0.3 logged and dropped such a
  message, and the agent stopped. When every non-empty line of the message is a `key: value` pair, 5.0.4 reads
  it as the recipient's call; each value is read as JSON when it parses (`limit: 5` is a number) and kept as a
  string otherwise. Any other text is still reported, not guessed at.

## Measured

Four coding tasks graded with hidden tests (a multi-file debugging task, an expression evaluator from a
docstring, a bug report without a failing test, a rate limiter from a docstring), three runs each, with
opencode 2.4.1 and DeepSeek Harness 0.3.0-rc.4, without output or thinking caps:

| | opencode | DeepSeek Harness |
|---|---|---|
| Muse-Glimmer 1.5 30B Uncensored, 5.0.3 | 12/12 | 9/12 |
| Muse-Glimmer 1.5 30B Uncensored, 5.0.4 | 12/12 | 12/12 |
