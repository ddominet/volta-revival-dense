# volta-revival-dense 5.1.1

## Fixed

- **Muse-Glimmer with `--device N` above 0.** The server loaded the model on the chosen GPU, then aborted on
  its first request with `cudaErrorInvalidResourceHandle`. CUDA keeps the current device per thread, and the
  threads that run Muse-Glimmer requests never selected theirs, so they stayed on device 0. Every such thread
  now selects the model's GPU, with one or several concurrent requests and when scoring tokens. If the batch
  worker cannot select it, the server stops at startup with the error. All earlier versions with Muse-Glimmer
  (5.0 to 5.1.0) are affected.

Reported, with the cause and a tested patch, by @odyssey1794 in
[volta-revival-35B#2](https://github.com/ddominet/volta-revival-35B/issues/2).

Servers on `--device 0`, or with a single GPU visible to the process, never had the problem and need no change.
Qwen3.8-27B serving is not affected. The ridge map attached to
[release 5.1.0](https://github.com/ddominet/volta-revival-dense/releases/tag/v5.1.0) works unchanged.
