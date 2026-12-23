# Ridge fill for Muse-Glimmer (faster long prompts, off by default)

After [RidgeFill](https://arxiv.org/abs/2611.09709): for prompt tokens far from the end, only layers 0-39 run. Linear maps
fitted offline predict the keys and values layers 40-51 would have cached. The last 2,304 prompt tokens and all generated
tokens run every layer. Unlike the paper, the maps go straight to each layer's 512 key and value numbers instead of its
6,656-wide input: a ridge fit is linear in its targets, so the result is the same and the maps are 13 times smaller (82 MB).

To turn it on, put a map file beside the model (same name, ending `.ridge` instead of `.ninfer`) and start the server with
`NINFER_MUSE_RIDGE=1`. If the file is there but the variable is not set, the log says how to turn it on.

A ready map is attached to [release 5.1.0](https://github.com/ddominet/volta-revival-dense/releases/tag/v5.1.0). It was
fitted for, and only works with, WaveCut's uncensored file
[Muse-Glimmer-1.5-30B-Uncensored-NVFP4-ninferall-v4.ninfer](https://huggingface.co/WaveCut/Muse-Glimmer-1.5-30B-Uncensored-NVFP4-NInfer-all). Do not rename it for another model: the predictions would be wrong.

| Variable | Meaning |
|---|---|
| `NINFER_MUSE_RIDGE` | `1` = on, with the map file beside the model; a path = on, with that file; unset or `0` = off |
| `NINFER_MUSE_RIDGE_SPLIT` | first predicted layer (default: the file's first split) |
| `NINFER_MUSE_RIDGE_TAIL` | prompt tokens at the end that run every layer (default 2304) |
| `NINFER_MUSE_RIDGE_MIN_NEW` | only prompts with at least this many uncached tokens (default 8192) |
| `NINFER_MUSE_RIDGE_IMAGES` | also prompts with images (default `1`); set `0` for maps fitted without images |

A cached snapshot inside a predicted region is only resumed when at least 2,048 tokens follow it.

This combines with the page reader for long prompts; see `muse-long-prompts.md` for the loss of both together.

## Making a map file

You need the V100, the model file, a large UTF-8 text file (the published figures used 1.84M tokens of mixed text;
28 documents need at least 1.2M) and Python with NumPy. Use text like the prompts you expect. The model itself is not trained or changed.

1. Read the text and collect sums of what layers 40-51 receive and produce (about 6 minutes for 28 documents of 16K tokens):

   ```bash
   RIDGE_SPLITS=40 RIDGE_DOCS=28 ./build-v100/apps/ninfer-muse-bench models/MODEL.ninfer \
     --max-context 24576 --prefill-chunk 8192 --kv-dtype int8 --fmm-budget 0 \
     --longctx-eval corpus.txt --ridge-capture text
   ```

   This writes `text.train` and `text.held` (4 documents kept aside to check the fit).

2. For prompts with images, do the same with images. Put about 200 pictures in `img/` with the ending `.img` (PNG, JPEG or
   WebP content) and start the server with `NINFER_MUSE_RIDGE_CAPTURE=images NINFER_MUSE_RIDGE_SPLITS=40`, `--vision` and
   `--max-context 262144`. Then:

   ```bash
   python3 tools/ridge/capture_images.py http://127.0.0.1:8080 corpus.txt
   touch images.go   # in the server's folder; the next prompt writes the file `images`
   ```

3. Fit the maps on the CPU (seconds on 10 cores) and pack them beside the model:

   ```bash
   python3 tools/ridge/fit_maps.py fit40.bin 40 0.003 text.held text.train,images
   python3 tools/ridge/pack_maps.py models/MODEL.ridge 40=fit40.bin
   ```

   Without step 2, use `text.train` alone and also set `NINFER_MUSE_RIDGE_IMAGES=0`.

4. Check the loss on held-out text: `ninfer-muse-bench` with the options of step 1, `--ridge-eval models/MODEL.ridge`
   instead of `--ridge-capture`, and `RIDGE_CFG=40:2304` in the environment.

Measured (KLD to exact prefill, 6 held-out documents of 20K tokens, natural / far copy): split 40 0.0008 / 0.0029,
split 36 0.0017 / 0.14. With text-only maps on 4 documents: split 44 0.0005 / 0.0003, split 32 0.0033 / 0.046. Layer 39's
keys and values must be exact: predicting them breaks verbatim copying.
