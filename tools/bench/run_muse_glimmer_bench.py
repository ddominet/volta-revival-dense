#!/usr/bin/env python3
"""Muse-Glimmer serving benchmark used for the volta-revival-dense 5.0 and 5.1 README tables.

  run_muse_glimmer_bench.py --url http://127.0.0.1:8080 --corpus wikitext-2-test.txt --out results.jsonl \
      [--sections decode,cold,warm,sessions,uneven,images,during] [--images DIR]

Every request goes to OpenAI Chat Completions with greedy sampling and thinking off (except the math
decode case), and every figure is taken from the server's `timings` object. Long prompts are WikiText-2
test text with a unique first line, so prefix reuse cannot serve one prompt from another, and one fact
placed in the middle; `tag` records whether the answer repeated it.

`--corpus` is the WikiText-2 test split as one text file (the `wikitext-2-v1` test set, 1,256,449 bytes).
`--images` is a folder of PNG files; each is sent twice (the second time it comes from the image cache).
"""
import argparse
import base64
import concurrent.futures as cf
import json
import statistics
import threading
import time
import urllib.request
import uuid
from pathlib import Path

CHARS_PER_TOKEN = 4.055
TAG = "OMEGA-7493-V100"
NEEDLE = f"\n\nApollo-Nine Registry Entry: The assigned identification tag for project Apollo-Nine is {TAG}.\n\n"
QUESTION = ("\n\nQuestion: According to the Apollo-Nine Registry Entry in the text above, what is the assigned "
            "identification tag for project Apollo-Nine? State the exact tag first, then summarize three other "
            "topics mentioned in the compilation.")
LENGTHS = {"2k": 2048, "8k": 8192, "15k": 15000, "30k": 30000, "60k": 60000, "121k": 121000,
           "261k": 261000, "512k": 500000, "1m": 990000}
DECODE_CASES = {
    "math": ("Give a detailed derivation of the exact probability distribution of the number of cycles "
             "in a uniformly random permutation. Derive and check the recurrence and the expectation "
             "and variance. Work through n=4 with exact fractions and verify by enumeration.", True, 0.0, 512),
    "code": ("Write a complete Python package for an append-only event store with snapshots, "
             "crash recovery, a command-line interface, and tests. Include all source files "
             "and a runnable example.", False, 0.6, 512),
    "story": ("Write the first 2,000 words of a mystery set in an isolated mountain observatory "
              "during a power outage. Use concrete clues, dialogue and an unreliable witness.", False, 0.6, 512),
}
TOPICS = ["a lighthouse keeper", "a lost robot", "a desert caravan", "a submarine crew"]

ARGS = None
CORPUS_TEXT = ""


def corpus(tokens, offset=0):
    chars = int(tokens * CHARS_PER_TOKEN)
    start = offset % len(CORPUS_TEXT)
    return (CORPUS_TEXT * (chars // len(CORPUS_TEXT) + 2))[start:start + chars]


def document(tokens):
    body = corpus(tokens - 120)
    mid = len(body) // 2
    return (f"Session {uuid.uuid4().hex}. Below is a compilation of reference articles. Answer the question at "
            "the end.\n\n" + body[:mid] + NEEDLE + body[mid:])


def post(body, timeout=5400):
    body = {"model": ARGS.model, **body}
    req = urllib.request.Request(ARGS.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        data = json.load(response)
    return data, time.monotonic() - started


def chat(messages, max_tokens):
    data, wall = post({"messages": messages, "max_tokens": max_tokens, "temperature": 0,
                       "chat_template_kwargs": {"enable_thinking": False}})
    t = data.get("timings", {})
    text = data["choices"][0]["message"].get("content") or ""
    return {"wall_s": round(wall, 3), "prompt_n": t.get("prompt_n"), "cache_n": t.get("cache_n"),
            "ttft_s": round((t.get("prompt_ms") or 0) / 1000, 3),
            "prefill_tps": round(t.get("prompt_per_second") or 0, 1),
            "decode_tps": round(t.get("predicted_per_second") or 0, 1),
            "completion": data.get("usage", {}).get("completion_tokens"), "tag": TAG in text, "text": text}


def log(out, record):
    record.pop("text", None)
    out.write(json.dumps(record) + "\n"); out.flush()
    print(json.dumps(record), flush=True)


def edit_fixture():
    lines = ["DEFAULT_TIMEOUT = 30", ""]
    for index in range(24):
        lines.extend((f"def encode_{index}(value: int) -> str:",
                      f'    """Encode the value for record {index}."""',
                      f'    return f"record-{index}:{{value + {2 * index + 3}:08d}}"', ""))
    original = "\n".join(lines)
    prompt = ("Change only DEFAULT_TIMEOUT from 30 to 45. Return the entire modified file in one "
              "Python code block. Preserve all other lines.\n\n" f"```python\n{original}```")
    return prompt, original.replace("DEFAULT_TIMEOUT = 30", "DEFAULT_TIMEOUT = 45", 1)


def section_decode(out):
    """Short prompts by task: one cold request and three repeats each."""
    edit_prompt, expected = edit_fixture()
    cases = [("math", *DECODE_CASES["math"]), ("edit", edit_prompt, False, 0.0, 1600),
             ("code", *DECODE_CASES["code"]), ("story", *DECODE_CASES["story"])]
    for name, prompt, thinking, temperature, limit in cases:
        for trial in range(4):
            data, _ = post({"messages": [{"role": "user", "content": prompt}], "max_completion_tokens": limit,
                            "temperature": temperature, "top_p": 0.95, "seed": 7,
                            "chat_template_kwargs": {"enable_thinking": thinking}}, 1800)
            t, msg = data["timings"], data["choices"][0]["message"]
            record = {"phase": "decode", "case": name, "trial": trial, "prompt_n": t.get("prompt_n"),
                      "completion": data["usage"].get("completion_tokens"),
                      "decode_tps": round(t.get("predicted_per_second") or 0, 1)}
            if name == "edit":
                block = (msg.get("content") or "").partition("```python\n")[2].partition("```")[0]
                record["edit_exact"] = block.rstrip() == expected.rstrip()
            log(out, record)


def section_cold(out):
    for name in LENGTHS:
        log(out, {"phase": "cold", "length": name,
                  **chat([{"role": "user", "content": document(LENGTHS[name]) + QUESTION}], 256)})


def section_warm(out):
    """A cached conversation gets a ~4K-token tool result."""
    for name in ("8k", "30k", "121k"):
        first = [{"role": "user", "content": document(LENGTHS[name]) + QUESTION}]
        r1 = chat(first, 256)
        log(out, {"phase": "warm-first", "length": name, **dict(r1)})
        follow = first + [{"role": "assistant", "content": r1["text"]},
                          {"role": "user", "content": "Here is a new tool result:\n\n" + corpus(4096, 777777)
                           + "\n\nSummarize what the new tool result adds, in three sentences."}]
        r2 = chat(follow, 256)
        log(out, {"phase": "warm-turn", "length": name, "new_tokens": r2["prompt_n"], **r2})


def section_sessions(out):
    """1, 2 and 4 sessions with a one-line story request each, 256 tokens, three runs."""
    def one(i):
        data, wall = post({"messages": [{"role": "user", "content": "Write a short story about %s. (%s)"
                                         % (TOPICS[i], uuid.uuid4().hex[:6])}],
                           "max_tokens": 256, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = data["timings"]
        return t["predicted_n"], t["predicted_per_second"]
    for run in range(3):
        for streams in (1, 2, 4):
            started = time.monotonic()
            with cf.ThreadPoolExecutor(streams) as pool:
                results = list(pool.map(one, range(streams)))
            wall = time.monotonic() - started
            log(out, {"phase": "sessions", "run": run, "streams": streams,
                      "total_tps": round(sum(n for n, _ in results) / wall, 1),
                      "per_session_decode": [round(d, 1) for _, d in results]})


def section_uneven(out):
    """Four sessions of 560K, 220K, 110K and 55K tokens sent at once."""
    sizes = [560000, 220000, 110000, 55000]
    started = time.monotonic()
    with cf.ThreadPoolExecutor(len(sizes)) as pool:
        results = list(pool.map(lambda n: chat([{"role": "user", "content": document(n) + QUESTION}], 256), sizes))
    for n, r in zip(sizes, results):
        log(out, {"phase": "uneven", "target_tokens": n, **r})
    log(out, {"phase": "uneven-done", "wall_s": round(time.monotonic() - started, 1)})


def section_images(out):
    for path in sorted(Path(ARGS.images).glob("*.png")):
        image = base64.b64encode(path.read_bytes()).decode()
        for run in range(2):
            data, wall = post({"max_tokens": 60, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False},
                               "messages": [{"role": "user", "content": [
                                   {"type": "image_url", "image_url": {"url": "data:image/png;base64," + image}},
                                   {"type": "text", "text": "Name the two shapes with their colours and read the "
                                                            "text exactly. " + uuid.uuid4().hex[:6]}]}]})
            t = data["timings"]
            log(out, {"phase": "image", "file": path.name, "run": run, "prompt_n": t["prompt_n"],
                      "ttft_s": round(t["prompt_ms"] / 1000, 3), "wall_s": round(wall, 2),
                      "answer": (data["choices"][0]["message"].get("content") or "")[:200]})


def section_during(out):
    """Short requests 20, 150 and 270 s into reading one 500K-token prompt."""
    long_result = {}
    def long_request():
        long_result["r"] = chat([{"role": "user", "content": document(500000) + QUESTION}], 32)
    thread = threading.Thread(target=long_request); thread.start()
    started = time.monotonic()
    for at in (20, 150, 270):
        time.sleep(max(0.0, at - (time.monotonic() - started)))
        data, wall = post({"messages": [{"role": "user", "content": "Count from 1 to 60. " + uuid.uuid4().hex[:6]}],
                           "max_tokens": 120, "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}})
        t = data["timings"]
        log(out, {"phase": "during", "at_s": at, "decode_tps": round(t["predicted_per_second"], 1),
                  "wall_s": round(wall, 2)})
    thread.join()
    log(out, {"phase": "during-long", **long_result["r"]})


SECTIONS = {"decode": section_decode, "cold": section_cold, "warm": section_warm, "sessions": section_sessions,
            "uneven": section_uneven, "images": section_images, "during": section_during}


def main():
    global ARGS, CORPUS_TEXT
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8080")
    parser.add_argument("--model", default="muse-glimmer-1.5-30b")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--sections", default="decode,cold,warm,sessions,uneven,during")
    parser.add_argument("--images", help="folder of PNG files for the images section")
    ARGS = parser.parse_args()
    CORPUS_TEXT = Path(ARGS.corpus).read_text(encoding="utf-8")
    with open(ARGS.out, "a") as out:
        for name in ARGS.sections.split(","):
            if name == "images" and not ARGS.images:
                parser.error("the images section needs --images")
            SECTIONS[name](out)


if __name__ == "__main__":
    main()
