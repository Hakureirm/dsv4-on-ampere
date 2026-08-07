# Measurements

Every number in this repository comes from the run described here. Configurations that
are *not* being claimed are listed at the end, because an earlier version of this work
quoted numbers whose configuration it had not checked, and that is worth not repeating.

## Setup

| | |
|---|---|
| hardware | 8× A800-SXM4-80GB (SM80), NVLink, TP=8 |
| driver / CUDA | 590.44.01 / CUDA 13.0 |
| container | `lmsysorg/sglang:latest` (its compiled `sgl_kernel` wheel is used as-is) |
| SGLang | upstream `604d3561b0` + `patches/dsv4-sm80.patch`, injected via `PYTHONPATH` |
| checkpoint | `deepseek-ai/DeepSeek-V4-Flash-0731`, stock, no repacking |
| environment | **no `SGLANG_*` variables set** |

```bash
python3 -m sglang.launch_server \
  --model-path .../DeepSeek-V4-Flash-0731 --tp 8 \
  --moe-runner-backend marlin --attention-backend triton \
  --context-length 262144 --mem-fraction-static 0.78 \
  --chunked-prefill-size 16384 --cuda-graph-max-bs 16 \
  --trust-remote-code --port 30003
```

Speculative runs add `--speculative-algorithm DSPARK --speculative-dspark-block-size 3`
and change nothing else.

## Accuracy

**GSM8K**, full 1319-question set, greedy, thinking disabled, graded by numeric match on
the last number in the response (`bench/gsm8k.py`).

| | correct | accuracy |
|---|---|---|
| this patch | 1269 / 1319 | **96.21%** |
| this patch + DSpark | 1268 / 1319 | 96.13% |
| DeepSeek official API, same questions and grader | 1270 / 1319 | 96.29% |

Two questions separate this from the official endpoint; one separates speculative from
non-speculative. Both are inside run-to-run variation for this harness.

**Needle-in-a-haystack** (`bench/needle.py`), 3 lengths × 3 depths, 4 keyword checks per
cell. The needle is a Chinese passphrase embedded in Chinese filler, retrieved by a
question at the end.

| context | depth 0.1 | depth 0.5 | depth 0.9 |
|---|---|---|---|
| 4K | 4/4 | 4/4 | 4/4 |
| 32K | 4/4 | 4/4 | 4/4 |
| 128K | 4/4 | 4/4 | 4/4 |

Cold prefill on that same run: ~2 s at 4K, 6–12 s at 32K, 30–52 s at 128K. Actual prompt
lengths were 3.8K / 30.0K / 119.9K tokens.

## Throughput

Single-stream: 256 output tokens, greedy, `ignore_eos`, short prompt, three runs.

| | runs | median |
|---|---|---|
| this patch | 52.4 / 53.6 / 53.1 | **53.1 tok/s** |
| this patch + DSpark | 106.2 / 110.7 / 110.6 | **110.6 tok/s** |

Concurrency, measured as total output tokens ÷ wall clock with 4×C requests through C
workers, so ramp-up and tail are a smaller share:

| concurrency | 1 | 4 | 8 | 16 |
|---|---|---|---|---|
| aggregate tok/s | 92 | 208 | 252 | 291 |

The GSM8K run at concurrency 16 with DSpark reached **455 tok/s** aggregate over 1319
requests, which is the more representative steady-state figure — the table above includes
prefill in wall clock and runs only four waves per level.

## What is not being claimed

- **Anything above 128K context.** The longest prompt actually exercised is 119.9K. The
  server was configured with `--context-length 262144` and the patch removes the
  ceiling-proportional costs that used to make a high ceiling expensive, but 1M is
  untested here.
- **Any GPU other than 8×A800.** No A100, no A10, no Ada. The patch's guards are written
  to be conservative for those, but conservative is a design intention, not a measurement.
- **Non-DeepSeek-V4 models.** The changes outside `server_args.py` touch shared code
  paths; the reasoning for why they are inert elsewhere is in
  [ten-blockers.md](ten-blockers.md), but only DeepSeek-V4 was run.
- **Numbers from any other tree.** Earlier published figures for this hardware
  (105.7 tok/s and similar) came from a heavily modified deployment tree, not from this
  patch, and are not carried forward here.

## Reproducing

```bash
# GSM8K, full set, concurrency 16
python3 bench/gsm8k.py --url http://127.0.0.1:30003 \
    --model /path/to/DeepSeek-V4-Flash-0731 --concurrency 16

# needle grid
python3 bench/needle.py --url http://127.0.0.1:30003
```

Both speak the plain HTTP API and need only `requests`-free stdlib plus the GSM8K test
set in JSONL (`question` / `answer` with the `#### N` convention).
