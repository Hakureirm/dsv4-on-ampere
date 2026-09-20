

# DeepSeek-V4-Flash on Ampere (A100 / A800, SM80)

Serving DeepSeek-V4-Flash on 8×A800 with SGLang — **the stock checkpoint, no
requantization, no repacking, no environment variables**.

| | measured on 8×A800-SXM4-80GB, TP=8 |
|---|---|
| single-stream decode | **110.6 tok/s** with the checkpoint's DSpark draft head · 53.1 without |
| concurrent aggregate | 455 tok/s |
| GSM8K, full 1319 questions | **96.21%** · 96.13% with speculative decoding |
| — DeepSeek official API, same questions and grader | 96.29% |
| needle-in-a-haystack, 3 lengths × 3 depths | **9/9** |
| cold prefill | ~2 s at 4K · 6–12 s at 32K · 30–52 s at 128K |

Everything above comes from one build: upstream SGLang at `604d3561b0` plus
[`patches/dsv4-sm80.patch`](patches/dsv4-sm80.patch), nothing else. The same work is
upstream as [sgl-project/sglang#33589](https://github.com/sgl-project/sglang/pull/33589).

**Ampere is not a supported platform for DeepSeek-V4 and has no CI.** Treat this as
community territory.

---

## Quick start

```bash
git clone https://github.com/sgl-project/sglang && cd sglang
git checkout 604d3561b0
git apply /path/to/dsv4-sm80.patch

PYTHONPATH=$PWD/python python3 -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4-Flash-0731 \
  --tp 8 \
  --moe-runner-backend marlin \
  --attention-backend triton \
  --context-length 262144 \
  --mem-fraction-static 0.78 \
  --chunked-prefill-size 16384 \
  --cuda-graph-max-bs 16 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 3 \
  --trust-remote-code \
  --port 30000
```

The compiled `sgl_kernel` wheel from `lmsysorg/sglang:latest` works as-is; only the
Python tree needs the patch. That is how every number above was produced.

Flags that matter, and why:

- `--moe-runner-backend marlin` — the whole point. SGLang detects DeepSeek-V4's MXFP4
  experts and routes them to a Marlin **W4A16** GEMM, the same path the official cookbook
  recommends for H100. Nothing in it needs an instruction newer than SM80.
- `--attention-backend triton` — cosmetic, in fact. DeepSeek-V4 overrides
  `attention_backend` to `dsv4` unconditionally (`arg_groups/overrides.py`), so the flag
  is ignored for this model. Kept because it appears in most published recipes and its
  absence would read as an omission.
- `--mem-fraction-static 0.78` — the stock MXFP4 weights are *smaller* than a W4A16
  conversion of them, so you can afford more than you might expect.
- `--speculative-*` — the checkpoint ships its own DSpark draft head. It needs nothing
  extra on this hardware and roughly doubles single-stream decode.

No `SGLANG_*` variables. The patch makes every capability decision in code; if you find
yourself needing an env override, that is a bug worth reporting.

## What the patch does

Ten distinct failures stand between stock SGLang and a running server on SM80. The
capability gate everyone finds first is one of them — and not the one you hit first.
[**docs/ten-blockers.md**](docs/ten-blockers.md) walks through each with its exact error,
where it comes from, and how it is resolved.

The short version of the shape, because that is the interesting part:

| kind | count | examples |
|---|---|---|
| real hardware limits | 4 | thread-block clusters; DeepGEMM's `arch_major in {9,10}` assert; Triton's `fp8e4nv`; TileLang's SM89 FP8 MMA |
| upstream bugs, nothing to do with Ampere | 2 | the Torch indexer's self-contradicting shape contract; e8m0 scales silently zeroed by a numeric copy |
| dispatch naming architectures instead of asking about capabilities | 3 | FlashMLA selected for everything that is not SM120, including architectures with no build at all |
| a capability check standing in for a capability | 1 | `MXFP4 Marlin requires SM90 or SM120` |

Only the last is Ampere-specific. The rest bite any architecture nobody has enumerated
yet.

## Do not start where we started

We spent three days on a W4A16 requantization pipeline, then an MXFP4 repacking script,
then six loader fixes on top of that — all of it solving a problem that did not exist,
because we never went back and asked *why* repacking was necessary. The dispatch chain
had a second branch we had not walked.

[**docs/dead-ends.md**](docs/dead-ends.md) records what not to build, including one trap
worth knowing even if you never touch Ampere: `e8m0` scales copied into a `uint8` buffer
convert *numerically*, so a scale byte of 120 (meaning 2⁻⁷) lands as 0 and the whole
block silently zeroes.

## Reproducing the numbers

[`bench/`](bench) has the two harnesses used above — GSM8K over the full 1319-question
set with machine grading, and the needle grid. Both talk to the server's HTTP API and
need no framework. The GSM8K harness also expects a local JSONL test set with `question`
and `answer` fields (default `gsm8k_test.jsonl`). [**docs/measurements.md**](docs/measurements.md) records what was run,
on what, and what came out — including the configurations that are deliberately *not*
being claimed.

## Related upstream

| | |
|---|---|
| [#33589](https://github.com/sgl-project/sglang/pull/33589) | this work, upstream |
| [#33297](https://github.com/sgl-project/sglang/pull/33297) | earlier fused-indexer PR, closed; its kernel work is included here |
| [#33271](https://github.com/sgl-project/sglang/pull/33271) | the original SM80 line, closed |
| [#33194](https://github.com/sgl-project/sglang/issues/33194) | the bug report this started from |

## License

The patch is derived from SGLang and carries its Apache-2.0 license. The documentation is
CC0 — copy it anywhere, no attribution needed.
