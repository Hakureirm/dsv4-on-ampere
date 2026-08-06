# DeepSeek-V4-Flash on Ampere (A100 / A800, SM80)

Serving DeepSeek-V4-Flash-0731 on 8×A800 with SGLang — **the stock checkpoint, no
requantization, no repacking, one four-line change**.

SGLang already detects that DeepSeek-V4's routed experts are MXFP4 (`e2m1` nibbles with
`e8m0` block scales) and routes them to `Mxfp4MarlinMoEMethod`. That method is a Marlin
**W4A16** GEMM: the `e2m1` decode is bit manipulation, and nothing in the path uses an
instruction newer than SM80. It nonetheless refused to build below SM90.

Relax that one capability check and the model serves. Add the long-context work in
[#33297](https://github.com/sgl-project/sglang/pull/33297) and, on 8×A800 with a 1M
configured ceiling, that is **106 tok/s** single-stream and **96.44%** on the full GSM8K
set — matching the official DeepSeek endpoint graded the same way.

Read [what each part earns](#what-each-part-earns) before you judge either one.

---

## The change

`python/sglang/srt/layers/quantization/mxfp4_marlin_moe.py`, in
`process_weights_after_loading`:

```python
if not is_sm90_supported() and not is_sm120_supported():
    raise RuntimeError("MXFP4 Marlin requires SM90 or SM120.")
```

Gate on the Marlin floor (SM80) instead. That is the whole patch —
**[sgl-project/sglang#33589](https://github.com/sgl-project/sglang/pull/33589)**
(approved, awaiting merge). Until it lands, apply
[`patches/01-marlin-sm80-gate.patch`](patches/01-marlin-sm80-gate.patch).

### Why it is safe

A capability check is not a capability. This one encoded "nobody has tested SM80", not
"SM80 cannot do this":

- **Marlin is W4A16.** Weights are 4-bit, the math is fp16/bf16 tensor-core GEMM. No FP4
  arithmetic anywhere in the path, so no SM100 FP4 tensor cores; the kernels are
  `mma`-based, so no SM90 `wgmma` either.
- **`e2m1` unpacking is integer shifts and masks.** Nothing architecture-specific.
- **SGLang already documents this exact path for Hopper.** The DeepSeek-V4 cookbook tells
  H100/H200 users to run "the W4A16 MoE kernels (Marlin)". Ampere is the same path, one
  capability tier down.

## Launch

```bash
python3 -m sglang.launch_server \
  --model-path deepseek-ai/DeepSeek-V4-Flash-0731 \
  --tp 8 \
  --moe-runner-backend marlin \
  --attention-backend triton \
  --context-length 1000000 \
  --mem-fraction-static 0.78 \
  --chunked-prefill-size 16384 \
  --cuda-graph-max-bs 16 \
  --speculative-algorithm DSPARK \
  --speculative-dspark-block-size 3 \
  --reasoning-parser deepseek-v4 \
  --tool-call-parser deepseekv4 \
  --trust-remote-code \
  --port 30000
```

The flags that matter:

- `--moe-runner-backend marlin` — the point of the whole exercise.
- `--attention-backend triton` — the DSA / FlashMLA backends gate on SM90+.
- `--mem-fraction-static 0.78` — the stock MXFP4 weights are *smaller* than a W4A16
  requantization of them, so you can afford a higher static fraction than you might
  expect.
- `--speculative-*` — the checkpoint ships its own DSpark draft head; block size 3
  measured best here.

## Measured

8×A800-SXM4-80GB, SM80, TP=8, stock `deepseek-ai/DeepSeek-V4-Flash-0731`, no repacking,
Marlin MoE backend, `--context-length 1000000`.

These are the numbers from #33589, and they were taken on a tree that carried **both**
that gate and #33297. See [what each part earns](#what-each-part-earns).

**GSM8K**, full 1319 questions, greedy, thinking disabled, graded by numeric match on the
last number:

| | accuracy | tokens/question |
|---|---|---|
| 8×A800, this change | **96.44%** (1272/1319) | 129 |
| DeepSeek official API, same questions and grader | 96.29% (1270/1319) | 129 |

**Needle-in-a-haystack**, 3 context lengths × 3 depths, 4 keyword checks per cell — 9/9
clean:

| context | depth 0.1 | depth 0.5 | depth 0.9 |
|---|---|---|---|
| 4K | pass | pass | pass |
| 32K | pass | pass | pass |
| 128K | pass | pass | pass |

**Latency and throughput**, 256 output tokens, DSpark block size 3, graph capture up to
bs=16:

| prompt | cold prefill | prefix-cache hit | decode after |
|---|---|---|---|
| 16K | 5.1 s | 0.29 s | 111.4 tok/s |
| 64K | 19.0 s | 0.41 s | 108.8 tok/s |
| 128K | 42.6 s | 0.55 s | 100.6 tok/s |
| 218K | 63.9 s | 0.87 s | 69.4 tok/s |

**Concurrency**, up to the configured capture size:

| concurrency | 1 | 2 | 4 | 8 | 16 |
|---|---|---|---|---|---|
| aggregate tok/s | 106 | 146 | 233 | 291 | 330 |
| per-stream tok/s | 106 | 75 | 64 | 39 | 22 |

The longest context actually exercised is 218K. 1M is the configured ceiling, not a
tested length.

## What each part earns

Worth being precise about, because the two changes do different jobs:

| | without it |
|---|---|
| **#33589** (the gate) | The server does not start. `MXFP4 Marlin requires SM90 or SM120` at load. None of the numbers above exist. |
| **#33297** (long context) | The server runs, but the two costs below are charged against your *configured* ceiling rather than your actual content. At `--context-length 1000000` that is most of the decode time. |

The table above was measured with both applied. If you take only the gate, keep
`--context-length` close to what you actually need — we have not measured how the
ceiling tax behaves on the stock MXFP4 path, only that the mechanism is still there.

---

## Long-context work that is not upstream

[**sgl-project/sglang#33297**](https://github.com/sgl-project/sglang/pull/33297) — closed
after a maintainer said upstream has no plan to support SM80, which is a reasonable scope
call. A snapshot of its diff is
[`patches/02-longctx-pr33297.patch`](patches/02-longctx-pr33297.patch).

It targets two costs that are charged against the **configured ceiling** rather than
against the content you actually send — which is why they matter so much at
`--context-length 1000000`:

- **The indexer materialized a full-width intermediate** — a `[B, max_pages, head_dim]`
  tensor, roughly 553 MB per layer per decode step at a 1M ceiling. Replaced by a fused
  Triton kernel (gather + E4M3 decode + per-head dot + ReLU + weighted reduction in one
  pass) that materializes nothing.
- **The sparse decode kernel scanned the padded width.** In
  `flash_mla_sm120_triton.py`, `_tiled_sparse_decode_kernel_mh` looped over the full
  padded top-k width. `valid_topk` — the real entry count — was already loaded but used
  only as a *mask*, so padding tiles still issued their loads, dequant and both dots and
  discarded the results. Promoting the mask predicate to the loop bound:

  ```python
  loop_end = ((valid_topk + BLOCK_T - 1) // BLOCK_T) * BLOCK_T
  for tile_start in tl.range(0, loop_end, BLOCK_T, num_stages=LOOP_STAGES):
  ```

  Per-element semantics are unchanged. vLLM's Ampere path arrives at the same place from
  the other direction, passing `seqused_k=valid_counts` to a varlen FA2 kernel.

The snapshot is taken against SGLang as of when #33297 was open and will need rebasing.

## Related upstream PRs

| PR | what | state |
|---|---|---|
| [#33589](https://github.com/sgl-project/sglang/pull/33589) | Let Ampere use the MXFP4 Marlin MoE path | approved, open |
| [#33414](https://github.com/sgl-project/sglang/pull/33414) | auto-round GPTQ MoE: un-invert the Marlin branch | open |
| [#33297](https://github.com/sgl-project/sglang/pull/33297) | Fused paged indexer + sparse decode loop bound | closed |
| [#33194](https://github.com/sgl-project/sglang/issues/33194) | The bug report this started from | closed |

## Dead ends, so you can skip them

The obvious approach — convert the checkpoint into something Ampere is known to accept —
is unnecessary, and we went a long way down it before checking whether it was needed:

- **Requantizing the experts to W4A16.** Marlin consumes the stock MXFP4 weights
  directly, and uses *less* memory than a requantized copy.
- **Repacking the MXFP4 checkpoint.** Also unnecessary. Worth one warning regardless: in
  that path `e8m0` scales are silently zeroed by a `copy_()` that performs a dtype
  conversion. Check that if you write any MXFP4 conversion code.
- **Checkpoint-loader fixes on top of the repacked layout.** Real bugs, correctly fixed,
  on a code path nothing needs to take.

## Status

Ampere is not a supported platform for DeepSeek-V4 and there is no CI for it. Treat this
as community territory.

## License

The patches are derived from SGLang and carry its Apache-2.0 license. This documentation
is CC0 — copy it anywhere, no attribution needed.
