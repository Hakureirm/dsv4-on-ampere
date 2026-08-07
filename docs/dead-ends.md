# Dead ends

Three days of work that solved a problem which did not exist. Recorded because the
reasoning that led there is reasonable, which is what makes it worth warning about.

## The chain

1. **"FP4 experts have no route on Ampere."** This came from watching an FP4→FP8
   conversion path fail. The conclusion was drawn from one dispatch branch.
2. **So: requantize the experts to W4A16.** Built, worked, took days. 12.5 → 76.5 tok/s
   after a lot of tuning.
3. **Then: repack the checkpoint into the generic MXFP4 layout.** A conversion script,
   then six checkpoint-loader fixes on top of it, each a real bug, each correctly fixed.
4. **On the sixth fix it still did not work**, which finally prompted the question that
   should have come first: *why does this need repacking at all?*
5. **It does not.** `Fp8Config.is_fp4_experts` already auto-detects DeepSeek-V4's
   experts and routes them to `Mxfp4MarlinMoEMethod` — a Marlin W4A16 GEMM that has no
   architectural dependency past SM80. The only thing in the way was a capability check.

The stock checkpoint outperforms the requantized one *and* uses less memory.

## What not to build

- **W4A16 requantization of the experts.** Unnecessary. Marlin consumes the published
  MXFP4 weights directly.
- **MXFP4 repacking.** Unnecessary — and the path has its own trap, below.
- **Loader fixes for the repacked layout.** All real, all on a road nobody needs to take.

## The one thing worth keeping from that road

If you write any MXFP4 conversion or loading code:

**`e8m0` scales copied into a `uint8` buffer are converted numerically, not
reinterpreted.** An e8m0 byte of 120 denotes 2⁻⁷ ≈ 0.0078; assigned into a `uint8` it
becomes **0**. Most block scales silently become zero. Nothing raises. The first symptom
is a device-side assert deep inside a GEMM kernel, or — worse — plausible-looking
garbage.

```python
# wrong: numeric conversion
param.data[expert_id] = loaded_weight

# right: bit reinterpretation
if loaded_weight.dtype == torch.float8_e8m0fnu and param.dtype == torch.uint8:
    loaded_weight = loaded_weight.view(torch.uint8)
```

This is not Ampere-specific. It is in the patch here as blocker #9, and reported upstream.

## The transferable lesson

Two, and they are the same shape.

**Judging a road closed requires walking every branch, not one.** "FP4 has no route on
Ampere" was true of the branch that was checked and false of the dispatch chain as a
whole. The evidence covered less than the conclusion.

**Ask periodically why you are doing the current step, not just whether it works.** Every
one of those six loader fixes was correct. Being correct kept the chain moving and
suppressed the question of whether the chain should exist. The smoother the debugging
goes, the easier it is to forget to ask.
