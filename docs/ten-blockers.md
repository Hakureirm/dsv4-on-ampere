# The ten blockers

Everything below was reproduced by running it on 8×A800 (SM80, TP=8) against upstream
SGLang at `604d3561b0`, adding one fix at a time and relaunching. They are numbered in
the order the code reaches them, which is *not* the order of importance.

A note on why the order matters: the capability gate in #3 is the one people find by
reading the source, because its error message names the architecture. It is the third
thing that actually stops you, and clearing it alone moves the crash later rather than
away.

---

## 1. DeepGEMM is imported conditionally and called unconditionally

```
File ".../sglang/kernels/ops/layernorm/mhc.py", line 848, in mhc_pre
File ".../srt/layers/deep_gemm_wrapper/entrypoint.py", line 245, in tf32_hc_prenorm_gemm
    deep_gemm.tf32_hc_prenorm_gemm(x, fn, out, sqrsum, num_splits=num_splits)
NameError: name 'deep_gemm' is not defined
```

`deep_gemm_wrapper/configurer.py` already gets this right — `_compute_enable_deep_gemm()`
returns `False` for `sm_version < 90`, so `entrypoint.py` never imports the module. The
mHC prenorm path in `mhc.py` then selects itself on a *different* signal:

```python
if envs.SGLANG_OPT_DEEPGEMM_HC_PRENORM.get():   # default True
```

The capability was computed correctly and not consulted. Nothing checks that the flag's
precondition holds.

**Fix.** Clear the flag for capability 8.x in `server_args.py`, in the same `if/elif`
chain where SM120 and ROCm already declare what they cannot use.

---

## 2. `topk_v2` needs thread-block clusters

```
.../jit_kernel/csrc/deepseek_v4/topk_v2.cuh(109): error: __cluster_dims__ is not
    supported for this GPU architecture
.../jit_kernel/csrc/deepseek_v4/topk_v2.cuh(222): error: namespace
    "cooperative_groups" has no member "this_cluster"
4 errors detected in the compilation of ".../arch_8.0.../cuda.cu"
```

A genuine hardware limit — thread-block clusters arrive with SM90. This is not a gate
that can be relaxed; the kernel cannot exist on Ampere.

**Fix.** `SGLANG_OPT_USE_TOPK_V2 = False` for capability 8.x, alongside #1. Upstream
already does exactly this for SM120 ("requires >99KB SMEM") and for ROCm ("neither exists
on ROCm"), each with its own reason. Ampere is a third reason for the same conclusion.

---

## 3. The MXFP4 Marlin capability check

```
RuntimeError: MXFP4 Marlin requires SM90 or SM120.
```

From `mxfp4_marlin_moe.py::process_weights_after_loading`. This is the one that looks
like the whole problem, and it is the only Ampere-specific item in the list.

It is also demonstrably a check standing in for a capability. Marlin is a **W4A16** GEMM:
weights are 4-bit, the arithmetic is fp16/bf16 tensor-core, `e2m1` unpacking is integer
shifts and masks. No FP4 tensor cores, no `wgmma`. Once the check accepts SM80, SGLang
selects Marlin for Ampere by itself and says so:

```
You are running Marlin kernel with bf16 on GPUs before SM90.
You can consider change to fp16 to achieve better performance if possible.
```

**Fix.** Gate on the Marlin floor instead of naming two architectures.

---

## 4. FlashMLA is dispatched to architectures it was never built for

```
File ".../srt/layers/attention/deepseek_v4_backend.py", line 1735, in forward
    o = flash_mla_with_kvcache(
File ".../sgl_kernel/flash_mla.py", line 269, in _flash_mla_with_kvcache_sched_meta
    torch.ops.sgl_kernel.sparse_decode_fwd.default(
RuntimeError: Unsupported architecture for sparse decode fwd
```

The dispatch reads:

```python
if _is_sm120:
    ... flash_mla_with_kvcache_sm120(...)   # portable Triton path
else:
    ... flash_mla_with_kvcache(...)         # AOT CUDA kernel
```

`flash_mla_with_kvcache` is an arch-conditional AOT build. `kernels/aot/cmake/flashmla.cmake`
emits `sm_90a` (CUDA > 12.4) and `sm_100f` (CUDA > 12.8, and its own comment notes that
`sm_100f` covers all `sm_10x`). Confirm it on the shipped wheel:

```console
$ cuobjdump --list-elf .../sgl_kernel/flashmla_ops.abi3.so | grep -oE 'sm_[0-9]+[a-z]*' | sort -u
sm_100a
sm_103a
sm_90a
```

The polarity is backwards: everything that is *not* SM120 is assumed to have the CUDA
kernel, so an architecture nobody enumerated gets dispatched into a kernel that does not
exist for it. The condition should name the architectures that *do* have a build.

**Fix, and a warning about how to write it.** The obvious version — hardcode the
capability tuples from the cmake — is what we tried first, and it is wrong twice over: it
misses `10.1`/`10.2` (because `sm_100f` covers the family), and it cannot see the CUDA
version conditions that decide whether `sm_90a` was emitted at all. Restating a build
matrix in Python guarantees it goes stale.

What ships here only redirects `major < 9`: precisely the set with no build under any
CUDA version, and precisely the set that crashes today. Nothing that works keeps working
by accident.

---

## 5. The SM120 FlashInfer path is defaulted into by everything that is not SM120

```
File ".../sglang/kernels/ops/attention/flash_mla_sm120.py", line 459, in _flash_mla_flashinfer
File ".../flashinfer/mla/_sparse_mla_sm120.py", line 292, in get_sparse_mla_sm120_module
RuntimeError: No supported CUDA architectures found for major versions [12].
```

Having been routed to the "portable" path by #4, we land in `flash_mla_sm120.py`, whose
default backend is `flashinfer` — a CUTLASS module compiled for SM120 only.

The same inversion as #4, one layer down. An architecture reaches this file *because* it
has no CUDA sparse-decode kernel; defaulting it into another kernel that also does not
exist trades one crash for another.

**Fix.** When the default is `flashinfer` and the device is not SM120, pick the Triton
implementation. Behaviour on SM120 itself is untouched.

---

## 6. Triton on SM80 has no `fp8e4nv`

```
triton.compiler.errors.CompilationError: at 1:0:
def _tiled_sparse_decode_kernel(
ValueError("type fp8e4nv not supported in this architecture.
            The supported fp8 dtypes are ('fp8e4b15', 'fp8e5')")
```

A kernel whose *signature* carries an `fp8e4nv` pointer fails to compile on Ampere, which
has no FP8 at all. A real hardware limit.

**Fix.** Take the KV cache in as `uint8` and decode E4M3 in software — mask, shift,
reassemble — inside the kernel. `_e4m3_scaled` in `flash_mla_sm120_triton.py`.

While that kernel was being rewritten, one more thing was worth fixing: it iterated over
the full padded top-k width, using `valid_topk` only as a mask. Padding tiles still
issued their loads, dequant and both dots, then threw the results away — that single
kernel was **74% of decode GPU time**. Promoting the mask predicate to the loop bound:

```python
loop_end = ((valid_topk + BLOCK_T - 1) // BLOCK_T) * BLOCK_T
for tile_start in tl.range(0, loop_end, BLOCK_T, num_stages=LOOP_STAGES):
```

Per-element semantics unchanged. vLLM's Ampere path reaches the same place from the other
direction, passing `seqused_k=valid_counts` to a varlen FA2 kernel.

---

## 7. The c4 indexer's DeepGEMM route asserts on architecture

```
File ".../srt/layers/attention/dsv4/indexer.py", line 774, in forward_c4_indexer
File ".../deep_gemm/__init__.py", line 207, in fp8_paged_mqa_logits
tvm.error.InternalError: Assertion error (/deepgemm/csrc/apis/attention.hpp:299):
    (arch_major == 10 and (num_heads == 8 or 16 or 32 or 64))
    or (arch_major == 9 and (num_heads == 32 or 64))
```

Hit during CUDA-graph capture, i.e. after weight loading succeeds. A real limit inside
DeepGEMM.

**Fix.** Route the indexer off DeepGEMM for capability 8.x — which leads directly into
the next two.

---

## 8. The Torch indexer reference cannot run anywhere

```
File ".../srt/layers/attention/dsv4/indexer.py", line 87, in fp8_paged_mqa_logits_torch
    assert seq_lens.shape == (batch_size,)
AssertionError
```

This one is not about Ampere. The caller does:

```python
if _c4sl.dim() == 1 and not _use_tilelang and not _use_aiter:
    _c4sl = _c4sl.unsqueeze(-1)
```

— it makes `c4_seq_lens` 2-D for every path that is neither TileLang nor aiter — and the
Torch reference then asserts it is 1-D. **That combination cannot execute on any
architecture.** Nobody had noticed because nobody lands on it: SM120 uses TileLang,
ROCm uses aiter, Hopper and Blackwell use DeepGEMM.

Worth reporting on its own merits.

---

## 9. e8m0 block scales are silently zeroed

```
tvm.error.InternalError: Failed at .../gemm/marlin/gptq_marlin.cuh:753:
    CUDA error: device-side assert triggered
```

A device-side assert inside Marlin, at generation time, after everything loads cleanly.

The cause is at load. MXFP4 block scales ship as `float8_e8m0fnu` for DeepSeek's
checkpoints and as raw `uint8` for others (GPT-OSS), while the parameter buffer is always
`uint8`. Copying one into the other **converts numerically**: an e8m0 byte of 120 denotes
2⁻⁷ ≈ 0.0078, which lands in a `uint8` as **0**. Most of the block scales become zero and
nothing complains until a kernel chokes on the result.

**Fix.** Reinterpret the bits rather than convert them:

```python
if loaded_weight.dtype == torch.float8_e8m0fnu and param.dtype == torch.uint8:
    loaded_weight = loaded_weight.view(torch.uint8)
```

Also not about Ampere. If you are writing any MXFP4 conversion code, check this one.

---

## 10. TileLang's indexer needs the SM89 FP8 MMA

```
.../tilelang/3rdparty/cutlass/include/cute/arch/mma_sm89.hpp:88:
    static void cute::SM89_16x8x32_F32E4M3E4M3F32_TN::fma(...):
    block: [5,0,0], thread: [64,0,0]
    Assertion `0 && "Attempting to use SM89_16x8x32_F32E4M3E4M3F32_TN
                     without CUTE_ARCH_MMA_F32_SM89_ENABLED"` failed.
```

Having escaped DeepGEMM in #7, the natural next choice is TileLang — it is what SM120
uses. It issues an FP8 MMA that arrives with SM89. Ampere proper (8.0, 8.6) does not have
it; **Ada (8.9) does**, which is why the disable is gated on `get_device_sm() < 89` rather
than on `is_sm80_supported()`, whose real meaning is "compute capability major == 8".

With DeepGEMM (#7), the Torch reference (#8) and TileLang (#10) all excluded, the c4
indexer has no route left on Ampere. The fused Triton paged indexer in this patch is not
a performance optimisation here — it is the only implementation that runs.

It does happen to also remove the `[B, max_pages, head_dim]` intermediate the Torch path
materialises (~553 MB per layer per decode step at a 1M ceiling), which is why the gap
between a 256K and a 1M configured ceiling drops from 2.2× to a few percent.

---

## Not breaking other hardware

Every change is gated on capability 8.x, or narrowed to a case that provably cannot work
today:

| change | guard |
|---|---|
| `server_args` arm | `elif` after the SM120 arm, so only capability 8.x reaches it |
| TileLang disable | further gated on `get_device_sm() < 89`, leaving Ada alone |
| `_use_mla_fallback` | adds only `major < 9`; SM120 keeps its route, 9.x/10.x untouched |
| e8m0 reinterpretation | fires only for `float8_e8m0fnu` → `uint8`, which today silently zeroes |
| `mxfp4` loader attribute | set only when the caller has not set one |
| fused indexer | SM120 keeps `fp8_paged_mqa_logits_torch_sm120`; ROCm keeps aiter |
