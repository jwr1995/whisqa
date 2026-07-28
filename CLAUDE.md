# whisqa

PyPI packaging of the SPECOM-2025 WhiSQA non-intrusive speech quality (MOS) predictor. Upstream research code: `leto19/WhiSQA`. This repo is the redistributable, installable version — keep it small and keep the API stable.

## Conventions

**Commits: do not add a `Co-Authored-By` trailer.**

**Delegate chores and benchmarking to subagents.** Routine mechanical work — dependency bumps, lint sweeps, formatting, test scaffolding, file moves — and *all* benchmarking should be dispatched to a subagent rather than done inline. Throughput sweeps here are long-running and verbose; a subagent should run them and report the numbers and the conclusion.

Use `uv`. Python 3.12 for development; torch does not support 3.14, which is this machine's system Python.

## What the model actually is

This matters more than anything else in the repo, because it rules out most of the obvious optimisations:

```
waveform (B, T) → pad_or_trim to exactly 480,000 samples (30 s)
  → log_mel_spectrogram → (B, 80, 3000)
  → frozen Whisper-small encoder, output_hidden_states=True
  → ALL 13 hidden states, learned softmax-weighted sum → (B, 1500, 768)
  → BatchNorm1d → 4-layer TransformerEncoder (d=256) → attention pool → sigmoid → MOS
```

**There is no decoder.** No autoregression, no KV cache, no tokens. vLLM, TensorRT-LLM, continuous batching and paged attention are all aimed at generative decoding and do not apply here. Do not benchmark them.

**It needs all 13 encoder hidden states**, not just the final one. This is why faster-whisper / CTranslate2 is not a drop-in: `encode()` returns only the final layer.

**Shapes are 100% static.** `pad_or_trim` forces every input to 30 s / 1500 frames, and `PositionalEncoding` registers a fixed `(1, 1500, 256)` buffer. A 3 s clip costs exactly what a 30 s clip costs. Consequences: length bucketing and sort-by-duration are **no-ops** for GPU throughput, and `torch.compile(mode="reduce-overhead")` with CUDA graphs is an unusually good fit if the final partial batch is padded to a fixed B.

## Batching invariants

**Any batched path must produce results identical to batch=1.** `tests/test_batch.py` is the guard for the whole batching effort — run it after any change to the encoder wrapper or the feature extraction.

Two *separate* hazards live here. Do not conflate them; they have different signatures and different achievable tolerances.

### 1. Batch-composition dependence (a real bug, now exact)

Mel normalisation must use a **per-item** max, not a global one. A scalar `log_spec.max()` over the whole tensor makes the −80 dB dynamic-range floor depend on the loudest file in the batch, so scores become a function of batch composition and are non-deterministic across runs with different batch boundaries. Use `amax(dim=(-2,-1), keepdim=True)`.

Measured on this branch by reverting the fix: a single probe file moves by up to **1.2e-1** (0.6 MOS) at a *fixed* batch size purely by changing its neighbours' levels. With the fix, the same probe is **bit-identical** (spread 0.0) across eight randomised compositions on both GPUs, in bf16 and fp16.

**This is the discriminating test.** Composition dependence moves a score when the neighbours change; reduction-order noise does not. If you are unsure which you are looking at, hold the batch size fixed and vary only the neighbours.

### 2. Batch-size-dependent arithmetic (floating point, now bounded)

Different batch sizes can select different GEMM kernels. One instance of this was large enough to matter and is fixed:

**cuBLAS split-K accumulated in bf16.** PyTorch defaults `torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction` to `True`, which lets cuBLAS accumulate split-K partial sums in the input dtype. Whether a kernel splits K depends on M — here the batch size — so `B=1` took a split-K GEMV reducing in bf16 while `B>=2` took a GEMM reducing in fp32. The gap compounded through the 12 encoder layers (2.0e-2 RMS-relative at the last hidden state) and surfaced as **5.8e-4 (~0.004 MOS)** between `B=1` and `B=8`. `_exact_reduction` in `_models/whisper_wrapper.py` pins both the bf16 and fp16 flags to `False` around the encoder forward. That makes the encoder bit-identical at every batch size on sm_86, **does not change any `B>=2` result** (the fast path was already reducing in fp32), and cost nothing measurable — 146.9 ms vs 146.6 ms per batch of 16 on the 3090, inside run-to-run noise.

**`torch.stft` is not batch-invariant at B=1 on sm_86, and fp16 can see it.** Found when float16 became the default. On the 3090 every batch size **above one** produces a bit-identical float32 log-mel and a batch of **one** differs by up to 2.4e-7 — one float32 ulp at the mel's ~1.4 magnitude. bf16's 8-bit mantissa rounds that away at the cast, which is the only reason bf16 ever looked bit-exact end to end; fp16 carries it into the encoder and 12 layers amplify it. Nothing in `_exact_reduction` can reach it: fed identical mel, the fp16 encoder *is* bit-identical at every batch size on sm_86, verified per item and per hidden state. **The 2080 Ti does not have this — its mel is bit-identical at every batch size including one.**

**The two cards' residuals have different causes, and neither is the encoder's arithmetic on sm_86.** Full pairwise picture in fp16 over `B` in {1,2,4,8,16}, 16 real 30 s files:

| device | which pairs disagree | worst | cause |
|---|---|---|---|
| 3090 (sm_86) | `B=1` vs everything | 6.2e-5 (0.0003 MOS) | fp32 mel at `B=1`, amplified through 12 layers |
| 3090 (sm_86) | every pair with `B>=2` | 6.0e-8 | fp32 head only; encoder bit-identical |
| 2080 Ti (sm_75) | `B=1` and `B=2` vs `B>=4` | 1.4e-4 (0.0007 MOS) | memory-efficient SDPA restructures its reduction for a small batch dimension |
| 2080 Ti (sm_75) | every pair with `B>=4` | 6.0e-8 | fp32 head only |

So **`batch_size >= 4` is the regime where both cards agree to float32 head noise**, and the small-batch cases are the ones that move — which matters mainly when comparing `predict()` (always B=1) against a batched run. Same files in other dtypes on the 3090: float32 1.7e-6, bfloat16 6.0e-8.

**Ampere fp16 is not materially tighter than Turing fp16** — 6.2e-5 against 1.4e-4, one factor of two, not an order — so the fp16 tolerance stays at one fp16 ulp at the output magnitude (2^-10 × 0.3 ≈ 3e-4) for both. Tightening it to the observed Ampere number would be calibrating below the dtype's own resolution, which is the exact mistake recorded below. Tolerances live in `_BATCH_SIZE_ATOL` in `tests/test_batch.py` with the derivation.

**Do not assert an encoder property from a waveform.** `test_encoder_is_bit_exact_across_batch_sizes` used to score one probe item end to end, which folded the front end into a claim about the encoder. Under fp16 it passes at `seed=5` and fails at `seed=0` and `seed=6` — a coin flip on which probe item you look at. It now computes the mel once and slices it, and the front-end effect has its own test with its own bound.

### Correction to earlier notes in this file

An earlier revision of this file claimed "after the fix, B=1 vs B=8 agree to **2.4e-7** on the 3090" and that fp16 on the 2080 Ti was the looser case at ~3.8e-4. **That had it backwards and the tolerance derived from it (1e-4) was mis-calibrated.** 2.4e-7 is float32-level agreement; the shipped configuration runs the encoder in bf16, where a value near 0.3 is quantised in steps of 2.3e-3, so 2.4e-7 was never a property of the bf16 path. It was most likely a cuBLAS kernel-selection coincidence under the older torch 2.8.0+cu128 environment — when the same kernel happens to be chosen for `B=1` and `B=8` the encoder is bit-identical and only fp32 head noise remains, which is exactly that order. Re-resolving to torch 2.13.0+cu130 changed the heuristic, the `B=1` case started taking split-K, and the gate began failing at 3.2e-4.

Two lessons worth keeping:

- **Do not calibrate a tolerance from an observed number without checking it against the precision of the dtype it was measured in.** A tolerance tighter than the dtype's own resolution is measuring kernel dispatch, not correctness, and will break on any toolchain bump.
- **Verify the dtype under test.** The suspicion at the time was that `load_model` was silently staying in fp32; it was not — `default_dtype` was honoured and the encoder parameters *and* activations were genuinely bf16. (`default_dtype('cuda:0')` returns **fp16** on this branch; the episode above predates that change.) Confirm before theorising.

## Hardware

RTX 3090 (24 GB, `cuda:0`, sm_86) and RTX 2080 Ti (11 GB, `cuda:1`, sm_75), no NVLink.

- **Never hardcode `"cuda"`** — it always resolves to `cuda:0` and silently breaks the second GPU. Take the device from `next(model.parameters()).device`.
- **fp16 on every CUDA device, fp32 on CPU.** `whisqa.default_dtype(device)` encodes this; the prediction head stays fp32 regardless. It used to be bf16 on sm_80+ and fp16 below, on the assumption bf16 was the better modern default. Measured against fp32 on 32 real 30 s files, that was wrong: on the 3090 bf16 sits **1.6e-2 MOS** from fp32 (bias +3.3e-3, r 0.9999314) against fp16's **1.2e-3 MOS** (bias +1.6e-4, r 0.9999989) — a factor of 14, the same order as an int8 engine that was rejected on accuracy grounds. **The switch is justified on accuracy alone, not on speed** — see the next bullet.
- **fp16 and bf16 are the same speed here, and an earlier claim that fp16 is 15% faster did not reproduce.** The engine study (`explore/inference-engines`, torch **2.8.0+cu128**) measured 98.2 it/s eager fp16 against 85.1 bf16 at batch 8. Re-measured end to end on the current **2.13.0+cu130** environment: 76.62 ms fp16 vs 76.63 ms bf16 per batch of 8 — a **0.01% tie**, with identical peak memory (632.7 MB), and an order-alternating A/B that put fp16 1.1% *slower* on median. The fp16 figures agree across both investigations (100.8 it/s vs 98.2); it is the **bf16** number that moved, which points at the torch re-resolve that already changed cuBLAS heuristics elsewhere in this file. Caveat on the rerun: GPU 0 was contended by an unrelated job throughout, so no bf16 config was measured on a verified-quiet card — the tie rests on the min statistic, which contention can only inflate, so it refutes "fp16 is faster" without establishing the reverse. **A clean bf16 re-measurement is still owed.** What is safe to say: half precision is ~2.9x faster than fp32 and halves peak memory, and the choice *between* fp16 and bf16 is an accuracy question, not a throughput one.
- **bf16 buys no dynamic range on this model, so its one real advantage does not apply.** The log-mel front end is a hard normaliser: an amplitude factor of *k* only shifts the log-mel by 0.5·log10(*k*), so the encoder's input lands in roughly [-1.5, +3.7] for anything — full-scale speech, a full-scale square wave, DC offset, clipped, digital silence, denormals, or 32768x overdriven audio. Largest activation anywhere in the 13 hidden states over all of those: **~8e2**, against fp16's 65504 ceiling. No `inf`/`NaN` in any of them. Reach for bf16 only to reproduce a run made under the old per-device default.
- **A single dtype makes scores device-independent.** Same file on the 3090 and the 2080 Ti: **5.1e-4 MOS** apart, which is *tighter* than the 6.9e-4 MOS the two cards manage in fp32. Under the old mixed policy it was 1.6e-2 MOS. The old advice to force one dtype for corpus-wide consistency is obsolete — that is now the default.
- **bf16 still needs sm_80+** if you override to it: the 2080 Ti is Turing/sm_75 and has no bf16 tensor cores, so `dtype="bfloat16"` there falls back to a slow emulated path.
- **SDPA does not gracefully fall back on sm_75.** Passing `attn_implementation="sdpa"` is necessary (eager attention materialises `(B, 12, 1500, 1500)` per layer and is what caps batch size), but on the 2080 Ti PyTorch's dispatcher selects the FlashAttention backend and raises *"FlashAttention only supports Ampere GPUs or newer"* rather than falling back to the memory-efficient kernel. Pre-Ampere devices must be pinned explicitly with `torch.nn.attention.sdpa_kernel([EFFICIENT_ATTENTION, MATH])`; see `_attention_ctx` in `_models/whisper_wrapper.py`. Leave sm_80+ on the default path so it still gets Flash.
- There are no gradients, so nothing to all-reduce. For multi-GPU use **two independent single-GPU processes**, not DDP and not `DataParallel` (the latter is GIL-bound). NVLink is irrelevant here.

## Mass annotation

Output JSONL, not CSV — append-safe and tolerant of a truncated final line after a kill. Key records on the path relative to the corpus root. Each GPU process writes its own shard; merge at the end. Resumability is not optional for a corpus-scale run.

Three resume hazards, all found the hard way and all now covered by tests in `tests/test_runner.py`:

- Tolerating a truncated final line **on read** is not enough. Reopening a shard whose last line has no trailing newline glues the next record onto the fragment, so the kill costs you *two* records instead of one. Rewind the shard to the last complete line before appending (`truncate_to_last_newline`).
- Shards are deleted when they are merged, so a resume after a run that already **completed** finds no shards and re-does the whole corpus. The done-set must be built from the merged output as well as the shards.
- Consequently `merge_shards` must fold any existing output back in and be idempotent, otherwise a resume with nothing left to do overwrites a good result file with an empty one.

A worker that is OOM-killed never reaches its `result_q.put`, so the parent must not collect results with a blocking `q.get()` per worker — poll and give up once no worker is alive, or an unattended run hangs forever looking exactly like it is still working.

Audio corpora live at `/mnt/data` (`speech/`, `noise/`, `rir/`, `manifests/`). That volume is a **shingled (SMR) HDD** — sequential reads are fine, random reads across many small files are not. At high throughput the disk, not the GPU, may be the bottleneck; measure before optimising the GPU path further, and consider staging the working set on the SSD.

## Sharp edges

- **`pad_or_trim` truncates past 30 s.** A 5-minute file is scored on its first 30 s only. Handled by `chunk_mode`: `"first"` remains the default and now warns when it truncates, `"windows"` scores every 30 s window and averages per file. The window index is built from header-only `sf.info()`, so planning a corpus costs no decoding.
- **Missing `sample_rate` on array input.** Assuming 16 kHz for a 44.1 kHz array silently mis-scores it. Now raises; callers who really have rate-less 16 kHz arrays opt in with `assume_sample_rate=16000`. File-path input is unaffected — the rate comes from the header.
- **Don't stack the 13 hidden states.** `torch.stack(out.hidden_states)` duplicates the tuple HF already holds (+30 MB/item in fp16) and `.float()` on the stacked result widens all 13 at once (+60 MB/item). Accumulate the weighted sum one layer at a time instead. Widen each layer to fp32 *before* scaling: accumulating in the encoder's own dtype is cheaper but moves scores ~0.002 MOS off the historical baseline.
- **A file that fails to decode must not stall the pipeline.** Anything that emits results in input order has to track windows *processed* separately from windows *succeeded*, or one corrupt file blocks every result behind it.
- **`checkpoints/*.pt` are Git-LFS pointers** and `git lfs` is not installed on this machine, so the legacy `get_score.py` cannot run from a fresh clone. The packaged stripped checkpoints under `whisqa/_models/` are ordinary committed files and are what the package actually uses.
- `models/` is a dead duplicate of `whisqa/_models/`, kept for reproducibility.
