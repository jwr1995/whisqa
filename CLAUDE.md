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

**Any batched path must produce results identical to batch=1.** The regression test scoring the same files at B=1 and B=8 and asserting `allclose` is the guard for the whole batching effort — keep it and run it after any change to the encoder wrapper or the feature extraction.

The specific hazard: mel normalisation must use a **per-item** max, not a global one. A scalar `log_spec.max()` over the whole tensor makes the −80 dB dynamic-range floor depend on the loudest file in the batch, so scores become a function of batch composition and are non-deterministic across runs with different batch boundaries. Use `amax(dim=(-2,-1), keepdim=True)`.

Measured, on real 16 kHz speech: the global-max version drifted up to **0.19 MOS** on a single file between B=1 and B=8. After the fix, B=1 vs B=8 agree to **2.4e-7** on the 3090. Fixed in `log_mel_spectrogram`; `tests/test_batch.py` is the guard.

Note fp16 is looser than bf16 here: on the 2080 Ti the same B=1 vs B=8 check agrees to ~3.8e-4 rather than ~1e-7. That is float16 reduction-order noise, not the batch-composition bug — it does not vary with *which* files share the batch. Keep the equivalence tolerance at 1e-4 and run the gate on `cuda:0`.

## Hardware

RTX 3090 (24 GB, `cuda:0`, sm_86) and RTX 2080 Ti (11 GB, `cuda:1`, sm_75), no NVLink.

- **Never hardcode `"cuda"`** — it always resolves to `cuda:0` and silently breaks the second GPU. Take the device from `next(model.parameters()).device`.
- **bf16 is 3090-only.** The 2080 Ti is Turing/sm_75 and has no bf16 tensor cores (needs sm_80+). Choose dtype per device: bf16 on the 3090, fp16 on the 2080 Ti. The prediction head stays fp32 either way. `whisqa.default_dtype(device)` encodes this.
- **Mixing dtypes across cards makes scores mildly device-dependent**: the same file scores up to **~0.011 MOS** differently on the 3090 (bf16) vs the 2080 Ti (fp16). That is the price of running both cards at full speed. For a corpus that must be internally consistent, force one dtype everywhere (`--dtype float16` / `dtype="float16"`) and accept the 3090 running slightly slower.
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
- **Don't stack the 13 hidden states.** `torch.stack(out.hidden_states)` duplicates the tuple HF already holds (+30 MB/item bf16) and `.float()` on the stacked result widens all 13 at once (+60 MB/item). Accumulate the weighted sum one layer at a time instead. Widen each layer to fp32 *before* scaling: accumulating in bf16 is cheaper but moves scores ~0.002 MOS off the historical baseline.
- **A file that fails to decode must not stall the pipeline.** Anything that emits results in input order has to track windows *processed* separately from windows *succeeded*, or one corrupt file blocks every result behind it.
- **`checkpoints/*.pt` are Git-LFS pointers** and `git lfs` is not installed on this machine, so the legacy `get_score.py` cannot run from a fresh clone. The packaged stripped checkpoints under `whisqa/_models/` are ordinary committed files and are what the package actually uses.
- `models/` is a dead duplicate of `whisqa/_models/`, kept for reproducibility.
