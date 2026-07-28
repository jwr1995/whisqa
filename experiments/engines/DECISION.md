# Pre-registered decision criteria

Written and committed **before** any ONNX Runtime or TensorRT GPU measurement
was taken, so that a modest win cannot be retro-fitted into a recommendation.
See the commit that introduces this file; the engine result JSONs land in
later commits.

## The incumbent

`torch.compile(mode="max-autotune")` on the fused-layer-weight encoder is
already measured (`results/torch_cuda0.json`):

| | 3090 / sm_86 | 2080 Ti / sm_75 |
|---|---|---|
| baseline `eager-fp32` | 28.8 it/s | 22.6 it/s |
| best measured | `compile-maxautotune-bf16-fused-lw` **95.5 it/s** | `eager-fp16-fused-lw` **60.9 it/s** |
| speedup over eager fp32 | **3.32x** | 2.70x |

Its cost is close to zero: no export step, no second artefact to version, no
per-GPU-architecture rebuild, no separate runtime dependency, and the code
path is a one-line wrapper around the model that already ships.

## What an exported engine has to beat

An exported engine (ONNX Runtime or TensorRT) carries costs that
`torch.compile` does not:

1. an offline export + build step, per **batch size** and per **GPU
   architecture** (a `.plan` built on sm_86 will not deserialise on sm_75);
2. a second inference code path in `whisqa/`, with its own dtype and I/O
   binding rules, that has to be tested and kept working;
3. a pinned `onnxruntime-gpu` / `tensorrt` version that must stay compatible
   with the installed CUDA — already demonstrated to be fragile here, since
   ORT 1.22's TRT EP and torch-tensorrt pin mutually incompatible TensorRT
   versions and cannot share a venv;
4. an artefact that goes stale whenever the checkpoint changes (the `fused`
   variant bakes one checkpoint's layer weights into the graph).

**Threshold.** An exported engine is recommended only if, on the same card
against the same eager-fp32 baseline, it delivers

> **>= 1.5x the throughput of the best `torch.compile` configuration**
> (i.e. **>= 143 it/s** on the 3090), **and** its max absolute MOS deviation
> from eager fp32 is **<= 0.01 MOS**.

Rationale for 1.5x: below that, the whole-corpus wall-clock saving does not
repay one engineer-day of export plumbing plus the ongoing maintenance of a
second code path, on a workload that is already 3.3x faster than where it
started.

**Anything between 1.0x and 1.5x is recorded as a negative result** and
written up as "not worth it", not as a win.

**Int8 is additionally gated on accuracy**: this is a *regression* head
emitting MOS on a 1-5 scale. Any quantisation whose max absolute deviation
exceeds **0.01 MOS** is disqualified regardless of speed, because annotation
output is compared across a corpus and a systematic shift is not recoverable.

## The bottleneck question comes first

The measured 3090 figure is already ~95 it/s here and ~109 it/s on the
batching branch, both with **GPU-resident data**. A real annotation run has to
read every item off disk first. If storage cannot sustain ~100 items/s, then
every engine faster than the incumbent is optimising below the bottleneck and
the correct recommendation is "stop here". `bench_io.py` measures the storage
feed rate. That check is cheap and is run first; its result gates everything
below it.
