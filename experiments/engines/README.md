# Alternative inference engines for the WhiSQA Whisper encoder

**Status: exploratory. Not for merge.** Nothing under `experiments/` is
imported by the `whisqa` package, and this branch does not touch `whisqa/` or
the supported inference path.

## Recommendation, up front

**Keep PyTorch. Use `torch.compile(mode="default")` in fp16, not
`max-autotune`. Consider `torch-tensorrt` — and only `torch-tensorrt` — if you
run corpus-scale annotation often enough for a 1.5x wall-clock saving to
matter. Do not export to ONNX. Do not use int8.**

Measured throughput, end to end (waveform to MOS), batch 8, mean latency:

| | 3090 (sm_86) | 2080 Ti (sm_75) |
|---|---|---|
| shipped `whisqa.load_model()`, fp32 | 32.3 it/s | 21.7 it/s |
| best plain-torch config | **102.5** (`compile-default-fp16`) | **82.9** (`compile-default-fp16-fused-lw`) |
| best single torch observation | 110.1 (`compile-maxautotune-fp16`) | — |
| ONNX Runtime, CUDA EP | 77.0 | 60.6 |
| ONNX Runtime, TensorRT EP | 168.3 | not run |
| native TensorRT, fp16 | 164.3 | 111.9 |
| **torch-tensorrt, fp16** | **170.6** | **113.7** |
| native TensorRT, int8 | 168.2 — **fails the accuracy gate** | not run |
| CTranslate2 (`encode`, final layer only — unusable) | 51.1 | not run |

Three things follow, in order of how much they should change what you do.

1. **`torch.compile` really does get most of the win for almost none of the
   effort**: 3.2x over the shipped fp32 path on the 3090 and 3.8x on the
   2080 Ti, for one wrapper call and a ~10 s compile.
2. **`max-autotune` is not the mode to reach for.** It produced both the
   single fastest torch number (110.1 it/s) *and* several results slower than
   eager — 67.2 it/s at b=8 fused, 42.7 it/s in bf16 at b=8, and an fp32
   variant at 31.8 it/s against eager's 33.6. The autotuner's choice is not
   stable across shapes, and it costs 25-60 s per shape to find out. Plain
   `mode="default"` is monotone in batch size and within 7% of the best
   autotuned number.
3. **The whole exported-engine family lands in a narrow band of 1.4x-1.6x
   over the best torch configuration**, and the cheapest member of that family
   is `torch-tensorrt`, which needs no ONNX export at all. ONNX Runtime's own
   CUDA provider is *slower than eager PyTorch* on both cards and should not
   be used.

The pre-registered bar (`DECISION.md`, committed before any of these
measurements) was 1.5x over the best torch configuration at no worse than
0.01 MOS deviation. Against the corrected torch incumbent it is a split
decision: torch-tensorrt clears it on the 3090 (170.6 / 110.1 = **1.55x**) and
misses it on the 2080 Ti (113.7 / 82.9 = **1.37x**).

Aggregated over both cards — which is how annotation actually runs, one
process per GPU — torch-tensorrt gives 170.6 + 113.7 = 284.3 it/s. What that
is compared against depends on which torch incumbent you accept:

| torch incumbent | aggregate | ratio |
|---|---|---|
| best *dependable* config (`compile-default-fp16`, 102.5 + 82.9) | 185.4 it/s | **1.53x** |
| best *single observation* (`compile-maxautotune-fp16` 110.1 + 82.9) | 193.0 it/s | **1.47x** |

It straddles the bar depending on whether you credit `max-autotune` with a
number it does not reproduce at other batch sizes. That ambiguity is the
result: the win is real and it is approximately 1.5x, not 2x or 3x. On a
1M-item corpus it is about **59 minutes instead of 90**.

So the honest answer is not "stop here", and not "export everything" either:
**adopt `torch-tensorrt` behind a flag if and only if you are running corpora
repeatedly, keep `torch.compile` as the default, and skip ONNX entirely.**
See "Why not ONNX, given TensorRT wins" below.

### Correction to the pre-registered threshold

`DECISION.md` took the incumbent to be 95.5 it/s. That is the best **batch-1**
number on the 3090; the best *throughput* number is 110.1 it/s at batch 8.
The threshold is therefore 165 it/s, not 143. This correction is recorded
rather than quietly applied, and it is what turns native TensorRT's 164.3 it/s
from a pass into a miss. It does not change the recommendation, because
torch-tensorrt is faster than native TensorRT anyway and is the option being
recommended.

## Step 0: is the GPU even the bottleneck?

This was checked first, before any engine was benchmarked, because if storage
cannot feed ~100 it/s then every engine faster than the incumbent is
optimising below the bottleneck.

**The `/mnt/data` SMR volume could not be measured, and was not mounted.**
`findmnt /mnt/data` exits 1, and the raw device is not readable without root
(`dd if=/dev/sdb2` → `Permission denied`). Mounting it was out of scope for
this run. So the numbers below are for the **root SATA SSD** (`/dev/sda2`,
`SATA3 1TB SSD`), which is the staging target the machine notes already
recommend for high-throughput work.

`bench_io.py` writes 400 real-speech wavs, evicts their page-cache entries
with `posix_fadvise(POSIX_FADV_DONTNEED)` before every pass — no root needed —
and reads them back. Median of 3 passes:

| item size | op | 1 thread | 4 threads | 8 threads | 16 threads |
|---|---|---|---|---|---|
| 30 s (938 kB) | open+read bytes | 354 files/s | 486 | 486 | 485 |
| 30 s (938 kB) | + `soundfile` decode + pad | **359 files/s** | 205 | 239 | 237 |
| 3 s (94 kB) | open+read bytes | 2097 files/s | 2406 | 2414 | 2410 |
| 3 s (94 kB) | + `soundfile` decode + pad | **1058 files/s** | 1225 | 1230 | 1209 |

Peak raw throughput is 444 MB/s, consistent with a SATA link. Decode does not
thread well (the 4-thread figure is *worse* than 1 thread), so the honest
per-worker number is the single-threaded one: **359 items/s for full 30 s
items**.

The fastest engine measured here consumes 170.6 it/s on the 3090 and 113.7 on
the 2080 Ti. One decode thread per GPU worker supplies 359 it/s. **Storage
does not bind, with better than 2x headroom, even against the fastest engine —
provided the working set is on the SSD.**

For the SMR volume the arithmetic is on record even though the measurement is
not: 170 it/s of 30 s PCM-16 items is 160 MB/s *and* 170 file opens per
second. The machine notes put that drive's sequential read at ~190 MB/s, so
it could only keep up if the reads were near-perfectly sequential, which is
exactly what a shingled drive stops delivering once files are scattered. The
cheap and certain fix is the one already in the notes: **stage the working set
on the SSD with one sequential copy** — the access pattern SMR handles well —
and the question stops mattering. This document does not claim to have
measured that drive.

## What is being optimised

```
waveform (B, 480000)            pad_or_trim -> exactly 30 s, always
  -> log_mel_spectrogram        (B, 80, 3000)
  -> Whisper-small encoder      13 hidden states, output_hidden_states=True
  -> stack                      (B, 1500, 768, 13)
  -> @ softmax(layer_weights)   (B, 1500, 768)
  -> BatchNorm1d + 4-layer TransformerEncoder(d=256) + attention pool + sigmoid
  -> MOS
```

Every shape is static. There is no decoder, no KV cache, no tokens, and no
autoregression: one fixed-size forward pass produces one scalar.

`common.py` splits this into `Frontend` (mel), an encoder seam, and `Head`,
and `sanity.py` checks the split reproduces `SingleHeadPredictor.forward`
**exactly** (max abs deviation `0.000e+00` at batch 1). Every engine below
replaces only the encoder; the front-end and head stay in eager PyTorch so
that all comparisons are end-to-end waveform-to-MOS and like-for-like.

## Environment

| | |
|---|---|
| GPUs | RTX 3090 (24 GB, sm_86) `cuda:0`; RTX 2080 Ti (11 GB, sm_75) `cuda:1` |
| Driver / CUDA | 595.84 / 13.2 |
| Python / torch | 3.12.13 (uv) / 2.8.0+cu128 |
| transformers | 5.14.1 |
| ONNX Runtime | onnxruntime-gpu 1.22.0 (CUDA 12 build; 1.27 requires CUDA 13 and will not import against a cu128 torch) |
| TensorRT | 10.9.0.34 (pip `tensorrt-cu12`) |
| torch-tensorrt | 2.8.0 + TensorRT 10.12, **separate venv** — it pins a different TensorRT to the one ORT 1.22's TRT EP wants, and the two cannot coexist |
| CTranslate2 | 4.8.1 |
| Audio | 400 files of real 16 kHz speech, 32 of them for accuracy, fixed seeds — see below |

**On the audio.** The earlier torch and CPU results in `results/` were taken
against `/mnt/data/speech/voicebank-demand`. That volume is not mounted for
this run (see Step 0), so the engine measurements use a corpus generated by
`bench_io.py make` from the two real 16 kHz clips committed in `tests/audio`
(clean speech, and the same utterance at 0 dB babble), remixed at SNRs from
-5 to +25 dB with varied gain and offset and tiled to 30 s. It is real speech,
not noise, and the resulting MOS scores span roughly 2.8-3.6, so the accuracy
statistics are non-degenerate.

Every accuracy figure in this document is computed **against an eager fp32
baseline scored on the same files inside the same process**, so each engine's
deviation is internally valid. What you cannot do is compare a deviation from
the older torch runs against one from the newer engine runs *at the level of
individual files*; the aggregate magnitudes are comparable, which is all the
tables use them for.

### There is no C compiler on this machine

`/usr/bin` has no `gcc`, `clang` or `cc`, and there is no sudo. That blocks
`torch.compile` outright (Inductor needs a C++ compiler for its wrapper, and
Triton needs one to build). The workaround used here is
`experiments/engines/toolchain/`, which shims `cc`/`gcc`/`c++`/`g++` onto the
`ziglang` PyPI wheel (`zig cc` is clang 21). It works for Inductor and Triton.
`source experiments/engines/env.sh` puts it on `PATH` and sets `CC`/`CXX`.

**This is a real operational finding, not an artefact of the sandbox**: any
deployment target that ships without a toolchain cannot use `torch.compile`
at all, whereas a prebuilt TensorRT engine or ONNX file needs no compiler at
runtime.

### Measurement conditions — read before trusting any single number

This box can be shared, and during the earlier exploratory passes other GPU
jobs were resident on both cards. The harness is built for that, and the
result is that the committed numbers are clean:

* Every measurement records the foreign CUDA processes present on the device
  (`common.foreign_procs`) and can block until the device is quiet
  (`WHISQA_WAIT_QUIET_GPU`). Rows measured alongside another job carry
  `extra.contended_by_pids` in the JSON and are flagged **contended**.
* **No row in any committed result file is flagged contended.** Every number
  in this document was taken on a quiet card. The engine measurements were
  taken with no other agent running at all.
* Contention was worth guarding against: during the earlier passes the *same
  cached* TensorRT engine measured 8.20 ms mean on a quiet 3090 and 26.41 ms
  while another sweep was resident — a 3.2x difference from contention alone.
  None of those contended measurements survive in `results/`.
* Tables in this document use **mean** latency, because the 3090 torch results
  predate the harness gaining a per-run minimum and mean is the one statistic
  every row has. `summarise.py --metric min` will show minima for the rows
  that have them; it does not change any ranking.
* Speedups are always computed against the fp32 eager baseline **measured on
  the same card**. Cross-card ratios are not reported: the two cards were
  measured at different times, and the one place both appear together (the
  aggregate throughput figure in the recommendation) is an explicit sum of two
  independently measured single-GPU rates, not a ratio between them.

## Constraint 1: all 13 hidden states

### It costs almost nothing on Ampere — but see the sm_75 caveat

> **Read this together with "The 13 hidden states are free on Ampere and not
> free on Turing" below.** The structural argument in this section is correct
> and the ORT node counts confirm it, but the *measured* cost on sm_75 is 24%
> in TensorRT, not the 2-4% seen on sm_86. The graph is the same; the kernels
> chosen for it are not.

The intuition that "13 outputs will wreck graph optimisation" turns out to be
wrong, for a structural reason. Whisper is a **pre-LayerNorm** transformer,
and HF appends to `encoder_states` *before* each layer runs. So
`hidden_states[k]` is the residual-stream tensor entering layer k — a value
that is already fully materialised because the next layer consumes it.
Exposing it as a graph output adds a pointer, not a computation or a barrier.

`graph_opt_check.py` confirms this in ORT's optimised graphs. The encoder body
is byte-for-byte the same workload whether you ask for 1 output or 13:

| variant | graph outputs | nodes after ORT optimisation | LayerNorm | MatMul | Gemm | Softmax | Gelu |
|---|---|---|---|---|---|---|---|
| `stack13` (1 stacked output) | 1 | 392 | 24 | 36 | 60 | 12 | 14 |
| `multi13` (13 separate outputs) | 13 | 378 | 24 | 36 | 60 | 12 | 14 |
| `fused` (layer weights folded in) | 1 | 403 | 24 | 36 | 60 | 12 | 14 |

Identical operator counts; the 13-output graph is in fact the *smallest*,
because it does not need the `Concat`/`Unsqueeze` chain that builds the stack.
ORT applies exactly one `SkipLayerNormalization` fusion in all three cases.

The real cost of the 13 states is **memory traffic, not lost fusion**: the
stack is 13 x 1500 x 768 x 4 B = 60 MB per item in fp32. Folding
`softmax(layer_weights)` into the encoder (`EncoderFused`, an accumulate
instead of a stack) removes that write and read entirely, and is worth a
consistent few percent in every engine tested. The trade is that the exported
artefact then encodes one checkpoint's layer weights.

Three export variants are therefore carried through the whole study:
`stack13`, `multi13` and `fused`.

## Constraint 2: CTranslate2 / faster-whisper really cannot do this

The prior analysis is correct, and here is the evidence rather than the claim.

**API.** `ctranslate2.models.Whisper.encode(features, to_cpu)` returns a
single `StorageView`. The generic `ctranslate2.Encoder.forward_batch()`
returns an `EncoderForwardOutput` whose only fields are `last_hidden_state`
and `pooler_output`. There is no `output_hidden_states` anywhere in the
Python bindings.

**Implementation.** `src/layers/transformer.cc`,
`TransformerEncoder::operator()`:

```cpp
for (size_t l = 0; l < _layers.size(); ++l) {
  (*_layers[l])(input, lengths_mask.get(), output, padder.get(), &position_bias);
  if (l + 1 < _layers.size())
    input = std::move(output);
}
```

Every layer writes into the same `output` buffer and the previous activation
is moved from. The intermediate states are not merely unexposed — they are
destroyed as the loop proceeds. `src/models/whisper.cc`
`WhisperReplica::encode()` allocates one `encoder_output` and returns it.
There is no buffer to expose without a C++ fork.

**Empirically**, `check_ct2.py` converts `openai/whisper-small` and calls
`encode()`: the result is one rank-3 `StorageView` of shape `(1, 1500, 768)`,
not a rank-4 stack. Its distance from each of the 13 states HF produces:

| against | `hidden_states[0..6]` | `hidden_states[7..11]` | `hidden_states[12]` |
|---|---|---|---|
| max abs difference | 28.1 - 28.5 | 779.5 - 785.8 | **7.40** (corr 0.99997) |

It is the final state and nothing else — the other twelve are not merely
inaccurate, they are different tensors by two to three orders of magnitude.
And it is not even fast: 51.1 it/s at batch 8 on the 3090, against 98.2 for
plain eager fp16 PyTorch producing all 13.

**The one theoretical workaround is not viable.** `WhisperSpec` takes
`num_encoder_layers`, so you could convert 12 truncated encoders and run all
of them. That is 1+2+...+12 = 78 layer evaluations instead of 12 (6.5x the
compute) and 12 copies of the weights, and it would still be numerically
wrong: CT2 applies the final `layer_norm` at the end of whatever model it
loads, whereas HF's `hidden_states[k]` for k<12 are *pre*-final-layernorm.

CT2's `encode()` is benchmarked anyway, clearly labelled
`ct2-whisper-encode-LASTLAYERONLY`, purely as an upper bound on what CT2
*would* offer if the head were retrained on the final layer alone.

## Constraint 3: vLLM and TensorRT-LLM are not applicable

See `NOTES-nonapplicable.md` for the full argument. In one paragraph: both are
serving stacks for **autoregressive decoding**, and every mechanism they are
known for — paged KV-cache attention, continuous/in-flight batching, chunked
prefill, speculative decoding, prefix caching — manages a growing KV cache
across sequences that generate tokens at different rates. WhiSQA has no
decoder, no tokens, no KV cache and no variable-length generation, so none of
that machinery has anything to act on; a token-throughput comparison would be
meaningless here. Both projects *do* contain a Whisper implementation, but
vLLM's `WhisperEncoder.forward` overwrites `hidden_states` in its layer loop
and returns one tensor, exactly like every other engine surveyed, and it is
reachable only through the generation/transcription or pooling APIs. Using
either would mean writing a new model class to obtain an encoder forward pass
that PyTorch already performs in one line, and would leave you with plain
TensorRT's encoder engine as the actual source of any speedup — which is
measured directly below.

## The engine comparison

Batch 8 unless noted, mean latency over 50 iterations, end to end
(waveform to MOS). "Build" is the one-off cost per *shape and GPU
architecture*. "MOS dev" is the max absolute deviation from eager fp32 over
the same 32 files, on a 1-5 scale.

| engine | all 13 states? | precision | 3090 it/s | 2080 Ti it/s | build | MOS dev (3090 / 2080 Ti) | notes |
|---|---|---|---|---|---|---|---|
| torch eager, shipped model | yes | fp32 | 32.3 | 21.7 | 0 | baseline | what `whisqa` runs today |
| torch eager | yes | fp16 + fused LW | 98.2 | 71.5 | 0 | 2.9e-3 / 2.4e-3 | one dtype cast, no tooling |
| `torch.compile` default | yes | fp16 | **102.5** | **82.9** | 10 s / 7 s | 2.3e-3 / 1.9e-3 | needs a C compiler |
| `torch.compile` max-autotune | yes | fp16 | 110.1 | not run | 38 s | 2.6e-3 / — | erratic; see below |
| manual CUDA graph | yes | fp16 + fused LW | 100.9 | 71.6 | <1 s | 2.9e-3 / 2.4e-3 | pure launch-overhead fix |
| ONNX Runtime, CUDA EP | yes | fp16 | 77.0 | 60.6 | 0.3 s + export | 2.1e-3 / 1.7e-3 | **slower than eager torch** |
| ONNX Runtime, TensorRT EP | yes | fp16 internal | 168.3 | not run | 52 s cold, 4 s warm | 5.5e-3 / — | + export; see the lag bug below |
| native TensorRT | yes | fp16 | 164.3 | 111.9 | 34 s / 45 s | 5.9e-3 / 7.3e-3 | `.plan` per shape *and* per arch |
| native TensorRT | yes | int8 | 168.2 | not run | 135 s | **3.7e-2** / — | **disqualified**, see below |
| **torch-tensorrt** | yes | fp16 | **170.6** | **113.7** | 32 s / 47 s | 6.8e-3 / 8.9e-3 | no export step; own venv |
| CTranslate2 `encode()` | **no — 1 of 13** | fp16 | 51.1 | not run | 0 (converted) | n/a | cannot serve this model at all |
| OpenVINO (CPU) | yes | fp32 | 2.1 (CPU) | — | 1.3 s | not measured | 2.0x over torch CPU |
| vLLM, TensorRT-LLM | n/a | — | — | — | — | — | no decoder; not applicable |

Full per-batch tables for every row measured, including batch 1 and 4 and the
failures, come from `python summarise.py --metric mean`.

**All tables use mean latency, not minimum.** The 3090 torch results predate
the harness gaining a `latency_ms_min` field, and mean is the one metric every
row has. No row in any committed result file is marked contended — the machine
was quiet for all of them — so the mean is not being distorted here.

### The 13 hidden states are free on Ampere and not free on Turing

This is a genuinely new result, and it qualifies the earlier graph analysis.
Comparing the three export variants at batch 8 in fp16:

| variant | ORT CUDA EP 3090 | TensorRT 3090 | ORT CUDA EP 2080 Ti | TensorRT 2080 Ti |
|---|---|---|---|---|
| `stack13` (one stacked output) | 77.1 | 140.1 | 60.4 | 99.1 |
| `multi13` (13 separate outputs) | 73.7 (-4%) | 136.7 (-2%) | 53.7 (-11%) | **75.4 (-24%)** |
| `fused` (layer weights folded in) | 77.0 | **164.3 (+17%)** | 60.6 | **111.9 (+13%)** |

On sm_86 declaring all 13 states as graph outputs costs 2-4%, which matches
the node-count analysis above: the states are already materialised and
exposing them adds a pointer. On sm_75 the same graph costs TensorRT **24%**.
The claim "13 outputs are free" is therefore **Ampere-specific and should not
be repeated as a general property**.

The consistent winner is `fused`: folding `softmax(layer_weights)` into the
graph is worth 13-17% in TensorRT, because it removes the 60 MB-per-item
stack write and read entirely. Its cost is that the artefact encodes one
checkpoint's layer weights and must be rebuilt when the checkpoint changes.

### int8 is disqualified, and the reason is not its speed

| | max abs dev | bias | RMSE | Pearson r |
|---|---|---|---|---|
| TensorRT int8 (real-speech entropy calibration) | **3.66e-2** | **-1.40e-2** | 1.92e-2 | 0.9994097 |
| TensorRT fp16 | 5.89e-3 | +3.92e-4 | 2.27e-3 | 0.9999814 |
| eager bf16 (the *shipped* default on sm_86) | 2.66e-2 | +7.14e-3 | 1.21e-2 | 0.9999297 |
| eager fp16 + fused LW | 2.88e-3 | +3.22e-4 | 9.70e-4 | 0.9999993 |

int8 bought **2.4%** over fp16 (168.2 vs 164.3 it/s) for 6x the error, took
135 s to calibrate and build, and — the part that actually matters for an
annotation corpus — introduced a **systematic -0.014 MOS bias**. Random error
averages out across a corpus; a bias does not. It shifts every score in one
direction and is not recoverable after the fact. Not recommended at any speed.

Worth noting honestly: **the shipped bf16 default on the 3090 is itself 2.7e-2
off fp32**, which is the same order as int8. The difference is that bf16's
error is nearly unbiased (+7.1e-3 against int8's -1.4e-2) and, unlike int8,
it is the baseline the model's published numbers were produced against. If
0.01 MOS is genuinely the tolerance for a corpus, the first thing to change is
not the engine but the dtype: **fp16 is both 15% faster than bf16 at batch 8
(98.2 vs 85.1) and 9x more accurate against fp32.**

### Why not ONNX, given TensorRT wins

Every reason to go through ONNX evaporated once torch-tensorrt was measured:

* ONNX Runtime's **CUDA EP is slower than eager PyTorch** — 77.0 vs 98.2 it/s
  on the 3090, 60.6 vs 71.5 on the 2080 Ti — 0.78x and 0.85x of a configuration
  that costs nothing. There is no case for it here.
* ONNX Runtime's **TensorRT EP** is fast (168.3 it/s) but is TensorRT doing
  the work. It adds an export step, an `onnxruntime-gpu` pin, and a TensorRT
  pin, to reach a number torch-tensorrt reaches without any of them.
* **Native TensorRT** requires an ONNX file *and* a `.plan` per shape per GPU
  architecture. The `.plan` files in `artifacts/` are ~170 MB each and there
  are separate sm_86 and sm_75 copies; an engine built on the 3090 will not
  deserialise on the 2080 Ti.
* **torch-tensorrt** compiles from the `nn.Module` directly, in 32-48 s, and
  is the fastest thing measured. Its one real cost is that it pins TensorRT
  10.12 while ONNX Runtime 1.22's TRT EP pins 10.9, so the two cannot share an
  environment (hence `.venv-torchtrt`). If you are not using ORT — and per the
  first bullet you should not be — that cost is zero.

The one thing ONNX still buys is a runtime that needs **no C compiler**, which
matters on this machine (see above) and on any deployment image without a
toolchain. But `torch-tensorrt` needs the same toolchain `torch.compile` does,
so this only argues ONNX-vs-torch, not ONNX-vs-TensorRT.

## A silent one-call lag in the ONNX Runtime harness

This was found by the accuracy check and is worth recording as a hazard,
because the failure is invisible to a throughput benchmark.

`bench_onnx.py` bound pre-allocated CUDA tensors with `IOBinding` so that
timing measured inference rather than host copies. The encoder did:

```python
self.inp.copy_(mel)                      # queued on PyTorch's stream
self.sess.run_with_iobinding(self.binding)   # ORT runs on its own stream
```

**ORT does not execute on PyTorch's stream.** It read the bound input buffer
before the copy landed, so every result was the *previous* call's. First
symptom, with the TensorRT EP: 168 it/s and scores uncorrelated with the
baseline — Pearson **-0.05**, max deviation **1.20 MOS** — while the *mean*
deviation stayed near zero. Right values, wrong order.

`diag_trtep_sync.py` isolates it by alternating two different inputs and
asking whether the output tracks the current input or the previous one:

| synchronisation | result |
|---|---|
| none | lags by one call |
| `IOBinding.synchronize_outputs()` after run | lags by one call |
| `torch.cuda.synchronize()` after run | lags by one call |
| `torch.cuda.synchronize()` **between the copy and the run** | correct |
| plain `sess.run()` with host numpy, no IOBinding | correct |

Post-run synchronisation of either kind is too late: the damage is on the
*input* side and has already happened. The CUDA EP has exactly the same
hazard and had merely been winning the race — its accuracy figures were
correct before the fix and are byte-identical after it.

Three things to take from this:

1. **A benchmark that feeds the same tensor every iteration cannot detect
   this class of bug.** Timing was perfect throughout. Only the accuracy
   check, comparing against a baseline on *varied* inputs, caught it.
2. Mixing a framework's device buffers with another runtime's scheduler needs
   an explicit barrier, and the obvious-looking API (`synchronize_outputs`)
   is not it.
3. The pre-fix TensorRT-EP result is kept at
   `results/onnx_cuda0_trtep_PRE-SYNC-FIX.json` as evidence.

The native TensorRT path was never affected: `bench_trt.py` enqueues on
`torch.cuda.current_stream()` explicitly, so ordering is guaranteed — which
its 5.9e-3 MOS deviation confirms independently.

## What was not tested, and why

* **The SMR volume itself.** Not mounted, not mountable within this run's
  scope, and `/dev/sdb2` is not readable without root. The SSD figures are a
  substitute, not a stand-in. Anyone running from `/mnt/data` directly should
  measure it before assuming the GPU is the bottleneck.
* **The real `/mnt/data` corpus.** Same cause. Engine accuracy is measured
  against a real-speech corpus derived from the two committed test clips.
  Speed is unaffected by which audio is used — every shape is static — but the
  MOS distribution is narrower than a real corpus's would be.
* **`torch.compile(max-autotune)` on sm_75.** Deliberate: Inductor's Triton
  fp16 matmuls benchmark at 1-5% of cuBLAS on Turing, so autotuning spends a
  long search re-discovering the ATen fallback. `--compile-set lite` skips it.
* **Batch sizes above 8.** The 3090 has headroom (peak 1.1-1.9 GB) but the
  2080 Ti's 11 GB is the binding constraint for a shared configuration, and
  the torch-vs-TensorRT ratio was already stable at 1.44-1.55x across batches
  1, 4 and 8 — a larger batch was not going to change the decision.
* **ONNX Runtime's TensorRT EP on sm_75**, **TensorRT bf16**, and
  **torch-tensorrt int8.** All would have refined a conclusion that the fp16
  numbers had already settled. int8 in particular was disqualified on accuracy
  on the 3090, and there is no reason to expect Turing to be kinder.
* **Multi-stream or concurrent execution of several engines per GPU.** A real
  throughput lever, and untouched here — this study only compares single-stream
  engines. It is the obvious next thing to measure.
* **CPU accuracy.** `cpu.json` has speed only. At 1-2 it/s the CPU path is not
  a serious annotation option either way.
* **Re-timing the 3090 torch rows with the current harness.** They predate the
  `latency_ms_min` field. Re-running them means re-paying `max-autotune`
  compilation from a cold Inductor cache for seven configurations across three
  batch sizes, to gain a statistic that would not change any ranking. Mean
  latency is used everywhere instead.
* **vLLM, TensorRT-LLM, CTranslate2 beyond its last-layer bound.** Ruled out
  structurally; see the constraint sections above.

## Files

| file | what it does |
|---|---|
| `DECISION.md` | the speed and accuracy bar an exported engine had to clear, committed before any engine was measured |
| `common.py` | model decomposition, real-audio loading, timing with `cuda.synchronize`, GPU-contention guard, accuracy stats |
| `bench_io.py` | corpus generation + storage feed-rate measurement with page-cache eviction (Step 0) |
| `diag_trtep_sync.py` | isolates the ORT IOBinding one-call lag; alternates two inputs so a lag cannot hide |
| `sanity.py` | proves the decomposition matches the shipped model |
| `breakdown.py` | per-stage timing (mel / encoder / head) and the Amdahl ceiling |
| `bench_torch.py` | eager fp32/tf32/fp16/bf16, `torch.compile` variants, hand-rolled CUDA graphs |
| `bench_attn.py` | attention-backend sweep (eager / sdpa / FA2, forced SDPA kernels) |
| `export_onnx.py` | exports `stack13`, `multi13`, `fused` at fp32 and fp16 |
| `graph_opt_check.py` | node counts in ORT's optimised graph, per variant |
| `bench_onnx.py` | ONNX Runtime, CUDA EP and TensorRT EP, via IOBinding on device buffers |
| `bench_trt.py` | native TensorRT engine build + runtime, incl. int8 with a real-speech entropy calibrator |
| `bench_torchtrt.py` | torch-tensorrt dynamo backend (run from `.venv-torchtrt`) |
| `check_ct2.py` | CTranslate2 limitation evidence + last-layer-only speed |
| `bench_cpu.py` | CPU: torch vs ORT CPU EP vs OpenVINO |
| `summarise.py` | collates `results/*.json` into per-card, per-batch markdown tables |
| `env.sh`, `toolchain/` | zig-based C compiler shim + library paths |
| `run_final_pass.sh` | the exact invocations behind every engine number in this document |
| other `run_*.sh` | earlier exploratory sweeps |
