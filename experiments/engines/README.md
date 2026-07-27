# Alternative inference engines for the WhiSQA Whisper encoder

**Status: exploratory. Not for merge.** Nothing under `experiments/` is
imported by the `whisqa` package, and this branch does not touch `whisqa/` or
the supported inference path.

<!-- CONTENT PENDING: tables from summarise.py, recommendation -->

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
| Audio | `/mnt/data/speech/voicebank-demand`, real 16 kHz speech; 32 files for accuracy, fixed seeds |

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

This box is shared, and other agents were running their own GPU benchmarks on
both cards throughout. This is not a quiet benchmarking environment:

* Every measurement records the foreign CUDA processes present on the device
  (`common.foreign_procs`). Rows measured alongside another job are marked
  **contended** in the tables and carry `extra.contended_by_pids` in the JSON.
* The effect is large. The *same cached* TensorRT engine measured 8.20 ms
  mean on a quiet 3090 and 26.41 ms mean while another agent's sweep was
  resident — a 3.2x difference from contention alone.
* Because of this, tables report **both** the mean and the **minimum** over
  the timing loop. The minimum is the least-contaminated estimate of quiet-GPU
  performance, and speedups are computed from minima against the fp32 eager
  baseline **measured on the same card**.
* The sm_75 numbers were taken while the 3090 was pegged at ~100% and ~220 W,
  so the 2080 Ti was also under host-CPU and PCIe contention and drawing close
  to its 250 W cap. They are usable for **ranking engines against each other
  on that card**, which is what they are used for here.
* **No conclusion in this document rests on comparing the 3090 against the
  2080 Ti.** The two cards were measured at different times under different
  loads, so cross-card ratios are not reported.

## Constraint 1: all 13 hidden states

### It costs almost nothing, and that is the important finding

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
`encode()`: the result is one rank-3 tensor matching HF's
`last_hidden_state`, not a rank-4 stack. See the table below for how far its
output sits from each of the 13 states.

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

## Files

| file | what it does |
|---|---|
| `common.py` | model decomposition, real-audio loading, timing with `cuda.synchronize`, GPU-contention guard, accuracy stats |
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
| `summarise.py` | collates `results/*.json` into the tables below |
| `env.sh`, `toolchain/` | zig-based C compiler shim + library paths |
| `run_*.sh` | the exact invocations used |
