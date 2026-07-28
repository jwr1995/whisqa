# whisqa: a PyPI package for the WhiSQA Non-Intrusive Speech Quality Prediction Model

[![PyPI](https://img.shields.io/pypi/v/whisqa)](https://pypi.org/project/whisqa/)

This project is a fork of the original WhiSQA project repackaged for PyPI.

WhiSQA is a non-intrusive MOS (ITU-T P.835) speech quality predictor.

Original repo: https://github.com/leto19/WhiSQA

## Improvements

- **`pip install whisqa`** — fully installable package; no manual cloning or dependency wrangling.
- **Bundled weights** — the frozen Whisper encoder weights (~350 MB per checkpoint) are stripped down to head-only files of 11 MB and 13 MB that ship inside the wheel. The [strip script](scripts/strip_whisper_weights.py) is kept in the repo for full reproducibility.
- **Flexible input** — `predict()` accepts file paths, NumPy arrays, and Torch tensors, making it easy to integrate into existing pipelines without writing audio to disk.
- **Auto-resampling** — any sample rate is accepted; audio is resampled to 16 kHz automatically with a suppressible warning.
- **CLI** — score a file from the terminal with `whisqa speech.wav`.
- **Simple API** — `predict()` and `load_model()` with type hints, docstrings, and unit tests.
- **Batched + multi-GPU mass annotation** — `whisqa.annotate()` scores a whole corpus across every GPU with resumable JSONL checkpointing. See [Mass annotation](#mass-annotation).

## Install

```bash
pip install whisqa
```

> **First-run note:** `load_model()` downloads `openai/whisper-small` (~240 MB) from HuggingFace Hub and caches it in `~/.cache/huggingface/`. The WhiSQA head weights ship inside the package and require no download.

## Usage

```python
import whisqa

# File path — WAV or any format supported by libsndfile
whisqa.predict("speech.wav")
# → {'mos': 3.82}

# NumPy array
import numpy as np
whisqa.predict(np.zeros(16000, dtype=np.float32), sample_rate=16000)

# Torch tensor — drop straight in from your existing pipeline
import torch
whisqa.predict(torch.zeros(1, 16000), sample_rate=16000)

# All five P.835 dimensions
whisqa.predict("speech.wav", model_type="multi")
# → {'mos': 3.82, 'noisiness': 4.10, 'coloration': 3.55, 'discontinuity': 4.20, 'loudness': 3.90}

# Efficient repeated inference — load once, score many
model = whisqa.load_model("single")
for f in my_files:
    print(whisqa.predict(f, model=model))
```

```bash
# CLI
whisqa speech.wav
whisqa speech.wav --model multi
whisqa speech.wav --no-warn-resample
```

### A note on `sample_rate`

For **file paths** the sample rate is read from the file header and any rate is
resampled to 16 kHz automatically.

For **arrays and tensors** `sample_rate` is required and omitting it raises.
A bare array carries no rate, and guessing wrong does not fail loudly — it
returns a plausible but wrong score (a 44.1 kHz array read as 16 kHz is pitched
down ~2.8x). If you genuinely have rate-less 16 kHz arrays, opt in explicitly:

```python
whisqa.predict(arr, assume_sample_rate=16000)   # warns, then assumes 16 kHz
```

## Mass annotation

For scoring a corpus, use the batched runner rather than a Python loop over
`predict()`.

```python
import whisqa

whisqa.annotate(
    "/data/speech",              # directory to scan (recursive by default)
    "scores.jsonl",              # output path
    batch_size=32,
    devices=["cuda:0", "cuda:1"],  # one process per GPU; defaults to all GPUs
    workers=8,                   # decode/resample workers per GPU
    resume=True,                 # skip work already recorded
)
```

```bash
whisqa /data/speech --batch-size 32 --devices cuda:0,cuda:1 \
       --workers 8 --output scores.jsonl --resume
```

**Batching does not change scores.** Every input is padded to exactly 30 s, so
shapes are static and no item can influence another. Concretely, and enforced by
`tests/test_batch.py`:

* **Batch composition is exact.** A file's score is bit-identical no matter
  which other files share its batch, or where it sits in the batch. This is the
  guarantee that matters for a corpus run, and it holds on every supported
  device and dtype.
* **From `batch_size=4` up, every batch size agrees to 6e-8** on both an RTX
  3090 and an RTX 2080 Ti — that is float32 rounding in the prediction head,
  with the encoder itself bit-identical.
* **The very small batches are the exception, by at most one float16 step.**
  `batch_size=1` differs from the rest by 6.2e-5 (0.0003 MOS) on the 3090, and
  `batch_size=1` and `2` differ by up to 1.4e-4 (0.0007 MOS) on the 2080 Ti.
  Two unrelated causes, one per card: on Ampere `torch.stft` takes a different
  path for a batch of one, which moves the log-mel by one float32 ulp; on
  Turing the memory-efficient attention kernel restructures its reduction for
  small batch dimensions. Both are far below the model's own accuracy, but
  neither is zero — it is what you see if you compare `predict()` (always
  batch 1) against an `annotate()` run. Pass `--dtype float32` to shrink it to
  1.7e-6.

**Paths in the output** are relative to the scanned directory (e.g.
`spk1/utt003.wav`), which keeps a result file portable and lets `--resume`
match work items even if the corpus is mounted elsewhere. `WhiSQA.predict_dir`
and `predict_batch` return absolute paths, as before.

**Resumability.** Each GPU process appends to its own `scores.jsonl.shard<i>`,
which are merged at the end. If a run is killed, rerun the same command with
`--resume`: completed items are skipped, and a half-written trailing line is
discarded rather than corrupting the record after it. Resume also works after a
run that already completed.

**Audio longer than 30 s.** By default only the first 30 s of a file is scored
(with a warning) — this is the model's fixed input length. To score a long file
in full, use `chunk_mode="windows"`, which scores every 30 s window and averages
them per file:

```python
whisqa.annotate("/data/podcasts", "scores.jsonl", chunk_mode="windows")
```

**Precision.** The Whisper encoder runs in **float16 on every CUDA device** and
float32 on CPU; the prediction head is always float32. Measured against a
float32 baseline on 32 real 30 s speech files:

| encoder dtype | max deviation from fp32 | bias | Pearson r |
|---|---|---|---|
| float16 (default, RTX 3090) | 1.2e-3 MOS | +1.6e-4 | 0.9999989 |
| float16 (default, RTX 2080 Ti) | 1.1e-3 MOS | +1.5e-4 | 0.9999990 |
| bfloat16 (RTX 3090) | 1.6e-2 MOS | +3.3e-3 | 0.9999314 |

bfloat16 is available with `dtype="bfloat16"` (`--dtype bfloat16`) but there is
no reason to reach for it: it is an order of magnitude further from float32 at
**the same speed and the same memory** (76.6 ms per batch of 8 either way on an
RTX 3090, 633 MB peak either way), so float16 is accuracy for free rather than a
trade. Its usual advantage — fp32's exponent range — does not apply
here, because the log-mel front end normalises the encoder's input into roughly
[-1.5, +3.7] whatever the audio is, and the largest activation anywhere in the
encoder is ~8e2 against float16's 65504 ceiling. Full-scale, clipped,
DC-offset, digitally silent and 32768x overdriven inputs were all checked for
overflow; none of them comes close.

**Mixed-GPU consistency.** Because the dtype no longer varies by device, a
corpus split across different cards is consistent: the same file scores within
5.1e-4 MOS on an RTX 3090 and an RTX 2080 Ti, which is tighter than the 6.9e-4
MOS the two cards manage in float32. (Under the old per-device policy — bf16 on
sm_80+, fp16 below — the same comparison was 1.6e-2 MOS.) There is no longer
any need to force a dtype for corpus-wide consistency.

## Citation

[![arXiv](https://img.shields.io/badge/arXiv-2508.02210-b31b1b.svg)](https://arxiv.org/abs/2508.02210)

If you use WhiSQA in your work, please cite the original authors:

```bibtex
@inproceedings{close2025whisqa,
  title     = {{WhiSQA}: Non-Intrusive Speech Quality Prediction Using {Whisper} Encoder Features},
  author    = {Close, George and Hong, Kris Y. and Hain, Thomas and Goetze, Stefan},
  booktitle = {Speech and Computer -- 27th International Conference, {SPECOM} 2025,
               Szeged, Hungary, October 13--15, 2025, Proceedings, Part {I}},
  editor    = {Karpov, Alexey and Gosztolya, G{\'a}bor},
  series    = {Lecture Notes in Computer Science},
  volume    = {16187},
  pages     = {39--51},
  publisher = {Springer},
  year      = {2025},
  doi       = {10.1007/978-3-032-07956-5_3},
}
```
