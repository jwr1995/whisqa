"""WhiSQA: Whisper-based Speech Quality Assessment."""

import os
import sys
import warnings
from pathlib import Path
from typing import Iterator, List, Optional, Sequence, Union

import numpy as np
import soundfile as sf
import torch
import torchaudio.functional

from whisqa._checkpoints import get_checkpoint_stream
from whisqa._models.predictors import MultiHeadPredictor, SingleHeadPredictor

__version__ = "0.2.0"
__all__ = [
    "predict",
    "load_model",
    "default_dtype",
    "WhiSQA",
    "annotate",
]

_DIMENSIONS = ["mos", "noisiness", "coloration", "discontinuity", "loudness"]

from whisqa._data import AUDIO_EXTENSIONS as _AUDIO_EXTENSIONS  # noqa: E402

AudioInput = Union[str, os.PathLike, np.ndarray, torch.Tensor]


def _get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def default_dtype(device: Union[str, torch.device, None] = None) -> torch.dtype:
    """Best encoder dtype for *device*: float16 on GPU, float32 on CPU.

    float16 everywhere on CUDA, on every generation. It used to be bfloat16 on
    sm_80+ and float16 below, on the assumption that bf16 was the better modern
    default; measured against a float32 baseline on real speech that was wrong
    on both counts. On an RTX 3090 (sm_86), over 32 real 30 s files:

    ==========  ==============  ==========  =========
    encoder     max abs dev     bias        Pearson r
    ==========  ==============  ==========  =========
    float16     1.2e-3 MOS      +1.6e-4     0.9999989
    bfloat16    1.6e-2 MOS      +3.3e-3     0.9999314
    ==========  ==============  ==========  =========

    bf16 is 14x further from float32 than fp16 is, which is the same order as
    an int8 engine that was rejected on accuracy grounds. Speed is not the
    reason for the choice: the two measure equal on this card (76.6 ms per
    batch of 8, both), so this is accuracy for free rather than a trade.
    bf16's wider exponent buys nothing here:
    the log-mel front end normalises the encoder's input into roughly
    [-1.5, +3.7] for *any* input signal — full-scale, clipped, DC-offset, or
    32768x overdriven — and the largest activation anywhere in the encoder is
    ~8e2 against fp16's 65504 ceiling, so there is no overflow to protect
    against. bf16 remains available via an explicit ``dtype=`` override.

    A single CUDA dtype also makes scores device-independent: the same file
    scored on an RTX 3090 and an RTX 2080 Ti now agrees to 5.1e-4 MOS, against
    1.6e-2 MOS under the old mixed policy — better than the 6.9e-4 MOS the two
    cards manage in float32.

    CPU stays float32: reduced precision there is slower, not faster.
    """
    device = torch.device(device) if device is not None else _get_device()
    if device.type in ("cuda", "mps"):
        return torch.float16
    return torch.float32


def _load_audio(
    audio: AudioInput,
    sample_rate: Optional[int],
    assume_sample_rate: Optional[int] = None,
) -> tuple:
    """Return ``(waveform, sample_rate)`` with waveform shape ``(1, samples)``."""
    if isinstance(audio, (str, os.PathLike)):
        data, sr = sf.read(audio, dtype="float32", always_2d=True)
        return torch.from_numpy(data.T), sr

    if sample_rate is None:
        if assume_sample_rate is None:
            raise ValueError(
                "sample_rate is required for array/tensor input — the sample rate "
                "cannot be inferred from a bare array. Pass sample_rate=<Hz>, or "
                "pass assume_sample_rate=16000 to explicitly opt in to assuming "
                "16 kHz. (File-path input reads the rate from the file header.)"
            )
        warnings.warn(
            f"sample_rate was not provided for array/tensor input — assuming "
            f"{assume_sample_rate} Hz because assume_sample_rate was set.",
            UserWarning,
            stacklevel=3,
        )
        sample_rate = assume_sample_rate

    if isinstance(audio, np.ndarray):
        audio = torch.from_numpy(np.asarray(audio, dtype=np.float32))

    if not isinstance(audio, torch.Tensor):
        raise TypeError(
            f"audio must be a file path, numpy array, or torch tensor; got {type(audio).__name__}."
        )

    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    elif audio.ndim != 2:
        raise ValueError(
            f"Audio tensor must be 1-D (samples,) or 2-D (1, samples); got shape {tuple(audio.shape)}."
        )

    return audio, sample_rate


def load_model(
    model_type: str = "single",
    dtype: Optional[torch.dtype] = None,
    device: Union[str, torch.device, None] = None,
) -> torch.nn.Module:
    """
    Load a WhiSQA model with pre-trained head weights.

    The WhiSQA head weights are bundled with the package (no download needed).
    The Whisper encoder (``openai/whisper-small``, ~240 MB) is downloaded from
    HuggingFace Hub on the first call and cached in ``~/.cache/huggingface/``.

    Args:
        model_type: ``'single'`` for MOS-only, ``'multi'`` for MOS + four
                    P.835 speech quality dimensions.
        dtype:      Floating-point dtype for the Whisper encoder. Defaults to
                    the best choice for the target device (see
                    :func:`default_dtype`): float16 on CUDA, float32 on CPU.
                    Pass ``torch.float32`` for maximum compatibility. The head
                    always stays float32.
        device:     Target device, e.g. ``'cuda:1'``. Defaults to the best
                    available device.

    Returns:
        An ``eval()``-mode model on *device*.
    """
    device = torch.device(device) if device is not None else _get_device()
    if dtype is None:
        dtype = default_dtype(device)

    if model_type == "single":
        model = SingleHeadPredictor(dtype=dtype)
    elif model_type == "multi":
        model = MultiHeadPredictor(dtype=dtype)
    else:
        raise ValueError(
            f"Unknown model type {model_type!r}. Choose 'single' or 'multi'."
        )

    stream = get_checkpoint_stream(model_type)
    state_dict = torch.load(stream, map_location=device, weights_only=True)
    model.load_state_dict(state_dict, strict=False)
    model.eval()
    model.to(device)
    # Apply dtype only to the encoder — it dominates memory and compute.
    # The head stays float32 to avoid BatchNorm dtype issues on CPU.
    model.feat_extract.to(dtype)
    return model


def predict(
    audio: AudioInput,
    model_type: str = "single",
    sample_rate: Optional[int] = None,
    warn_resample: bool = True,
    model: Optional[torch.nn.Module] = None,
    assume_sample_rate: Optional[int] = None,
) -> dict:
    """
    Predict speech quality scores for an audio signal.

    Args:
        audio:        Audio to score. Accepts:

                      * **File path** (``str`` or :class:`pathlib.Path`) — any
                        format supported by libsndfile. ``sample_rate`` is read
                        from the file and the ``sample_rate`` argument is ignored.
                      * **NumPy array** — shape ``(samples,)`` or ``(1, samples)``,
                        float32. ``sample_rate`` must be provided.
                      * **Torch tensor** — shape ``(samples,)`` or ``(1, samples)``.
                        ``sample_rate`` must be provided.

                      All inputs must be mono. Any sample rate is accepted;
                      audio is resampled to 16 kHz automatically if needed.

        model_type:   ``'single'`` (MOS only) or ``'multi'`` (MOS + Noisiness,
                      Coloration, Discontinuity, Loudness). Ignored when
                      ``model`` is supplied — the supplied model's type takes
                      precedence. A :class:`UserWarning` is emitted if the
                      two conflict.
        sample_rate:  Sample rate in Hz. Required for array/tensor inputs;
                      ignored for file paths. Omitting it for an array raises
                      :class:`ValueError` — see ``assume_sample_rate``.
        warn_resample: Emit a :class:`UserWarning` when audio is not 16 kHz.
                       Pass ``False`` to suppress.
        model:        Pre-loaded model from :func:`load_model`. Use
                      :class:`WhiSQA` for repeated inference instead of
                      managing the model object manually.
        assume_sample_rate: Opt in to a fallback rate for array/tensor input
                      when ``sample_rate`` is omitted, e.g.
                      ``assume_sample_rate=16000``. Off by default: guessing
                      wrong silently mis-scores the audio (a 44.1 kHz array
                      read as 16 kHz is pitched down ~2.8x), and a bad score
                      is worse than a loud failure.

    Returns:
        ``dict`` with ``'mos'`` and (for ``model_type='multi'``) the four
        P.835 dimensions ``'noisiness'``, ``'coloration'``, ``'discontinuity'``,
        and ``'loudness'``. All values are on the MOS scale 1–5.
    """
    waveform, sr = _load_audio(audio, sample_rate, assume_sample_rate)

    if waveform.shape[0] != 1:
        raise ValueError(
            f"Audio must be mono (1 channel), got {waveform.shape[0]} channels."
        )

    if sr != 16000:
        if warn_resample:
            warnings.warn(
                f"Input sample rate is {sr} Hz; resampling to 16000 Hz. "
                "Pass warn_resample=False to suppress this warning.",
                UserWarning,
                stacklevel=2,
            )
        waveform = torchaudio.functional.resample(waveform, sr, 16000)

    if model is None:
        model = load_model(model_type)
    else:
        _actual = "multi" if isinstance(model, MultiHeadPredictor) else "single"
        if model_type != "single" and model_type != _actual:
            warnings.warn(
                f"model_type={model_type!r} was supplied but the provided model is a "
                f"{type(model).__name__} ({_actual!r}). model_type is ignored when "
                "model= is given; the supplied model's type takes precedence.",
                UserWarning,
                stacklevel=2,
            )

    _is_multi = isinstance(model, MultiHeadPredictor)
    device = next(model.parameters()).device
    waveform = waveform.to(device)

    with torch.no_grad():
        score = model(waveform)

    if _is_multi:
        score = score.squeeze(0)
        return {dim: round(score[i].item() * 5, 4) for i, dim in enumerate(_DIMENSIONS)}
    else:
        return {"mos": round(score.item() * 5, 4)}


def _average(rows: List[dict]) -> dict:
    """Mean each score key across a file's 30 s windows."""
    if len(rows) == 1:
        return dict(rows[0])
    keys = rows[0].keys()
    out = {k: round(sum(r[k] for r in rows) / len(rows), 4) for k in keys}
    out["n_windows"] = len(rows)
    return out


def annotate(
    directory: Union[str, Path],
    output: Union[str, Path],
    model_type: str = "single",
    devices: Optional[Sequence[str]] = None,
    batch_size: int = 16,
    workers: Optional[int] = None,
    resume: bool = False,
    chunk_mode: str = "first",
    recursive: bool = True,
    fmt: str = "jsonl",
    dtype: Optional[str] = None,
    progress: bool = True,
) -> List[dict]:
    """Mass-annotate *directory*, writing results to *output*.

    Runs one independent process per device (see :mod:`whisqa._runner`), with
    per-shard JSONL checkpointing so an interrupted run can be resumed with
    ``resume=True``.
    """
    from whisqa._runner import run_annotation

    return run_annotation(
        directory,
        output,
        model_type=model_type,
        devices=devices,
        batch_size=batch_size,
        workers=workers,
        resume=resume,
        chunk_mode=chunk_mode,
        recursive=recursive,
        fmt=fmt,
        dtype=dtype,
        progress=progress,
    )


class WhiSQA:
    """
    Stateful WhiSQA scorer that keeps the model in memory between calls.

    Prefer this over calling :func:`predict` repeatedly when scoring multiple
    files — the Whisper encoder is loaded once in ``__init__`` and reused
    for every subsequent call.

    Args:
        model_type: ``'single'`` (MOS only) or ``'multi'`` (MOS + four
                    P.835 dimensions). Passed to :func:`load_model`.

    Example::

        scorer = whisqa.WhiSQA("single")

        # file path
        scorer.predict("speech.wav")

        # numpy / tensor
        scorer.predict(waveform, sample_rate=16000)

        # whole directory
        results = scorer.predict_dir("/path/to/wavs")
    """

    def __init__(
        self,
        model_type: str = "single",
        dtype: Optional[torch.dtype] = None,
        device: Union[str, torch.device, None] = None,
    ):
        self.model_type = model_type
        self._model = load_model(model_type, dtype=dtype, device=device)

    @property
    def model(self) -> torch.nn.Module:
        return self._model

    @property
    def device(self) -> torch.device:
        return next(self._model.parameters()).device

    @property
    def is_multi(self) -> bool:
        return isinstance(self._model, MultiHeadPredictor)

    def predict(
        self,
        audio: AudioInput,
        sample_rate: Optional[int] = None,
        warn_resample: bool = True,
        assume_sample_rate: Optional[int] = None,
    ) -> dict:
        """Score a single audio signal. See :func:`predict` for argument details."""
        return predict(
            audio,
            sample_rate=sample_rate,
            warn_resample=warn_resample,
            model=self._model,
            assume_sample_rate=assume_sample_rate,
        )

    # ------------------------------------------------------------------ #
    # Batched inference                                                    #
    # ------------------------------------------------------------------ #

    def predict_batch(
        self,
        paths: Sequence[Union[str, Path]],
        batch_size: int = 16,
        workers: Optional[int] = None,
        chunk_mode: str = "first",
    ) -> List[dict]:
        """Score a list of files in batches on this scorer's device.

        Results are returned in the same order as *paths*. Because every input
        is padded to a fixed 30 s, no item can influence another: a file's
        score is bit-identical whatever else shares its batch. Batch *size* is
        also exact on Ampere and newer; on Turing in float16 it moves by up to
        7.4e-5 (0.0004 MOS). See ``tests/test_batch.py``.

        Args:
            paths:      Audio file paths.
            batch_size: Items per forward pass.
            workers:    DataLoader worker processes. ``None`` picks a default.
            chunk_mode: ``'first'`` scores only the first 30 s of each file
                        (warning if longer); ``'windows'`` scores every 30 s
                        window and averages them per file.
        """
        return list(
            self.predict_iter(
                paths, batch_size=batch_size, workers=workers, chunk_mode=chunk_mode
            )
        )

    def predict_iter(
        self,
        paths: Sequence[Union[str, Path]],
        batch_size: int = 16,
        workers: Optional[int] = None,
        chunk_mode: str = "first",
    ) -> Iterator[dict]:
        """Streaming form of :meth:`predict_batch`.

        Yields one dict per file as soon as its batch completes, so a caller
        can write results incrementally instead of buffering the whole run.
        """
        from whisqa._data import build_window_index, make_loader
        from whisqa.batch import _rows_to_dicts, score_waveforms

        paths = [Path(p) for p in paths]
        if not paths:
            return

        items = build_window_index(paths, chunk_mode=chunk_mode)
        loader = make_loader(
            items,
            batch_size=batch_size,
            workers=workers,
            pin_memory=self.device.type == "cuda",
        )

        # How many windows each file is expected to contribute. Files that
        # build_window_index could not open are absent, so they expect 0 and
        # are skipped rather than blocking the stream behind them.
        expected: dict = {}
        for it in items:
            expected[it.path] = it.n_windows

        order = [str(p) for p in paths]
        seen: dict = {}   # windows processed, successful or not
        good: dict = {}   # successful rows only
        emitted = 0

        for waves, idx, ok in loader:
            scores = score_waveforms(self._model, waves)
            rows = _rows_to_dicts(scores, self.is_multi)
            for row, i, is_ok in zip(rows, idx.tolist(), ok.tolist()):
                path = items[i].path
                seen[path] = seen.get(path, 0) + 1
                if is_ok:
                    good.setdefault(path, []).append(row)

            # Emit every file whose windows have all been accounted for.
            # The loader does not shuffle, so this preserves input order.
            while emitted < len(order):
                p = order[emitted]
                if seen.get(p, 0) < expected.get(p, 0):
                    break
                rows_p = good.get(p)
                if rows_p:                      # unreadable files are skipped
                    yield {"file": p, **_average(rows_p)}
                emitted += 1

    def predict_dir(
        self,
        directory: Union[str, Path],
        recursive: bool = True,
        warn_resample: bool = True,
        batch_size: int = 1,
        workers: Optional[int] = None,
        chunk_mode: str = "first",
    ) -> List[dict]:
        """
        Score every audio file in *directory*.

        Supported extensions: ``wav``, ``flac``, ``ogg``, ``aiff``, ``au``.
        Files that cannot be scored are skipped with a warning to stderr.

        Args:
            directory:    Path to a directory.
            recursive:    If ``True`` (default), search sub-directories too.
            warn_resample: Passed through to :meth:`predict` for each file.
            batch_size:   Items per forward pass. Defaults to ``1`` to preserve
                          the original per-file semantics (including the
                          per-file skip-on-error behaviour). Raise it — or use
                          :meth:`predict_batch` — for mass annotation.
            workers:      DataLoader workers when ``batch_size > 1``.
            chunk_mode:   ``'first'`` (default) or ``'windows'``.

        Returns:
            List of result dicts, each with an extra ``'file'`` key containing
            the absolute path string, in the order files were discovered.
        """
        directory = Path(directory)
        if not directory.is_dir():
            raise NotADirectoryError(f"{directory} is not a directory.")

        pattern = "**/*" if recursive else "*"
        files = sorted(
            p for p in directory.glob(pattern)
            if p.is_file() and p.suffix.lower() in _AUDIO_EXTENSIONS
        )

        if not files:
            warnings.warn(
                f"No audio files found in {directory}.",
                UserWarning,
                stacklevel=2,
            )
            return []

        if batch_size > 1 or chunk_mode != "first":
            return self.predict_batch(
                files,
                batch_size=batch_size,
                workers=workers,
                chunk_mode=chunk_mode,
            )

        results = []
        for f in files:
            try:
                scores = self.predict(f, warn_resample=warn_resample)
                results.append({"file": str(f), **scores})
            except Exception as exc:
                print(f"Warning: skipping {f.name} — {exc}", file=sys.stderr)

        return results
