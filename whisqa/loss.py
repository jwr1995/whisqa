"""
Differentiable WhiSQA loss.

Uses the ``openai-whisper`` package's torch implementation of the Whisper
log-Mel front end (``whisper.audio.log_mel_spectrogram`` and
``whisper.audio.pad_or_trim``), so gradients flow from the predicted quality
score all the way back to the input waveform. This makes WhiSQA usable as a
training objective, e.g. for speech enhancement models.

Install the extra dependency with::

    pip install "whisqa[loss]"
"""
from typing import Optional, Sequence

import torch
import torchaudio.functional
from torch import Tensor, nn

__all__ = ["WhiSQALoss", "whisper_log_mel"]

_SAMPLE_RATE = 16000


def _import_whisper_audio():
    try:
        from whisper import audio as whisper_audio
    except ImportError as exc:  # pragma: no cover - exercised only without the extra
        raise ImportError(
            "WhiSQALoss needs the 'openai-whisper' package for its differentiable "
            "feature extraction. Install it with: pip install \"whisqa[loss]\""
        ) from exc
    return whisper_audio


def whisper_log_mel(audio: Tensor, n_mels: int = 80) -> Tensor:
    """
    Differentiable Whisper log-Mel features for a batch of 16 kHz waveforms.

    Each item is padded/trimmed to 30 s and passed through
    ``whisper.audio.log_mel_spectrogram`` *individually*, because that function
    clamps its dynamic range against the max of the whole tensor it is given.
    Doing it per item keeps every item independent of the rest of the batch,
    matching what WhiSQA sees at inference time.

    Args:
        audio: Waveforms, shape ``(B, T)`` or ``(T,)``, sampled at 16 kHz.
        n_mels: Number of Mel bins (WhiSQA uses 80).

    Returns:
        Tensor of shape ``(B, n_mels, 3000)``.
    """
    wa = _import_whisper_audio()
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if audio.ndim != 2:
        raise ValueError(
            f"audio must have shape (B, T) or (T,); got {tuple(audio.shape)}."
        )
    audio = wa.pad_or_trim(audio.float(), wa.N_SAMPLES)
    return torch.stack([wa.log_mel_spectrogram(x, n_mels=n_mels) for x in audio])


class WhiSQALoss(nn.Module):
    """
    Differentiable WhiSQA quality loss.

    The WhiSQA model is frozen and kept in ``eval()`` mode; gradients flow only
    to the input waveform. The loss is ``1 - score`` where ``score`` is the
    WhiSQA output in ``[0, 1]`` (``MOS = 5 * score``), so minimising the loss
    maximises predicted quality.

    Args:
        model_type:  ``'single'`` (MOS) or ``'multi'`` (MOS + four P.835
                     dimensions).
        sample_rate: Sample rate of the waveforms passed to :meth:`forward`.
                     Non-16 kHz input is resampled differentiably.
        weights:     ``'multi'`` only. Weights for the five dimensions
                     ``[mos, noisiness, coloration, discontinuity, loudness]``.
                     Defaults to an equal-weight average.
        reduction:   ``'mean'`` | ``'sum'`` | ``'none'`` over the batch.
        dtype:       Encoder dtype. Defaults to ``torch.float32`` for stable
                     gradients (inference defaults to bfloat16).
        model:       Optional pre-loaded model from :func:`whisqa.load_model`.

    Input:
        Waveforms of shape ``(B, T)`` or ``(T,)``. Audio longer than 30 s is
        trimmed (as in WhiSQA inference).

    Example::

        criterion = whisqa.WhiSQALoss()
        loss = criterion(enhanced)          # enhanced: (B, T) at 16 kHz
        loss.backward()
    """

    def __init__(
        self,
        model_type: str = "single",
        sample_rate: int = _SAMPLE_RATE,
        weights: Optional[Sequence[float]] = None,
        reduction: str = "mean",
        dtype: torch.dtype = torch.float32,
        model: Optional[nn.Module] = None,
    ):
        super().__init__()
        _import_whisper_audio()  # fail early with a helpful message
        if reduction not in ("mean", "sum", "none"):
            raise ValueError(f"reduction must be 'mean', 'sum' or 'none'; got {reduction!r}.")

        if model is None:
            from whisqa import load_model

            model = load_model(model_type, dtype=dtype)
        model.requires_grad_(False)
        model.eval()
        self.model = model
        self.sample_rate = sample_rate
        self.reduction = reduction

        if weights is not None:
            w = torch.as_tensor(weights, dtype=torch.float32)
            if w.shape != (5,):
                raise ValueError(f"weights must have 5 elements; got shape {tuple(w.shape)}.")
            self.register_buffer("weights", w / w.sum(), persistent=False)
        else:
            self.weights = None

    def train(self, mode: bool = True) -> "WhiSQALoss":
        # Keep the frozen WhiSQA model in eval mode (BatchNorm running stats,
        # no dropout) even if a parent module calls .train().
        super().train(mode)
        self.model.eval()
        return self

    def scores(self, audio: Tensor) -> Tensor:
        """
        Differentiable WhiSQA scores in ``[0, 1]``.

        Returns shape ``(B,)`` for the single-head model and ``(B, 5)`` for the
        multi-head model.
        """
        if self.sample_rate != _SAMPLE_RATE:
            audio = torchaudio.functional.resample(audio, self.sample_rate, _SAMPLE_RATE)
        device = next(self.model.parameters()).device
        mel = whisper_log_mel(audio.to(device))
        out = self.model.forward_mel(mel)
        return out.reshape(out.shape[0], -1).squeeze(-1)

    def forward(self, audio: Tensor) -> Tensor:
        s = self.scores(audio)
        if s.ndim == 2:  # multi-head: (B, 5)
            w = self.weights if self.weights is not None else s.new_full((s.shape[1],), 1 / s.shape[1])
            s = s @ w.to(s)
        loss = 1.0 - s
        if self.reduction == "mean":
            return loss.mean()
        if self.reduction == "sum":
            return loss.sum()
        return loss
