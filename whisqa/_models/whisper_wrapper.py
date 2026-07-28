from contextlib import contextmanager, nullcontext
from functools import lru_cache
from importlib.resources import as_file, files
from typing import Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn
from transformers import WhisperFeatureExtractor, WhisperModel

SAMPLE_RATE = 16000
N_FFT = 400
N_MELS = 80
HOP_LENGTH = 160
CHUNK_LENGTH = 30
N_SAMPLES = CHUNK_LENGTH * SAMPLE_RATE


def pad_or_trim(array: torch.Tensor, length: int = N_SAMPLES, *, axis: int = -1) -> torch.Tensor:
    """Pad or trim a tensor to exactly `length` samples along `axis`."""
    if array.shape[axis] > length:
        array = array.index_select(axis, torch.arange(length, device=array.device))
    if array.shape[axis] < length:
        pad_widths = [(0, 0)] * array.ndim
        pad_widths[axis] = (0, length - array.shape[axis])
        array = F.pad(array, [p for sizes in pad_widths[::-1] for p in sizes])
    return array


@lru_cache(maxsize=None)
def _mel_filter_matrix(n_mels: int) -> np.ndarray:
    ref = files("whisqa._models").joinpath("mel_filters.npz")
    with as_file(ref) as path:
        with np.load(path, allow_pickle=True) as f:
            return f[f"mel_{n_mels}"]


@lru_cache(maxsize=None)
def mel_filters(device, n_mels: int = N_MELS) -> torch.Tensor:
    assert n_mels == 80, f"Unsupported n_mels: {n_mels}"
    return torch.from_numpy(_mel_filter_matrix(n_mels)).to(device)


def log_mel_spectrogram(
    audio: Union[np.ndarray, torch.Tensor],
    n_mels: int = N_MELS,
    padding: int = 0,
    device: Optional[Union[str, torch.device]] = None,
) -> torch.Tensor:
    if device is not None:
        audio = audio.to(device)
    if padding > 0:
        audio = F.pad(audio, (0, padding))
    window = torch.hann_window(N_FFT).to(audio.device)
    stft = torch.stft(audio, N_FFT, HOP_LENGTH, window=window, return_complex=True)
    magnitudes = stft[..., :-1].abs() ** 2
    filters = mel_filters(audio.device, n_mels)
    mel_spec = filters @ magnitudes
    log_spec = torch.clamp(mel_spec, min=1e-10).log10()
    # The -80 dB floor must be computed PER ITEM. Using a scalar `.max()` over
    # the whole tensor makes the floor depend on the loudest item in the batch,
    # so every score would change with batch composition. `amax` over the last
    # two dims keeps this exactly batch-1-equivalent for any batch size.
    log_spec = torch.maximum(log_spec, log_spec.amax(dim=(-2, -1), keepdim=True) - 8.0)
    log_spec = (log_spec + 4.0) / 4.0
    return log_spec


try:
    from torch.nn.attention import SDPBackend, sdpa_kernel

    _HAS_SDPA_KERNEL = True
except ImportError:  # torch < 2.1
    _HAS_SDPA_KERNEL = False


def _attention_ctx(device: torch.device):
    """Restrict the SDPA backend where the default dispatch would fail.

    On pre-Ampere CUDA cards (e.g. the RTX 2080 Ti, sm_75) the FlashAttention
    kernel is unavailable and SDPA raises "FlashAttention only supports Ampere
    GPUs or newer" rather than falling back. Selecting the memory-efficient
    backend explicitly keeps those cards working; it still avoids materialising
    the (B, 12, 1500, 1500) score tensor that eager attention would build.
    """
    if not _HAS_SDPA_KERNEL or device.type != "cuda":
        return nullcontext()
    major, _ = torch.cuda.get_device_capability(device)
    if major >= 8:
        return nullcontext()  # Flash is supported and fastest here
    return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION, SDPBackend.MATH])


_REDUCED_PRECISION_FLAGS = (
    "allow_bf16_reduced_precision_reduction",
    "allow_fp16_reduced_precision_reduction",
)


@contextmanager
def _exact_reduction(device: torch.device):
    """Force fp32 accumulation of cuBLAS split-K partial sums.

    By default PyTorch lets cuBLAS accumulate the partial sums of a split-K
    matmul in the *input* dtype. Whether a kernel splits K at all depends on
    the M dimension, which here is the batch size — so at ``B=1`` cuBLAS picks
    a split-K GEMV that reduces in bfloat16, while at ``B>=2`` it picks a GEMM
    that reduces in float32. The two give different answers, and the gap grows
    through the 12 encoder layers: on an RTX 3090 the last hidden state
    diverged by 2.0e-2 RMS-relative and the final MOS by 5.8e-4 (~0.004 MOS)
    between ``B=1`` and ``B=8``.

    That is not the batch-composition bug — it does not depend on *which*
    files share the batch — but it does make a score depend on batch size,
    which is exactly what the batching work promises it will not do. Pinning
    the accumulation to float32 makes the encoder bit-identical at every batch
    size (measured: hidden-state maxdiff 0.0 at layers 1, 6 and 12; final
    scores agree to 3e-8, i.e. float32 head noise only) and, because the
    ``B>=2`` path was already accumulating in float32, it does not change any
    batched result. Indicative cost on an RTX 3090 at B=16: 146.9 ms vs
    146.6 ms per batch, i.e. inside run-to-run noise.

    Verified again after float16 became the default on every CUDA device: fed
    bit-identical mel, the fp16 encoder is bit-identical at ``B`` in
    {1, 2, 4, 8, 16} on sm_86 for every item, exactly as bf16 is. The residual
    batch-size spread the fp16 path still shows end to end (6.2e-5 raw,
    3.1e-4 MOS, worst pair over the same range) enters *upstream* of here:
    ``torch.stft`` takes a different path at ``B=1`` and moves the float32
    log-mel by one float32 ulp. fp16 has the resolution to carry that into the
    encoder, where 12 layers amplify it; bf16 rounds it away at the cast and
    so looks exact. Nothing in this context manager can reach it.

    Turing (sm_75, float16) cannot be made exact this way — the
    memory-efficient SDPA kernel also restructures its reduction with the
    batch dimension, so there ``B=1`` and ``B=2`` differ from ``B>=4`` even on
    identical mel (1.4e-4 raw worst pair) — but the flag still tightens it, so
    it is set for both dtypes. Turing's mel, unlike sm_86's, is bit-identical
    at every batch size: the two cards' residuals come from opposite ends of
    the pipeline.
    """
    if device.type != "cuda":
        yield
        return
    matmul = torch.backends.cuda.matmul
    saved = {
        name: getattr(matmul, name)
        for name in _REDUCED_PRECISION_FLAGS
        if hasattr(matmul, name)
    }
    for name in saved:
        setattr(matmul, name, False)
    try:
        yield
    finally:
        for name, value in saved.items():
            setattr(matmul, name, value)


def _load_whisper_encoder(model_name: str, dtype: torch.dtype):
    """Load the Whisper encoder, forcing the SDPA attention kernel.

    Eager attention materialises a ``(B, n_head, 1500, 1500)`` score tensor in
    every one of the 12 encoder layers (~54 MB per item per layer in bf16),
    which is what caps the usable batch size. SDPA's memory-efficient backend
    never materialises it and works on sm_75 as well as sm_86.

    ``attn_implementation`` requires transformers >= 4.36 for Whisper, and
    transformers >= 5 renamed ``torch_dtype`` to ``dtype``; both spellings are
    tried so the package works across the supported range.
    """
    for dtype_kw in ("dtype", "torch_dtype"):
        try:
            return WhisperModel.from_pretrained(
                model_name,
                attn_implementation="sdpa",
                **{dtype_kw: dtype},
            ).encoder
        except TypeError:
            continue
    # Last resort: no dtype kwarg accepted at all — load then cast.
    return WhisperModel.from_pretrained(
        model_name, attn_implementation="sdpa"
    ).encoder.to(dtype)


class WhisperWrapper_encoder(nn.Module):
    """Whisper encoder feature extractor (frozen during SQA training)."""

    def __init__(
        self,
        layer=None,
        use_feat_extractor: bool = False,
        pretrained_model: Optional[str] = None,
        dtype: torch.dtype = torch.float16,
    ):
        super().__init__()
        self.use_feat_extractor = use_feat_extractor
        self.layer = layer
        self.dtype = dtype

        if not use_feat_extractor:
            self.feature_extractor = WhisperFeatureExtractor.from_pretrained(
                "openai/whisper-small"
            )
        model_name = pretrained_model or "openai/whisper-small"
        self.model = _load_whisper_encoder(model_name, dtype)

    @property
    def device(self) -> torch.device:
        """Live device of the encoder weights.

        Derived from the parameters rather than cached at construction time:
        a cached ``"cuda"`` string always resolves to ``cuda:0``, so
        ``model.to("cuda:1")`` would put weights on GPU 1 and inputs on GPU 0.
        """
        return next(self.model.parameters()).device

    def forward(
        self, data: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, ...]]:
        if self.use_feat_extractor:
            data_padded = pad_or_trim(data, length=N_SAMPLES).to(self.device)
            # STFT requires float32; cast to encoder dtype afterwards
            data_feats = log_mel_spectrogram(data_padded).to(self.dtype)
        else:
            d_list = [d.to("cpu").tolist() for d in data]
            data = self.feature_extractor(d_list, sampling_rate=16000, return_tensors="pt")
            data_feats = data.input_features.to(self.device).to(self.dtype)

        with _attention_ctx(self.device), _exact_reduction(self.device):
            if self.layer is None:
                out = self.model(input_features=data_feats, return_dict=True)
                return out[0]

            out = self.model(
                input_features=data_feats,
                return_dict=True,
                output_hidden_states=True,
            )

        if self.layer == -1:
            # Return the tuple as-is. Stacking into (B, 1500, 768, 13) would
            # duplicate the tuple HF already holds (~30 MB/item in bf16) purely
            # so the caller can collapse it again; callers do the weighted sum
            # over the tuple instead. See SingleHeadPredictor.forward.
            return tuple(out.hidden_states)
        return out.hidden_states[self.layer]
