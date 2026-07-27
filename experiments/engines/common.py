"""
Shared plumbing for the inference-engine exploration.

EXPLORATORY CODE -- not part of the whisqa package, not on the supported
inference path. Nothing here is imported by ``whisqa/``.

The WhiSQA forward pass is::

    waveform (B, 480000)          # pad_or_trim to exactly 30 s
      -> log_mel_spectrogram      -> (B, 80, 3000)
      -> Whisper-small encoder    -> 13 hidden states
      -> stack                    -> (B, 1500, 768, 13)
      -> @ softmax(layer_weights) -> (B, 1500, 768)
      -> head (BN + 4-layer TransformerEncoder + attention pool + sigmoid)

Roughly all of the FLOPs are in the encoder, so this module gives every
engine the same three seams to plug into:

* :class:`Frontend`       waveform -> mel                 (kept in torch always)
* :class:`EncoderStack13` mel -> (B, 1500, 768, 13)       (the export target)
* :class:`EncoderFused`   mel -> (B, 1500, 768)           (layer weights folded in)
* :class:`Head`           (B, 1500, 768) -> score

An engine only has to replace the encoder; :class:`Pipeline` glues whatever
callable you give it back onto the torch front-end and head so that the
end-to-end number and the accuracy check are apples-to-apples.
"""
from __future__ import annotations

import contextlib
import json
import os
import statistics
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import soundfile as sf
import torch
from torch import Tensor, nn

REPO_ROOT = Path(__file__).resolve().parents[2]
ART_DIR = Path(__file__).resolve().parent / "artifacts"
RES_DIR = Path(__file__).resolve().parent / "results"
AUDIO_DIR = Path(os.environ.get("WHISQA_AUDIO_DIR", "/mnt/data/speech/voicebank-demand"))

N_SAMPLES = 480_000
N_MELS = 80
N_FRAMES = 3000
ENC_FRAMES = 1500
ENC_DIM = 768
N_HIDDEN_STATES = 13


# --------------------------------------------------------------------------
# model pieces
# --------------------------------------------------------------------------
def load_whisqa(model_type: str = "single", device: str = "cuda:0") -> nn.Module:
    """Load the real shipped WhiSQA model (fp32, eval) on *device*."""
    import whisqa

    model = whisqa.load_model(model_type)
    model.eval()
    model.to(device)
    # WhisperWrapper_encoder hard-codes self.device = "cuda" in __init__, which
    # would silently move the mel back to cuda:0 when benchmarking on cuda:1.
    model.feat_extract.device = device
    return model


class Frontend(nn.Module):
    """
    waveform (B, S) -> log-mel (B, 80, 3000). Always plain torch.

    ``per_item_max`` controls the dynamic-range floor in the log-mel step.

    whisqa's shipped ``log_mel_spectrogram`` does
    ``torch.maximum(log_spec, log_spec.max() - 8.0)`` where ``log_spec.max()``
    is a **global** max over the whole tensor. At batch size 1 (the only size
    the shipped ``predict()`` ever uses) that is the per-item max. At batch
    size > 1 the floor is set by the loudest file in the batch, so a file's
    MOS score changes depending on what it was batched with -- deviations of
    ~0.1 MOS were measured here. ``per_item_max=True`` reproduces the
    shipped batch-1 behaviour for every batch size, which is what an engine
    comparison needs; otherwise batch-size noise would swamp the precision
    differences being measured.
    """

    def __init__(self, device: str = "cuda:0", per_item_max: bool = True):
        super().__init__()
        from whisqa._models.whisper_wrapper import mel_filters

        self.per_item_max = per_item_max
        self.register_buffer("window", torch.hann_window(400).to(device))
        self.register_buffer("filters", mel_filters(torch.device(device), N_MELS).float())

    @torch.no_grad()
    def forward(self, audio: Tensor) -> Tensor:
        audio = pad_or_trim(audio)
        stft = torch.stft(audio, 400, 160, window=self.window, return_complex=True)
        magnitudes = stft[..., :-1].abs() ** 2
        mel_spec = self.filters @ magnitudes
        log_spec = torch.clamp(mel_spec, min=1e-10).log10()
        if self.per_item_max and log_spec.dim() == 3:
            m = log_spec.amax(dim=(-2, -1), keepdim=True)
        else:
            m = log_spec.max()
        log_spec = torch.maximum(log_spec, m - 8.0)
        return (log_spec + 4.0) / 4.0


def pad_or_trim(x: Tensor, length: int = N_SAMPLES) -> Tensor:
    if x.shape[-1] > length:
        x = x[..., :length]
    if x.shape[-1] < length:
        x = torch.nn.functional.pad(x, (0, length - x.shape[-1]))
    return x


class EncoderStack13(nn.Module):
    """
    mel (B, 80, 3000) -> stacked hidden states (B, 1500, 768, 13).

    This is exactly what ``WhisperWrapper_encoder(layer=-1)`` returns and is
    the honest export target: any engine that cannot produce all 13 states
    cannot serve this model without retraining the head.
    """

    def __init__(self, hf_encoder: nn.Module):
        super().__init__()
        self.model = hf_encoder

    def forward(self, mel: Tensor) -> Tensor:
        out = self.model(input_features=mel, return_dict=True, output_hidden_states=True)
        return torch.stack(list(out.hidden_states), dim=-1)


class EncoderFused(nn.Module):
    """
    mel (B, 80, 3000) -> already-weighted features (B, 1500, 768).

    ``softmax(layer_weights)`` is frozen at inference time, so it can be
    folded into the exported graph as a constant. This avoids materialising
    the 13-way stack (60 MB per item in fp32) entirely. The cost is that the
    exported engine is tied to one checkpoint's layer weights.
    """

    def __init__(self, hf_encoder: nn.Module, weights: Tensor):
        super().__init__()
        self.model = hf_encoder
        self.register_buffer("w", weights.detach().clone())

    def forward(self, mel: Tensor) -> Tensor:
        out = self.model(input_features=mel, return_dict=True, output_hidden_states=True)
        acc = out.hidden_states[0] * self.w[0]
        for i in range(1, N_HIDDEN_STATES):
            acc = acc + out.hidden_states[i] * self.w[i]
        return acc


class Head(nn.Module):
    """(B, 1500, 768) -> score. The trainable part of WhiSQA."""

    def __init__(self, whisqa_model: nn.Module):
        super().__init__()
        self.norm_input = whisqa_model.norm_input
        self.transformer = whisqa_model.transformer
        self.multi = hasattr(whisqa_model, "attenPool1")
        if self.multi:
            self.pools = nn.ModuleList(
                [getattr(whisqa_model, f"attenPool{i}") for i in range(1, 6)]
            )
        else:
            self.pools = nn.ModuleList([whisqa_model.attenPool])

    def forward(self, feats: Tensor) -> Tensor:
        feats = self.norm_input(feats.permute(0, 2, 1)).permute(0, 2, 1)
        out = self.transformer(feats)
        scores = [torch.sigmoid(p(out)) for p in self.pools]
        if self.multi:
            return torch.stack(scores, dim=1).squeeze(-1)
        return scores[0]


class Pipeline:
    """
    Front-end + (engine-supplied) encoder + head, as one callable.

    *encoder* is any callable mel -> features. If it returns a rank-4 tensor
    the layer-weight contraction is applied here; if it returns rank-3 the
    contraction is assumed to be folded into the engine.
    """

    def __init__(
        self,
        frontend: Frontend,
        encoder: Callable[[Tensor], Tensor],
        head: Head,
        layer_weights: Tensor,
        enc_dtype: torch.dtype = torch.float32,
    ):
        self.frontend = frontend
        self.encoder = encoder
        self.head = head
        self.w = layer_weights
        self.enc_dtype = enc_dtype

    @torch.no_grad()
    def __call__(self, wav: Tensor) -> Tensor:
        mel = self.frontend(wav)
        feats = self.encoder(mel.to(self.enc_dtype))
        feats = feats.float()
        if feats.dim() == 4:
            feats = feats @ self.w
        return self.head(feats)


def build_parts(model_type: str = "single", device: str = "cuda:0"):
    """Return (whisqa_model, frontend, hf_encoder, head, layer_weights)."""
    model = load_whisqa(model_type, device)
    frontend = Frontend(device).to(device)
    hf_encoder = model.feat_extract.model
    head = Head(model).to(device).eval()
    w = torch.softmax(model.layer_weights.detach(), dim=0).to(device)
    return model, frontend, hf_encoder, head, w


# --------------------------------------------------------------------------
# data
# --------------------------------------------------------------------------
def load_audio_batch(n: int, device: str = "cuda:0", seed: int = 0) -> Tensor:
    """
    Return (n, 480000) fp32 of real speech, padded/trimmed to 30 s.

    Real audio matters here: MOS predictions on silence are degenerate and
    would hide precision problems.
    """
    files = sorted(AUDIO_DIR.glob("*.wav"))
    if not files:
        raise FileNotFoundError(f"no wavs under {AUDIO_DIR}")
    rng = np.random.default_rng(seed)
    picked = [files[i] for i in rng.choice(len(files), size=n, replace=n > len(files))]
    out = []
    for p in picked:
        data, sr = sf.read(p, dtype="float32", always_2d=True)
        assert sr == 16000, f"{p} is {sr} Hz"
        out.append(torch.from_numpy(data[:, 0]))
    wav = torch.stack([pad_or_trim(x) for x in out])
    return wav.to(device)


# --------------------------------------------------------------------------
# timing
# --------------------------------------------------------------------------
# --------------------------------------------------------------------------
# GPU contention guard
#
# This box is shared: other processes were observed running their own CUDA
# benchmarks on cuda:0 mid-run. A latency number taken while another job is
# resident is worthless, so every measurement records the foreign compute
# PIDs seen on the device, and the runner can block until the GPU is quiet.
# --------------------------------------------------------------------------
def _gpu_uuid(device: str) -> str:
    idx = int(device.split(":")[1]) if ":" in device else 0
    out = os.popen("nvidia-smi --query-gpu=index,uuid --format=csv,noheader").read()
    for line in out.strip().splitlines():
        i, u = [x.strip() for x in line.split(",")]
        if int(i) == idx:
            return u
    return ""


def foreign_procs(device: str) -> list[int]:
    """PIDs other than this one holding CUDA contexts on *device*."""
    uuid = _gpu_uuid(device)
    me = os.getpid()
    out = os.popen(
        "nvidia-smi --query-compute-apps=pid,gpu_uuid,used_memory --format=csv,noheader"
    ).read()
    pids = []
    for line in out.strip().splitlines():
        parts = [x.strip() for x in line.split(",")]
        if len(parts) < 3:
            continue
        pid, gu, mem = int(parts[0]), parts[1], parts[2]
        if gu != uuid or pid == me:
            continue
        # graphical clients (compositor, browser) sit at a few tens of MB and
        # do not perturb a compute benchmark; real jobs are much larger
        if int(mem.split()[0]) < 200:
            continue
        pids.append(pid)
    return pids


def wait_for_quiet_gpu(device: str, timeout_s: float = 1800, poll_s: float = 15) -> list[int]:
    """Block until no foreign compute process is on *device*. Returns leftovers."""
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        p = foreign_procs(device)
        if not p:
            return []
        print(f"  [contention] waiting for {p} to leave {device} "
              f"({time.time() - t0:.0f}s)", flush=True)
        time.sleep(poll_s)
    return foreign_procs(device)


@dataclass
class BenchResult:
    engine: str
    device: str
    gpu: str
    batch: int
    precision: str
    ok: bool = True
    error: str = ""
    latency_ms_mean: float = 0.0
    latency_ms_median: float = 0.0
    latency_ms_min: float = 0.0
    latency_ms_p90: float = 0.0
    latency_ms_std: float = 0.0
    items_per_s: float = 0.0
    items_per_s_best: float = 0.0
    build_s: float = 0.0
    peak_mem_mb: float = 0.0
    notes: str = ""
    extra: dict = field(default_factory=dict)


def timeit(
    fn: Callable[[], object],
    *,
    warmup: int = 5,
    iters: int = 20,
    device: str = "cuda:0",
) -> tuple[float, float, float, float, float]:
    """
    Return (mean, median, min, p90, std) wall-clock ms with explicit sync.

    The minimum matters on this box: it is shared with other GPU jobs, and the
    fastest observed iteration is the least-contaminated estimate of what the
    engine does on a quiet device. Mean and min are both reported so any gap
    between them is visible rather than hidden.
    """
    dev = torch.device(device)
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize(dev)
    samples = []
    for _ in range(iters):
        torch.cuda.synchronize(dev)
        t0 = time.perf_counter()
        fn()
        torch.cuda.synchronize(dev)
        samples.append((time.perf_counter() - t0) * 1e3)
    samples.sort()
    p90 = samples[min(len(samples) - 1, int(0.9 * len(samples)))]
    return (
        statistics.fmean(samples),
        statistics.median(samples),
        samples[0],
        p90,
        statistics.pstdev(samples) if len(samples) > 1 else 0.0,
    )


def bench(
    name: str,
    fn: Callable[[], object],
    *,
    batch: int,
    precision: str,
    device: str = "cuda:0",
    warmup: int = 5,
    iters: int = 20,
    build_s: float = 0.0,
    notes: str = "",
    extra: dict | None = None,
) -> BenchResult:
    dev = torch.device(device)
    quiet_wait = float(os.environ.get("WHISQA_WAIT_QUIET_GPU", "600"))
    if quiet_wait > 0:
        wait_for_quiet_gpu(device, timeout_s=quiet_wait)
    torch.cuda.reset_peak_memory_stats(dev)
    before = foreign_procs(device)
    mean, med, mn, p90, std = timeit(fn, warmup=warmup, iters=iters, device=device)
    contended = sorted(set(before) | set(foreign_procs(device)))
    peak = torch.cuda.max_memory_allocated(dev) / 1024**2
    extra = dict(extra or {})
    if contended:
        extra["contended_by_pids"] = contended
        notes = (notes + " CONTENDED").strip()
    return BenchResult(
        engine=name,
        device=device,
        gpu=torch.cuda.get_device_name(dev),
        batch=batch,
        precision=precision,
        latency_ms_mean=round(mean, 3),
        latency_ms_median=round(med, 3),
        latency_ms_min=round(mn, 3),
        latency_ms_p90=round(p90, 3),
        latency_ms_std=round(std, 3),
        items_per_s=round(batch / (mean / 1e3), 3),
        items_per_s_best=round(batch / (mn / 1e3), 3),
        build_s=round(build_s, 2),
        peak_mem_mb=round(peak, 1),
        notes=notes,
        extra=extra,
    )


def failed(name: str, device: str, batch: int, precision: str, err: str) -> BenchResult:
    try:
        gpu = torch.cuda.get_device_name(torch.device(device))
    except Exception:
        gpu = "?"
    return BenchResult(
        engine=name, device=device, gpu=gpu, batch=batch,
        precision=precision, ok=False, error=err.strip()[:2000],
    )


# --------------------------------------------------------------------------
# accuracy
# --------------------------------------------------------------------------
def accuracy_vs_baseline(pred: np.ndarray, ref: np.ndarray) -> dict:
    """Deviation stats of *pred* MOS scores against the fp32 eager *ref*."""
    pred = np.asarray(pred, dtype=np.float64).ravel()
    ref = np.asarray(ref, dtype=np.float64).ravel()
    d = pred - ref
    out = {
        "n": int(pred.size),
        "max_abs_dev": float(np.max(np.abs(d))),
        "mean_abs_dev": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d**2))),
        "bias": float(np.mean(d)),
    }
    if pred.size > 2 and np.std(pred) > 1e-12 and np.std(ref) > 1e-12:
        out["pearson"] = float(np.corrcoef(pred, ref)[0, 1])
        pr, rr = _rank(pred), _rank(ref)
        out["spearman"] = float(np.corrcoef(pr, rr)[0, 1])
    else:
        out["pearson"] = float("nan")
        out["spearman"] = float("nan")
    return out


def _rank(a: np.ndarray) -> np.ndarray:
    order = np.argsort(a)
    r = np.empty_like(order, dtype=np.float64)
    r[order] = np.arange(a.size, dtype=np.float64)
    return r


def score_files(pipe: Callable[[Tensor], Tensor], wav: Tensor, batch: int = 4) -> np.ndarray:
    """Run *pipe* over *wav* in chunks of *batch* and return MOS (x5) scores."""
    out = []
    for i in range(0, wav.shape[0], batch):
        chunk = wav[i : i + batch]
        if chunk.shape[0] < batch:  # keep static shapes: pad the batch, drop the tail
            pad = batch - chunk.shape[0]
            chunk = torch.cat([chunk, chunk[-1:].expand(pad, -1)], dim=0)
            res = pipe(chunk)[: batch - pad]
        else:
            res = pipe(chunk)
        out.append(res.detach().float().cpu().numpy().reshape(chunk.shape[0], -1)[: res.shape[0]])
    return np.concatenate(out, axis=0)[: wav.shape[0], 0] * 5.0


# --------------------------------------------------------------------------
# results io
# --------------------------------------------------------------------------
def save_results(tag: str, results: Sequence[BenchResult], acc: dict | None = None) -> Path:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    path = RES_DIR / f"{tag}.json"
    payload = {
        "tag": tag,
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "results": [asdict(r) for r in results],
        "accuracy": acc or {},
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def print_table(results: Iterable[BenchResult]) -> None:
    rows = list(results)
    if not rows:
        return
    hdr = (f"{'engine':<38}{'gpu':<12}{'bs':>3}{'prec':>9}{'lat_ms':>9}{'min_ms':>9}"
           f"{'it/s':>8}{'best':>8}{'MB':>7}  flags")
    print(hdr)
    print("-" * len(hdr))
    for r in rows:
        gpu = r.gpu.replace("NVIDIA GeForce ", "").replace("RTX ", "")
        if not r.ok:
            print(f"{r.engine:<38}{gpu:<12}{r.batch:>3}{r.precision:>9}{'FAILED':>9}  "
                  f"{r.error.splitlines()[0][:70] if r.error else ''}")
            continue
        flag = "CONTENDED" if "contended_by_pids" in r.extra else ""
        print(
            f"{r.engine:<38}{gpu:<12}{r.batch:>3}{r.precision:>9}"
            f"{r.latency_ms_mean:>9.2f}{r.latency_ms_min:>9.2f}"
            f"{r.items_per_s:>8.1f}{r.items_per_s_best:>8.1f}{r.peak_mem_mb:>7.0f}  {flag}"
        )


@contextlib.contextmanager
def cuda_device(device: str):
    prev = torch.cuda.current_device()
    torch.cuda.set_device(torch.device(device))
    try:
        yield
    finally:
        torch.cuda.set_device(prev)
