"""
Dataset and collation for batched WhiSQA inference.

Design notes
------------
Shapes are completely static. ``pad_or_trim`` forces every input to exactly
480,000 samples (30 s at 16 kHz -> 1500 encoder frames), and
``PositionalEncoding`` registers a fixed ``(1, 1500, 256)`` buffer. So a 3 s
clip costs exactly what a 30 s clip costs, length bucketing buys nothing, and
every batch has an identical shape.

All decoding, resampling and padding happens in DataLoader workers. The STFT
deliberately stays on the GPU inside the model so that batched results are
bit-comparable with the batch-1 baseline.
"""
import os
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Optional, Sequence, Tuple, Union

import soundfile as sf
import torch
import torchaudio
from torch.utils.data import Dataset

from whisqa._models.whisper_wrapper import N_SAMPLES, SAMPLE_RATE, pad_or_trim

# Single source of truth for file discovery, shared with whisqa.predict_dir so
# that the per-file and batched paths always scan the same set of files.
AUDIO_EXTENSIONS = {".wav", ".flac", ".ogg", ".aiff", ".aif", ".au", ".w64"}

__all__ = [
    "AudioFileDataset",
    "WindowIndex",
    "collate_waveforms",
    "build_window_index",
    "find_audio_files",
    "AUDIO_EXTENSIONS",
]


# --------------------------------------------------------------------------- #
# Work-item index                                                             #
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class WindowIndex:
    """One unit of work: a whole file, or one 30 s window of a long file.

    ``start`` and ``frames`` are in samples at the file's own sample rate.
    ``window`` is -1 for whole-file (``chunk_mode='first'``) items.
    """

    path: str
    key: str
    start: int = 0
    frames: int = -1
    window: int = -1
    n_windows: int = 1

    @property
    def record_key(self) -> str:
        return self.key if self.window < 0 else f"{self.key}#{self.window}"


def find_audio_files(directory: Union[str, Path], recursive: bool = True) -> List[Path]:
    """Sorted list of audio files under *directory*."""
    directory = Path(directory)
    pattern = "**/*" if recursive else "*"
    return sorted(
        p
        for p in directory.glob(pattern)
        if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS
    )


def build_window_index(
    paths: Sequence[Union[str, Path]],
    root: Optional[Union[str, Path]] = None,
    chunk_mode: str = "first",
    warn_truncation: bool = True,
) -> List[WindowIndex]:
    """Expand *paths* into work items.

    ``chunk_mode='first'`` yields one item per file, scoring only the first
    30 s (back-compatible behaviour) but warning when a file is longer.
    ``chunk_mode='windows'`` yields one item per non-overlapping 30 s window so
    that long files are scored in full.

    Uses header-only ``sf.info`` — no audio is decoded here.
    """
    if chunk_mode not in ("first", "windows"):
        raise ValueError(
            f"chunk_mode must be 'first' or 'windows', got {chunk_mode!r}."
        )

    root = Path(root) if root is not None else None
    items: List[WindowIndex] = []
    truncated = 0

    for p in paths:
        p = Path(p)
        key = str(p.relative_to(root)) if root is not None else str(p)
        try:
            info = sf.info(str(p))
        except Exception as exc:  # unreadable / not audio
            warnings.warn(f"Skipping {p}: {exc}", UserWarning, stacklevel=2)
            continue

        # 30 s at the file's own rate
        win = int(round(30.0 * info.samplerate))
        total = info.frames

        if chunk_mode == "first":
            if total > win:
                truncated += 1
            items.append(WindowIndex(str(p), key, 0, min(total, win), -1, 1))
        else:
            n = max(1, -(-total // win))  # ceil
            for w in range(n):
                start = w * win
                items.append(
                    WindowIndex(str(p), key, start, min(win, total - start), w, n)
                )

    if truncated and warn_truncation:
        warnings.warn(
            f"{truncated} file(s) are longer than 30 s and were truncated to their "
            f"first 30 s (chunk_mode='first'). Pass chunk_mode='windows' to score "
            f"the whole file in 30 s windows.",
            UserWarning,
            stacklevel=2,
        )
    return items


# --------------------------------------------------------------------------- #
# Dataset                                                                     #
# --------------------------------------------------------------------------- #

class AudioFileDataset(Dataset):
    """Decode -> mono -> resample to 16 kHz -> pad/trim to exactly 480,000 samples.

    Returns ``(waveform, index_position, ok_flag)``. Failures return a zero
    waveform with ``ok=False`` rather than raising, so one corrupt file cannot
    kill an overnight run; the caller drops those records.

    Resamplers are cached per source rate and built lazily *inside* the worker
    process, so each worker keeps its own small cache and nothing large is
    pickled across the fork.
    """

    def __init__(
        self,
        items: Sequence[WindowIndex],
        target_rate: int = SAMPLE_RATE,
        n_samples: int = N_SAMPLES,
    ):
        self.items = list(items)
        self.target_rate = target_rate
        self.n_samples = n_samples
        self._resamplers = {}

    def __len__(self) -> int:
        return len(self.items)

    def _resampler(self, src_rate: int) -> torchaudio.transforms.Resample:
        r = self._resamplers.get(src_rate)
        if r is None:
            r = torchaudio.transforms.Resample(src_rate, self.target_rate)
            self._resamplers[src_rate] = r
        return r

    def __getitem__(self, i: int) -> Tuple[torch.Tensor, int, bool]:
        item = self.items[i]
        try:
            frames = item.frames if item.frames >= 0 else -1
            data, sr = sf.read(
                item.path,
                dtype="float32",
                always_2d=True,
                start=item.start,
                frames=frames,
            )
            wav = torch.from_numpy(data.T)          # (channels, samples)
            if wav.shape[0] > 1:                    # downmix to mono
                wav = wav.mean(dim=0, keepdim=True)
            wav = wav[0]                            # (samples,)

            if sr != self.target_rate:
                wav = self._resampler(sr)(wav)

            wav = pad_or_trim(wav, length=self.n_samples)
            return wav, i, True
        except Exception:
            return torch.zeros(self.n_samples, dtype=torch.float32), i, False


def collate_waveforms(
    batch: Iterable[Tuple[torch.Tensor, int, bool]]
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Stack fixed-length waveforms into ``(B, 480000)``.

    Every element is already exactly ``n_samples`` long, so this is a plain
    stack — no padding logic, no sorting, no bucketing.
    """
    batch = list(batch)
    waves = torch.stack([b[0] for b in batch])
    idx = torch.tensor([b[1] for b in batch], dtype=torch.long)
    ok = torch.tensor([b[2] for b in batch], dtype=torch.bool)
    return waves, idx, ok


def make_loader(
    items: Sequence[WindowIndex],
    batch_size: int = 16,
    workers: Optional[int] = None,
    pin_memory: bool = True,
):
    """DataLoader tuned for this workload (no shuffling — order is preserved)."""
    from torch.utils.data import DataLoader

    if workers is None:
        workers = min(8, (os.cpu_count() or 4))
    workers = max(0, min(workers, max(1, len(items))))

    kwargs = dict(
        batch_size=batch_size,
        shuffle=False,
        num_workers=workers,
        collate_fn=collate_waveforms,
        pin_memory=pin_memory,
        drop_last=False,
    )
    if workers > 0:
        kwargs.update(persistent_workers=True, prefetch_factor=4)

    return DataLoader(AudioFileDataset(items), **kwargs)
