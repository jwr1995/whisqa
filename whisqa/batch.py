"""
Batched WhiSQA inference.

This is *not* a generative model: a frozen Whisper-small encoder produces 13
hidden states, a learned weighted sum collapses them, and a small transformer
head emits a MOS score. There is no decoder, no KV cache and no token loop, so
generation-oriented machinery (vLLM, continuous batching) does not apply.
Throughput comes from plain fixed-shape batching.
"""
from typing import Iterator, List, Optional, Sequence, Union

import torch

__all__ = ["score_waveforms", "DIMENSIONS"]

DIMENSIONS = ["mos", "noisiness", "coloration", "discontinuity", "loudness"]


@torch.inference_mode()
def score_waveforms(model: torch.nn.Module, batch: torch.Tensor) -> torch.Tensor:
    """Score a ``(B, 480000)`` waveform batch.

    Returns a CPU float32 tensor: ``(B,)`` for the single-head model, ``(B, 5)``
    for the multi-head model, on the 1-5 MOS scale.

    Exactly one device->host transfer per batch. Doing ``.item()`` per row
    instead would force a synchronisation per item and serialise the pipeline.
    """
    device = next(model.parameters()).device
    if batch.device != device:
        batch = batch.to(device, non_blocking=True)

    out = model(batch)                      # (B,1) single | (B,5,1) multi
    out = out.squeeze(-1).float() * 5.0     # (B,) | (B,5)
    return out.cpu()


def _rows_to_dicts(scores: torch.Tensor, is_multi: bool) -> List[dict]:
    if is_multi:
        return [
            {dim: round(float(v), 4) for dim, v in zip(DIMENSIONS, row)}
            for row in scores.tolist()
        ]
    return [{"mos": round(float(v), 4)} for v in scores.flatten().tolist()]
