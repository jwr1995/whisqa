"""
Diagnose the ONNX Runtime accuracy failure seen in bench_onnx.py.

With --providers trt, bench_onnx measured 168 it/s but scores *uncorrelated*
with the eager fp32 baseline (Pearson -0.05, max deviation 1.20 MOS) -- while
the mean deviation was near zero, which is the signature of right values in
the wrong order rather than wrong values.

It is the harness, not the engine. ORT does not execute on PyTorch's stream.
``OrtEncoder`` copied the mel into the bound input buffer on the torch stream
and then called ``run_with_iobinding``; ORT read the buffer on its own stream
before that copy landed, so every result was one call stale. Feeding the same
input on every iteration hides this completely, which is why the first
version of this script found nothing.

This script alternates two *different* batches and asks whether the output
tracks the current input or the previous one, under four synchronisation
strategies plus a no-IOBinding control. Only a barrier placed *between* the
copy and the run fixes it: post-run synchronisation of either kind is too
late, because the damage is on the input side.

    python diag_trtep_sync.py --device cuda:0
"""
from __future__ import annotations

import argparse

import numpy as np
import torch

from common import ART_DIR, EncoderStack13, Pipeline, build_parts, load_audio_batch
from bench_onnx import OrtEncoder


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batch", type=int, default=8)
    args = ap.parse_args()

    device = args.device
    did = int(device.split(":")[1])
    torch.cuda.set_device(torch.device(device))

    _, frontend, hf_enc, head, w = build_parts("single", device)
    base = Pipeline(frontend, EncoderStack13(hf_enc).eval(), head, w)
    wav = load_audio_batch(args.batch, device, seed=1)
    with torch.no_grad():
        ref = base(wav).float().cpu().numpy().ravel() * 5.0

    cache = ART_DIR / "trt_ep_cache"
    cache.mkdir(parents=True, exist_ok=True)
    provs = ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]
    popts = [{"device_id": did, "trt_engine_cache_enable": True,
              "trt_engine_cache_path": str(cache), "trt_fp16_enable": True,
              "trt_builder_optimization_level": 3}, {"device_id": did}, {}]

    path = ART_DIR / f"enc_fused_fp32_b{args.batch}.onnx"
    enc = OrtEncoder(path, provs, did, args.batch, torch.float32, "fused", popts)
    print("providers:", enc.applied)
    pipe = Pipeline(frontend, enc, head, w, enc_dtype=torch.float32)

    # A second, *different* batch. Feeding the same input every iteration
    # would hide a one-call lag entirely, which is what the first version of
    # this script did.
    wav2 = load_audio_batch(args.batch, device, seed=7)
    with torch.no_grad():
        ref2 = base(wav2).float().cpu().numpy().ravel() * 5.0

    def run(x: torch.Tensor, mode: str) -> np.ndarray:
        with torch.no_grad():
            mel = frontend(x)
            enc.inp.copy_(mel)
            if mode == "pre_sync":
                # the copy is queued on the torch stream; ORT runs on its own
                # stream and will otherwise read the *previous* contents
                torch.cuda.synchronize(device)
            enc.sess.run_with_iobinding(enc.binding)
            if mode == "ort_sync":
                enc.binding.synchronize_outputs()
            elif mode == "torch_sync":
                torch.cuda.synchronize(device)
            feats = enc.outs[0].clone().float()
            return head(feats).float().cpu().numpy().ravel() * 5.0

    for mode in ("none", "ort_sync", "torch_sync", "pre_sync"):
        # alternate A, B, A, B: does the output track the current input?
        outs = [run(w, mode) for w in (wav, wav2, wav, wav2)]
        d_cur = max(float(np.max(np.abs(outs[i] - (ref if i % 2 == 0 else ref2))))
                    for i in range(4))
        d_lag = max(float(np.max(np.abs(outs[i] - (ref2 if i % 2 == 0 else ref))))
                    for i in range(1, 4))
        verdict = ("tracks CURRENT input" if d_cur < 1e-2
                   else "LAGS by one call" if d_lag < 1e-2 else "neither")
        print(f"sync={mode:<11} max|dev vs current input| = {d_cur:.4e}   "
              f"max|dev vs previous input| = {d_lag:.4e}   -> {verdict}")

    # Same session, same engine, but plain run() with host numpy instead of
    # IOBinding on external device pointers. This separates "the TRT EP is
    # wrong" from "the TRT EP + external-pointer IOBinding is wrong".
    def run_plain(x: torch.Tensor) -> np.ndarray:
        with torch.no_grad():
            mel = frontend(x).float().cpu().numpy()
            o = enc.sess.run(enc.out_names, {enc.in_name: mel})[0]
            feats = torch.from_numpy(o).to(device).float()
            return head(feats).float().cpu().numpy().ravel() * 5.0

    outs = [run_plain(w) for w in (wav, wav2, wav, wav2)]
    d_cur = max(float(np.max(np.abs(outs[i] - (ref if i % 2 == 0 else ref2))))
                for i in range(4))
    d_lag = max(float(np.max(np.abs(outs[i] - (ref2 if i % 2 == 0 else ref))))
                for i in range(1, 4))
    verdict = ("tracks CURRENT input" if d_cur < 1e-2
               else "LAGS by one call" if d_lag < 1e-2 else "neither")
    print(f"plain run() (no IOBinding)  max|dev vs current| = {d_cur:.4e}   "
          f"max|dev vs previous| = {d_lag:.4e}   -> {verdict}")


if __name__ == "__main__":
    main()
