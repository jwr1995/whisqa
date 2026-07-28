"""
Where does the time actually go?

Any encoder-only speedup is bounded by the encoder's share of the pipeline
(Amdahl). This measures the three stages separately -- mel front-end, Whisper
encoder, WhiSQA head -- plus the file-read cost, so the ceiling for every
engine in this study is explicit.

    python experiments/engines/breakdown.py --device cuda:0
"""
from __future__ import annotations

import argparse
import json
import time

import soundfile as sf
import torch

from common import (
    AUDIO_DIR,
    EncoderFused,
    EncoderStack13,
    Head,
    RES_DIR,
    build_parts,
    load_audio_batch,
    timeit,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--iters", type=int, default=30)
    args = ap.parse_args()

    device = args.device
    torch.cuda.set_device(torch.device(device))
    _, frontend, hf_enc, head, w = build_parts("single", device)

    import copy

    enc32 = EncoderStack13(hf_enc).eval()
    enc16 = EncoderStack13(copy.deepcopy(hf_enc).half().eval()).eval()
    fused16 = EncoderFused(copy.deepcopy(hf_enc).half().eval(), w.half()).eval()

    out = {"gpu": torch.cuda.get_device_name(device), "stages": {}}

    for b in [int(x) for x in args.batches.split(",")]:
        wav = load_audio_batch(b, device, seed=0)
        with torch.no_grad():
            mel32 = frontend(wav)
            mel16 = mel32.half()
            feats32 = enc32(mel32) @ w
            feats16 = (enc16(mel16).float() @ w)

        def t(fn):
            with torch.no_grad():
                return timeit(fn, iters=args.iters, device=device)[2]  # min ms

        row = {
            "frontend_mel": t(lambda: frontend(wav)),
            "encoder_fp32_stack13": t(lambda: enc32(mel32)),
            "encoder_fp16_stack13": t(lambda: enc16(mel16)),
            "encoder_fp16_fused": t(lambda: fused16(mel16)),
            "layer_weight_contract": t(lambda: enc32(mel32) @ w) - t(lambda: enc32(mel32)),
            "head": t(lambda: head(feats32)),
            "head_on_fp16_feats": t(lambda: head(feats16)),
        }
        row["total_fp32"] = row["frontend_mel"] + row["encoder_fp32_stack13"] + row["head"]
        row["total_fp16_fused"] = row["frontend_mel"] + row["encoder_fp16_fused"] + row["head"]
        row["encoder_share_fp32"] = row["encoder_fp32_stack13"] / row["total_fp32"]
        row["encoder_share_fp16"] = row["encoder_fp16_fused"] / row["total_fp16_fused"]
        out["stages"][b] = row

        print(f"\nbatch {b}  (min ms over {args.iters} iters)")
        for k, v in row.items():
            if k.startswith("encoder_share"):
                print(f"  {k:<26} {v * 100:.1f}%")
            else:
                print(f"  {k:<26} {v:8.3f} ms")
        amdahl = 1.0 / (1.0 - row["encoder_share_fp16"])
        print(f"  --> ceiling if the fp16 encoder became FREE: {amdahl:.2f}x "
              f"over the fp16 pipeline")

    # host-side file reading, for context on real annotation workloads
    files = sorted(AUDIO_DIR.glob("*.wav"))[:64]
    t0 = time.perf_counter()
    for p in files:
        sf.read(p, dtype="float32", always_2d=True)
    out["file_read_ms_per_file"] = (time.perf_counter() - t0) / len(files) * 1e3
    print(f"\nsoundfile read: {out['file_read_ms_per_file']:.2f} ms/file "
          f"(warm cache, {len(files)} files)")

    RES_DIR.mkdir(parents=True, exist_ok=True)
    p = RES_DIR / f"breakdown_{device.replace(':', '')}.json"
    p.write_text(json.dumps(out, indent=2))
    print("wrote", p)


if __name__ == "__main__":
    main()
