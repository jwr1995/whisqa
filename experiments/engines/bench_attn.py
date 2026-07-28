"""
Attention-backend sweep for the Whisper encoder.

The encoder does 12 layers of full self-attention over 1500 frames with 12
heads of dim 64 and no mask, which is the case SDPA's flash/mem-efficient
kernels are built for. This measures what the attention implementation alone
is worth, separately from any compiler.

Covers:
  * HF attn_implementation: eager / sdpa / flash_attention_2 (if installed)
  * torch SDPA backend forcing: math / efficient / flash / cudnn

Note on BetterTransformer: ``optimum.bettertransformer`` is deprecated and
refuses to run on modern transformers -- its fastpath *was* SDPA, which
transformers now uses natively. It is therefore covered by the "sdpa" row and
is not a separate option.

    python experiments/engines/bench_attn.py --device cuda:0
"""
from __future__ import annotations

import argparse
import copy
import traceback

import torch

from common import (
    EncoderStack13,
    Pipeline,
    accuracy_vs_baseline,
    bench,
    build_parts,
    failed,
    load_audio_batch,
    print_table,
    save_results,
    score_files,
)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", default="1,4")
    ap.add_argument("--dtype", default="fp16", choices=["fp16", "fp32"])
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--acc-files", type=int, default=32)
    args = ap.parse_args()

    from torch.nn.attention import SDPBackend, sdpa_kernel
    from transformers import WhisperModel

    device = args.device
    torch.cuda.set_device(torch.device(device))
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    cap = torch.cuda.get_device_capability(torch.device(device))
    print(f"{torch.cuda.get_device_name(device)} sm_{cap[0]}{cap[1]}")

    _, frontend, hf_enc, head, w = build_parts("single", device)
    base = Pipeline(frontend, EncoderStack13(hf_enc).eval(), head, w)
    acc_wav = load_audio_batch(args.acc_files, device, seed=1)
    ref = score_files(base, acc_wav, batch=4)

    results, accs = [], {}

    def run(label, enc_mod, b, ctx=None):
        pipe = Pipeline(frontend, enc_mod, head, w, enc_dtype=dtype)
        wav = load_audio_batch(b, device, seed=0)

        def call():
            if ctx is None:
                return pipe(wav)
            with ctx():
                return pipe(wav)

        try:
            call()
            torch.cuda.synchronize(device)
            r = bench(label, call, batch=b, precision=args.dtype, device=device,
                      iters=args.iters)
            results.append(r)
            print(f"  {label} bs={b}: {r.latency_ms_mean:.2f} ms")
            if label not in accs:
                accs[label] = accuracy_vs_baseline(score_files(pipe, acc_wav, batch=b), ref)
        except Exception as e:
            traceback.print_exc()
            results.append(failed(label, device, b, args.dtype, str(e)))

    # --- HF attn_implementation ---
    for impl in ["eager", "sdpa", "flash_attention_2"]:
        try:
            m = WhisperModel.from_pretrained(
                "openai/whisper-small", attn_implementation=impl, dtype=dtype
            ).encoder.to(device).eval()
        except Exception as e:
            for b in [int(x) for x in args.batches.split(",")]:
                results.append(failed(f"attn-{impl}", device, b, args.dtype, str(e)))
            print(f"attn_implementation={impl}: unavailable -- {str(e)[:200]}")
            continue
        enc = EncoderStack13(m).eval()
        for b in [int(x) for x in args.batches.split(",")]:
            run(f"attn-{impl}", enc, b)
        del m, enc
        torch.cuda.empty_cache()

    # --- forced SDPA backends on the default (sdpa) encoder ---
    m = copy.deepcopy(hf_enc).to(dtype).eval()
    enc = EncoderStack13(m).eval()
    backends = {
        "sdpa-math": SDPBackend.MATH,
        "sdpa-mem-efficient": SDPBackend.EFFICIENT_ATTENTION,
        "sdpa-flash": SDPBackend.FLASH_ATTENTION,
    }
    if hasattr(SDPBackend, "CUDNN_ATTENTION"):
        backends["sdpa-cudnn"] = SDPBackend.CUDNN_ATTENTION
    for label, backend in backends.items():
        for b in [int(x) for x in args.batches.split(",")]:
            run(label, enc, b, ctx=lambda backend=backend: sdpa_kernel(backend))

    print()
    print_table(results)
    for k, v in accs.items():
        print(f"{k:<32} {v}")
    print("wrote", save_results(f"attn_{device.replace(':', '')}_{args.dtype}", results, accs))


if __name__ == "__main__":
    main()
