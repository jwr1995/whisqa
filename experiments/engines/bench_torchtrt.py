"""
torch-tensorrt (Torch-TRT dynamo backend): compile the encoder straight from
PyTorch to a TensorRT engine, no ONNX round trip.

Run this with the SEPARATE venv .venv-torchtrt -- torch-tensorrt pins its own
TensorRT version (10.12) which conflicts with the one ONNX Runtime 1.22's TRT
EP wants (10.9), so the two cannot share an environment:

    ./.venv-torchtrt/bin/python experiments/engines/bench_torchtrt.py --device cuda:0

The interesting question here is the 13-output requirement: Torch-TRT decides
per-subgraph what it can convert, so a graph with 13 live outputs may end up
partitioned differently from the single-output fused version. Both are run.
"""
from __future__ import annotations

import argparse
import time
import traceback

import torch

from common import (
    EncoderFused,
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
    ap.add_argument("--variants", default="fused,stack13")
    ap.add_argument("--precisions", default="fp16,fp32")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--acc-files", type=int, default=32)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import copy

    import torch_tensorrt

    device = args.device
    torch.cuda.set_device(torch.device(device))
    cap = torch.cuda.get_device_capability(torch.device(device))
    print(f"torch-tensorrt {torch_tensorrt.__version__} on "
          f"{torch.cuda.get_device_name(device)} sm_{cap[0]}{cap[1]}")

    _, frontend, hf_enc, head, w = build_parts("single", device)
    base = Pipeline(frontend, EncoderStack13(hf_enc).eval(), head, w)
    acc_wav = load_audio_batch(args.acc_files, device, seed=1)
    ref = score_files(base, acc_wav, batch=4)

    results, accs = [], {}
    dt_map = {"fp16": torch.float16, "fp32": torch.float32, "bf16": torch.bfloat16}

    for prec in args.precisions.split(","):
        dt = dt_map[prec]
        for variant in args.variants.split(","):
            for b in [int(x) for x in args.batches.split(",")]:
                label = f"torchtrt-{variant}-{prec}"
                try:
                    m = copy.deepcopy(hf_enc).to(dt).eval()
                    mod = (EncoderFused(m, w.to(dt)) if variant == "fused"
                           else EncoderStack13(m)).eval()
                    example = torch.randn(b, 80, 3000, device=device, dtype=dt)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        exported = torch.export.export(mod, (example,), strict=False)
                        trt_mod = torch_tensorrt.dynamo.compile(
                            exported,
                            inputs=[example],
                            enabled_precisions={dt},
                            min_block_size=1,
                            truncate_double=True,
                            use_python_runtime=False,
                        )
                        trt_mod(example)
                    torch.cuda.synchronize(device)
                    build_s = time.perf_counter() - t0
                    pipe = Pipeline(frontend, trt_mod, head, w, enc_dtype=dt)
                    wav = load_audio_batch(b, device, seed=0)
                    pipe(wav)
                    torch.cuda.synchronize(device)
                    r = bench(label, lambda: pipe(wav), batch=b, precision=prec,
                              device=device, iters=args.iters, build_s=build_s)
                    results.append(r)
                    print(f"  {label} bs={b}: {r.latency_ms_mean:.2f} ms "
                          f"(compile {build_s:.0f}s)")
                    if label not in accs:
                        accs[label] = accuracy_vs_baseline(
                            score_files(pipe, acc_wav, batch=b), ref)
                    del trt_mod, pipe, mod, m
                    torch.cuda.empty_cache()
                except Exception as e:
                    traceback.print_exc()
                    results.append(failed(label, device, b, prec, str(e)))
                    torch.cuda.empty_cache()

    print()
    print_table(results)
    for k, v in accs.items():
        print(f"{k:<40} {v}")
    tag = args.tag or f"torchtrt_{device.replace(':', '')}"
    print("wrote", save_results(tag, results, accs))


if __name__ == "__main__":
    main()
