"""
CPU inference: PyTorch eager vs ONNX Runtime CPU EP vs OpenVINO.

Low priority for this box (no discrete Intel GPU; OpenVINO would target the
CPU or an iGPU), but it settles the question "is CPU inference ever
interesting for WhiSQA" with a measured number rather than a guess.

    python experiments/engines/bench_cpu.py --threads 8
"""
from __future__ import annotations

import argparse
import statistics
import time
import traceback

import numpy as np
import torch

from common import ART_DIR, BenchResult, EncoderStack13, build_parts, print_table, save_results


def cpu_time(fn, warmup=2, iters=8):
    for _ in range(warmup):
        fn()
    s = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        s.append((time.perf_counter() - t0) * 1e3)
    s.sort()
    return statistics.fmean(s), s[0]


def mk(name, batch, prec, mean, mn, notes="", build_s=0.0):
    return BenchResult(
        engine=name, device="cpu", gpu="cpu", batch=batch, precision=prec,
        latency_ms_mean=round(mean, 2), latency_ms_median=round(mean, 2),
        latency_ms_min=round(mn, 2), latency_ms_p90=round(mean, 2),
        items_per_s=round(batch / (mean / 1e3), 3),
        items_per_s_best=round(batch / (mn / 1e3), 3),
        build_s=round(build_s, 1), notes=notes,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--ov-devices", default="",
                    help="comma list of extra OpenVINO devices, e.g. GPU.0,GPU.1")
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    nthreads = torch.get_num_threads()
    print(f"torch CPU threads: {nthreads}")

    b = args.batch
    _, frontend, hf_enc, head, w = build_parts("single", "cpu")
    enc = EncoderStack13(hf_enc).eval()
    mel = torch.randn(b, 80, 3000)
    results = []

    with torch.no_grad():
        mean, mn = cpu_time(lambda: enc(mel), iters=args.iters)
    results.append(mk("cpu-torch-eager-fp32", b, "fp32", mean, mn,
                      notes=f"{nthreads} threads, encoder only"))
    print(f"  torch eager fp32 encoder: {mean:.0f} ms")

    # ONNX Runtime CPU EP
    try:
        import onnxruntime as ort

        path = ART_DIR / f"enc_stack13_fp32_b{b}.onnx"
        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.intra_op_num_threads = nthreads
        so.log_severity_level = 3
        t0 = time.perf_counter()
        sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
        build = time.perf_counter() - t0
        feed = {sess.get_inputs()[0].name: mel.numpy()}
        mean, mn = cpu_time(lambda: sess.run(None, feed), iters=args.iters)
        results.append(mk("cpu-onnxruntime-fp32", b, "fp32", mean, mn,
                          notes=f"{nthreads} threads, encoder only", build_s=build))
        print(f"  onnxruntime CPU fp32 encoder: {mean:.0f} ms")
    except Exception as e:
        traceback.print_exc()
        results.append(BenchResult(engine="cpu-onnxruntime-fp32", device="cpu", gpu="cpu",
                                   batch=b, precision="fp32", ok=False, error=str(e)))

    # OpenVINO
    try:
        import openvino as ov

        core = ov.Core()
        print("  OpenVINO devices:", core.available_devices)
        path = ART_DIR / f"enc_stack13_fp32_b{b}.onnx"
        t0 = time.perf_counter()
        model = core.read_model(str(path))
        compiled = core.compile_model(model, "CPU")
        build = time.perf_counter() - t0
        arr = mel.numpy()
        req = compiled.create_infer_request()
        mean, mn = cpu_time(lambda: req.infer([arr]), iters=args.iters)
        results.append(mk("cpu-openvino-fp32", b, "fp32", mean, mn,
                          notes=f"devices={core.available_devices}, encoder only",
                          build_s=build))
        print(f"  OpenVINO CPU fp32 encoder: {mean:.0f} ms")
    except Exception as e:
        traceback.print_exc()
        results.append(BenchResult(engine="cpu-openvino-fp32", device="cpu", gpu="cpu",
                                   batch=b, precision="fp32", ok=False,
                                   error=str(e)[:600]))

    # OpenVINO on the NVIDIA cards. Unexpectedly this *works*: OpenVINO's GPU
    # plugin enumerates both NVIDIA GPUs through the NVIDIA OpenCL ICD and
    # compiles. Whether it is worth anything is a different question -- the
    # OpenCL path has no access to tensor cores.
    for dev in args.ov_devices.split(",") if args.ov_devices else []:
        try:
            import openvino as ov

            core = ov.Core()
            path = ART_DIR / f"enc_stack13_fp32_b{b}.onnx"
            t0 = time.perf_counter()
            compiled = core.compile_model(core.read_model(str(path)), dev)
            build = time.perf_counter() - t0
            req = compiled.create_infer_request()
            arr = mel.numpy()
            mean, mn = cpu_time(lambda: req.infer([arr]), warmup=1, iters=max(3, args.iters // 2))
            name = core.get_property(dev, "FULL_DEVICE_NAME")
            results.append(mk(f"openvino-{dev}-fp32", b, "fp32", mean, mn,
                              notes=f"{name} via OpenCL, encoder only", build_s=build))
            print(f"  OpenVINO {dev} ({name}): {mean:.0f} ms")
        except Exception as e:
            traceback.print_exc()
            results.append(BenchResult(engine=f"openvino-{dev}-fp32", device=dev, gpu=dev,
                                       batch=b, precision="fp32", ok=False,
                                       error=str(e)[:600]))

    print()
    print_table(results)
    print("wrote", save_results("cpu", results))


if __name__ == "__main__":
    main()
