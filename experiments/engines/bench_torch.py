"""
PyTorch-side benchmarks: eager, autocast, torch.compile variants, manual
CUDA-graph capture. This establishes the baseline every other engine has to
beat.

    python experiments/engines/bench_torch.py --device cuda:0
    python experiments/engines/bench_torch.py --device cuda:1 --batches 1,4

Everything is measured end to end (waveform -> MOS) with
``torch.cuda.synchronize()`` around each iteration, and every variant is
also scored against the fp32 eager baseline on the same 32 real files.
"""
from __future__ import annotations

import argparse
import time
import traceback

import torch

from common import (
    EncoderFused,
    EncoderStack13,
    Frontend,
    Head,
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


_ENC_CACHE: dict = {}


def _enc_copy(hf_enc, dtype):
    """
    A dtype-specific *copy* of the HF encoder.

    Critical: EncoderStack13/EncoderFused only hold a reference, so calling
    ``.to(fp16)`` on a wrapper would silently convert the shared module and
    corrupt the fp32 baseline. Always work on a deep copy.
    """
    key = str(dtype)
    if key not in _ENC_CACHE:
        import copy

        m = copy.deepcopy(hf_enc).eval()
        if dtype is not torch.float32:
            m = m.to(dtype)
        _ENC_CACHE[key] = m
    return _ENC_CACHE[key]


def _mk(hf_enc, fused, w, dtype):
    m = _enc_copy(hf_enc, dtype)
    enc = EncoderFused(m, w.to(dtype)) if fused else EncoderStack13(m)
    return enc.eval()


class CudaGraphRunner:
    """Hand-rolled static-shape CUDA graph capture around the encoder."""

    def __init__(self, enc, mel_shape, device, dtype):
        self.static_in = torch.zeros(mel_shape, device=device, dtype=dtype)
        s = torch.cuda.Stream(device=device)
        s.wait_stream(torch.cuda.current_stream(device))
        with torch.cuda.stream(s):
            for _ in range(3):
                with torch.no_grad():
                    enc(self.static_in)
        torch.cuda.current_stream(device).wait_stream(s)
        torch.cuda.synchronize(device)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            with torch.no_grad():
                self.static_out = enc(self.static_in)

    def __call__(self, mel):
        self.static_in.copy_(mel)
        self.graph.replay()
        return self.static_out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--model", default="single")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--acc-files", type=int, default=32)
    ap.add_argument("--skip-compile", action="store_true")
    ap.add_argument("--compile-set", default="full", choices=["full", "lite"],
                    help="'lite' drops max-autotune. On sm_75 Inductor's Triton "
                         "fp16 matmuls benchmark at 1-5%% of cuBLAS, so autotuning "
                         "just picks the ATen fallback after a very long search.")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    device = args.device
    torch.cuda.set_device(torch.device(device))
    batches = [int(b) for b in args.batches.split(",")]
    cap = torch.cuda.get_device_capability(torch.device(device))
    has_bf16 = cap[0] >= 8

    model, frontend, hf_enc, head, w = build_parts(args.model, device)
    print(f"device={device} {torch.cuda.get_device_name(device)} sm_{cap[0]}{cap[1]} "
          f"bf16={has_bf16} attn={getattr(hf_enc.config, '_attn_implementation', '?')}")

    acc_wav = load_audio_batch(args.acc_files, device, seed=1)

    # ---- fp32 eager baseline, both the real model and the decomposition ----
    results = []
    accs = {}

    base_pipe = Pipeline(frontend, _mk(hf_enc, False, w, torch.float32), head, w)
    ref_scores = score_files(base_pipe, acc_wav, batch=4)
    print("baseline MOS (first 8):", [round(x, 4) for x in ref_scores[:8].tolist()])

    def add(name, pipe, batch, precision, notes="", build_s=0.0, do_acc=True):
        wav = load_audio_batch(batch, device, seed=0)
        try:
            r = bench(name, lambda: pipe(wav), batch=batch, precision=precision,
                      device=device, iters=args.iters, notes=notes, build_s=build_s)
        except Exception as e:
            traceback.print_exc()
            r = failed(name, device, batch, precision, str(e))
        results.append(r)
        if do_acc and r.ok and name not in accs:
            try:
                s = score_files(pipe, acc_wav, batch=batch)
                accs[name] = accuracy_vs_baseline(s, ref_scores)
            except Exception as e:
                accs[name] = {"error": str(e)[:400]}
        return r

    for b in batches:
        wav = load_audio_batch(b, device, seed=0)

        # whole shipped model, unmodified -- the number a user actually sees
        try:
            with torch.no_grad():
                r = bench("eager-fp32-shipped-model", lambda: model(wav), batch=b,
                          precision="fp32", device=device, iters=args.iters,
                          notes="whisqa.load_model() as-is")
        except Exception as e:
            r = failed("eager-fp32-shipped-model", device, b, "fp32", str(e))
        results.append(r)

        add("eager-fp32", base_pipe, b, "fp32", notes="decomposed pipeline")
        add("eager-fp32-fused-lw", Pipeline(frontend, _mk(hf_enc, True, w, torch.float32), head, w),
            b, "fp32", notes="layer-weight sum folded into encoder")

        add("eager-fp16", Pipeline(frontend, _mk(hf_enc, False, w, torch.float16), head, w,
                                   enc_dtype=torch.float16), b, "fp16")
        add("eager-fp16-fused-lw", Pipeline(frontend, _mk(hf_enc, True, w, torch.float16),
                                            head, w, enc_dtype=torch.float16), b, "fp16",
            notes="layer-weight sum folded, fp16")

        if has_bf16:
            add("eager-bf16", Pipeline(frontend, _mk(hf_enc, False, w, torch.bfloat16), head, w,
                                       enc_dtype=torch.bfloat16), b, "bf16")
        else:
            results.append(failed("eager-bf16", device, b, "bf16",
                                  "sm_75 has no bf16 tensor cores; skipped"))

        # TF32: one flag, fp32 storage, tensor-core matmuls. Ampere+ only --
        # Turing has no TF32 path, so on sm_75 this is identical to fp32.
        try:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
            add("eager-tf32", base_pipe, b, "tf32",
                notes="allow_tf32=True" + ("" if has_bf16 else "; Turing has no TF32 path"))
        finally:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False

        # manual CUDA graph (fp16, fused) -- the cheapest possible launch-overhead fix
        for dt, tag in ((torch.float16, "fp16"), (torch.float32, "fp32")):
            name = f"cudagraph-manual-{tag}-fused-lw"
            try:
                enc = _mk(hf_enc, True, w, dt)
                t0 = time.perf_counter()
                runner = CudaGraphRunner(enc, (b, 80, 3000), device, dt)
                build = time.perf_counter() - t0
                add(name, Pipeline(frontend, runner, head, w, enc_dtype=dt), b, tag,
                    notes="torch.cuda.CUDAGraph capture, static shapes", build_s=build)
            except Exception as e:
                traceback.print_exc()
                results.append(failed(name, device, b, tag, str(e)))
                torch.cuda.synchronize(device)

    # ---- torch.compile ----
    if not args.skip_compile:
        compile_cfgs = [
            ("compile-default-fp32", dict(), torch.float32, False),
            ("compile-default-fp16", dict(), torch.float16, False),
            ("compile-maxautotune-fp16", dict(mode="max-autotune"), torch.float16, False),
            ("compile-maxautotune-fp16-fused-lw", dict(mode="max-autotune"), torch.float16, True),
            ("compile-reduce-overhead-fp16-fused-lw", dict(mode="reduce-overhead"),
             torch.float16, True),
            ("compile-maxautotune-fp32-fused-lw", dict(mode="max-autotune"), torch.float32, True),
        ]
        if has_bf16:
            compile_cfgs.append(
                ("compile-maxautotune-bf16-fused-lw", dict(mode="max-autotune"),
                 torch.bfloat16, True))
        if args.compile_set == "lite":
            compile_cfgs = [c for c in compile_cfgs if "maxautotune" not in c[0]]
            compile_cfgs.append(
                ("compile-default-fp16-fused-lw", dict(), torch.float16, True))

        for name, kw, dt, fused in compile_cfgs:
            for b in batches:
                try:
                    torch.compiler.reset()
                    enc = _mk(hf_enc, fused, w, dt)
                    cenc = torch.compile(enc, dynamic=False, **kw)
                    wav = load_audio_batch(b, device, seed=0)
                    pipe = Pipeline(frontend, cenc, head, w, enc_dtype=dt)
                    t0 = time.perf_counter()
                    with torch.no_grad():
                        pipe(wav)  # triggers compilation
                    torch.cuda.synchronize(device)
                    build = time.perf_counter() - t0
                    print(f"  {name} bs={b}: compiled in {build:.1f}s")
                    add(name, pipe, b, dt.__str__().split(".")[-1], build_s=build,
                        notes=str(kw))
                except Exception as e:
                    traceback.print_exc()
                    results.append(failed(name, device, b,
                                          dt.__str__().split(".")[-1], str(e)))
                    torch.cuda.synchronize(device)

    print()
    print_table(results)
    print()
    for k, v in accs.items():
        print(f"{k:<40} {v}")
    tag = args.tag or f"torch_{device.replace(':', '')}"
    p = save_results(tag, results, accs)
    print("wrote", p)


if __name__ == "__main__":
    main()
