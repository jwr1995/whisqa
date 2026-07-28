"""
ONNX Runtime benchmarks: CUDA execution provider and TensorRT execution
provider, on the ONNX files produced by export_onnx.py.

Inputs/outputs are bound to pre-allocated CUDA tensors via IOBinding so that
what is measured is inference, not host<->device copies.

    python experiments/engines/export_onnx.py --variants stack13,multi13,fused
    python experiments/engines/bench_onnx.py --device cuda:0 --providers cuda,trt
"""
from __future__ import annotations

import argparse
import os
import time
import traceback

import numpy as np
import torch

from common import (
    ART_DIR,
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

_NP = {torch.float32: np.float32, torch.float16: np.float16}


class OrtEncoder:
    """
    Wraps an ORT session as a callable mel -> features, all on GPU.

    Multi-output graphs (multi13) are stacked back into (B,1500,768,13) here
    so that the Pipeline sees the same thing regardless of variant.
    """

    def __init__(self, path, providers, device_id, batch, dtype, variant, provider_options=None):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        so.log_severity_level = 3
        self.sess = ort.InferenceSession(
            str(path), so, providers=providers,
            provider_options=provider_options or [{} for _ in providers],
        )
        self.applied = self.sess.get_providers()
        self.variant = variant
        self.dtype = dtype
        self.device_id = device_id
        self.dev = f"cuda:{device_id}"
        self.in_name = self.sess.get_inputs()[0].name
        self.out_names = [o.name for o in self.sess.get_outputs()]

        # pre-allocated device buffers + IOBinding
        self.inp = torch.zeros(batch, 80, 3000, device=self.dev, dtype=dtype).contiguous()
        self.outs = []
        for o in self.sess.get_outputs():
            shape = [batch if isinstance(d, str) or d is None else d for d in o.shape]
            shape[0] = batch
            self.outs.append(torch.zeros(*shape, device=self.dev, dtype=dtype).contiguous())
        self.binding = self.sess.io_binding()
        self._bind()

    def _ortval(self, t):
        import onnxruntime as ort

        return ort.OrtValue.ortvalue_from_numpy_with_onnx_type  # unused; kept for clarity

    def _bind(self):
        np_t = "float16" if self.dtype is torch.float16 else "float32"
        self.binding.bind_input(
            name=self.in_name, device_type="cuda", device_id=self.device_id,
            element_type=_NP[self.dtype], shape=tuple(self.inp.shape),
            buffer_ptr=self.inp.data_ptr(),
        )
        for name, buf in zip(self.out_names, self.outs):
            self.binding.bind_output(
                name=name, device_type="cuda", device_id=self.device_id,
                element_type=_NP[self.dtype], shape=tuple(buf.shape),
                buffer_ptr=buf.data_ptr(),
            )
        del np_t

    def __call__(self, mel):
        self.inp.copy_(mel)
        # ORT does not run on PyTorch's stream. The copy above is *queued* on
        # the torch stream, so without this barrier the session reads whatever
        # was in the bound input buffer beforehand -- i.e. the previous call's
        # mel -- and every result comes out one call stale. Neither
        # IOBinding.synchronize_outputs() nor a post-run torch.cuda.synchronize
        # repairs it, because the damage is on the input side and has already
        # happened by then. diag_trtep_sync.py demonstrates all four cases.
        torch.cuda.synchronize(self.dev)
        self.sess.run_with_iobinding(self.binding)
        self.binding.synchronize_outputs()
        if self.variant == "multi13":
            return torch.stack(self.outs, dim=-1)
        return self.outs[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--variants", default="stack13,multi13,fused")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--providers", default="cuda,trt")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--acc-files", type=int, default=32)
    ap.add_argument("--trt-fp16", action="store_true",
                    help="let the TRT EP run an fp32 graph in fp16 internally")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import onnxruntime as ort

    try:
        ort.preload_dlls()
    except Exception as e:
        print("preload_dlls:", e)

    device = args.device
    device_id = int(device.split(":")[1])
    torch.cuda.set_device(torch.device(device))
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    batches = [int(x) for x in args.batches.split(",")]

    print("ORT", ort.__version__, ort.get_available_providers())
    print("GPU", torch.cuda.get_device_name(device))

    _, frontend, hf_enc, head, w = build_parts("single", device)
    base_pipe = Pipeline(frontend, EncoderStack13(hf_enc).eval(), head, w)
    acc_wav = load_audio_batch(args.acc_files, device, seed=1)
    ref_scores = score_files(base_pipe, acc_wav, batch=4)

    trt_cache = ART_DIR / "trt_ep_cache"
    trt_cache.mkdir(parents=True, exist_ok=True)

    prov_specs = {
        "cuda": (["CUDAExecutionProvider", "CPUExecutionProvider"],
                 [{"device_id": device_id}, {}]),
        "trt": (["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"],
                [{"device_id": device_id,
                  "trt_engine_cache_enable": True,
                  "trt_engine_cache_path": str(trt_cache),
                  "trt_fp16_enable": args.trt_fp16,
                  "trt_builder_optimization_level": 3},
                 {"device_id": device_id}, {}]),
    }

    results, accs = [], {}
    for variant in args.variants.split(","):
        for b in batches:
            path = ART_DIR / f"enc_{variant}_{args.dtype}_b{b}.onnx"
            if not path.exists():
                results.append(failed(f"onnx-?-{variant}", device, b, args.dtype,
                                      f"{path.name} not exported"))
                continue
            for pname in args.providers.split(","):
                provs, popts = prov_specs[pname]
                label = f"onnxrt-{pname}-{variant}-{args.dtype}"
                if pname == "trt" and args.trt_fp16:
                    label += "-trtfp16"
                try:
                    t0 = time.perf_counter()
                    enc = OrtEncoder(path, provs, device_id, b, dtype, variant, popts)
                    pipe = Pipeline(frontend, enc, head, w, enc_dtype=dtype)
                    wav = load_audio_batch(b, device, seed=0)
                    pipe(wav)
                    torch.cuda.synchronize(device)
                    build = time.perf_counter() - t0
                    r = bench(label, lambda: pipe(wav), batch=b, precision=args.dtype,
                              device=device, iters=args.iters, build_s=build,
                              notes=f"providers={enc.applied}")
                    results.append(r)
                    print(f"  {label} bs={b}: {r.latency_ms_mean:.2f} ms "
                          f"(session+warmup {build:.1f}s) providers={enc.applied}")
                    if label not in accs:
                        s = score_files(pipe, acc_wav, batch=b)
                        accs[label] = accuracy_vs_baseline(s, ref_scores)
                    del enc, pipe
                    torch.cuda.empty_cache()
                except Exception as e:
                    traceback.print_exc()
                    results.append(failed(label, device, b, args.dtype, str(e)))

    print()
    print_table(results)
    for k, v in accs.items():
        print(f"{k:<48} {v}")
    tag = args.tag or f"onnx_{device.replace(':', '')}_{args.dtype}"
    print("wrote", save_results(tag, results, accs))


if __name__ == "__main__":
    main()
