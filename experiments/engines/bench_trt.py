"""
Native TensorRT: build an engine from the exported ONNX and run it through
the TRT Python runtime with torch-owned device buffers.

Because pad_or_trim makes every shape static, no optimisation profile ranges
are needed -- the engine is built for exactly one shape, which is the case
TensorRT is best at.

    python experiments/engines/bench_trt.py --device cuda:0 --precision fp16
    python experiments/engines/bench_trt.py --device cuda:1 --precision fp16   # sm_75

Engine files are cached under artifacts/ and are GPU-architecture specific --
an engine built on the 3090 will not load on the 2080 Ti and vice versa, which
is itself one of the operational costs being measured.
"""
from __future__ import annotations

import argparse
import time
import traceback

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

_TRT_TO_TORCH = {}


def _init_maps():
    import tensorrt as trt

    _TRT_TO_TORCH.update({
        trt.float32: torch.float32,
        trt.float16: torch.float16,
        trt.int32: torch.int32,
        trt.int8: torch.int8,
        trt.bool: torch.bool,
    })
    if hasattr(trt, "bfloat16"):
        _TRT_TO_TORCH[trt.bfloat16] = torch.bfloat16


def make_calibrator(cache_path, mel_batches):
    """
    Entropy calibrator over real mel spectrograms.

    Quantisation error on a *regression* head shows up directly as MOS error,
    so int8 is only worth reporting if calibrated on real speech, not noise.
    """
    import tensorrt as trt

    class Calib(trt.IInt8EntropyCalibrator2):
        def __init__(self):
            super().__init__()
            self.batches = list(mel_batches)
            self.i = 0
            self.cache = cache_path
            self.dev = torch.empty_like(self.batches[0]).contiguous()

        def get_batch_size(self):
            return int(self.batches[0].shape[0])

        def get_batch(self, names):
            if self.i >= len(self.batches):
                return None
            self.dev.copy_(self.batches[self.i])
            self.i += 1
            return [int(self.dev.data_ptr())]

        def read_calibration_cache(self):
            return self.cache.read_bytes() if self.cache.exists() else None

        def write_calibration_cache(self, cache):
            self.cache.write_bytes(cache)

    return Calib()


def build_engine(onnx_path, engine_path, precision, workspace_gb=8, log=True,
                 calibrator=None):
    """Build (or load) a TRT engine. Returns (engine_bytes, build_seconds)."""
    import tensorrt as trt

    if engine_path.exists():
        return engine_path.read_bytes(), 0.0

    logger = trt.Logger(trt.Logger.WARNING if log else trt.Logger.ERROR)
    trt.init_libnvinfer_plugins(logger, "")
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    )
    parser = trt.OnnxParser(network, logger)
    ok = parser.parse_from_file(str(onnx_path))
    if not ok:
        msgs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError("ONNX parse failed: " + " | ".join(msgs))

    config = builder.create_builder_config()
    config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, workspace_gb * (1 << 30))
    if precision == "fp16":
        config.set_flag(trt.BuilderFlag.FP16)
    elif precision == "bf16":
        config.set_flag(trt.BuilderFlag.BF16)
    elif precision == "int8":
        config.set_flag(trt.BuilderFlag.INT8)
        config.set_flag(trt.BuilderFlag.FP16)
        if calibrator is not None:
            config.int8_calibrator = calibrator
    elif precision == "tf32":
        config.set_flag(trt.BuilderFlag.TF32)
    else:
        config.clear_flag(trt.BuilderFlag.TF32)

    t0 = time.perf_counter()
    plan = builder.build_serialized_network(network, config)
    dt = time.perf_counter() - t0
    if plan is None:
        raise RuntimeError("TensorRT engine build returned None")
    data = bytes(plan)
    engine_path.write_bytes(data)
    return data, dt


class TrtEncoder:
    def __init__(self, engine_bytes, device, batch, variant):
        import tensorrt as trt

        _init_maps()
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.runtime = trt.Runtime(self.logger)
        self.engine = self.runtime.deserialize_cuda_engine(engine_bytes)
        if self.engine is None:
            raise RuntimeError("deserialize_cuda_engine returned None "
                               "(engine built for a different GPU architecture?)")
        self.ctx = self.engine.create_execution_context()
        self.device = device
        self.variant = variant
        self.buffers = {}
        self.inputs, self.outputs = [], []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            mode = self.engine.get_tensor_mode(name)
            shape = tuple(self.engine.get_tensor_shape(name))
            dtype = _TRT_TO_TORCH[self.engine.get_tensor_dtype(name)]
            buf = torch.zeros(shape, dtype=dtype, device=device).contiguous()
            self.buffers[name] = buf
            self.ctx.set_tensor_address(name, buf.data_ptr())
            if mode == trt.TensorIOMode.INPUT:
                self.inputs.append(name)
            else:
                self.outputs.append(name)
        assert len(self.inputs) == 1, self.inputs
        self.in_name = self.inputs[0]
        # TRT does not guarantee output ordering matches ONNX output order
        self.outputs.sort(key=lambda n: (len(n), n))
        self.stream = torch.cuda.Stream(device=device)

    def __call__(self, mel):
        self.buffers[self.in_name].copy_(mel)
        self.ctx.execute_async_v3(torch.cuda.current_stream(self.device).cuda_stream)
        outs = [self.buffers[n] for n in self.outputs]
        if self.variant == "multi13":
            return torch.stack(outs, dim=-1)
        return outs[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--variants", default="stack13,multi13,fused")
    ap.add_argument("--onnx-dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--precision", default="fp16,fp32",
                    help="comma list of TRT builder precisions: fp32,tf32,fp16,bf16,int8")
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--acc-files", type=int, default=32)
    ap.add_argument("--workspace-gb", type=int, default=6)
    ap.add_argument("--calib-batches", type=int, default=8,
                    help="number of real-speech batches for int8 calibration")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    import tensorrt as trt

    device = args.device
    torch.cuda.set_device(torch.device(device))
    cap = torch.cuda.get_device_capability(torch.device(device))
    gpu_tag = f"sm{cap[0]}{cap[1]}"
    print(f"TensorRT {trt.__version__} on {torch.cuda.get_device_name(device)} ({gpu_tag})")

    _, frontend, hf_enc, head, w = build_parts("single", device)
    base_pipe = Pipeline(frontend, EncoderStack13(hf_enc).eval(), head, w)
    acc_wav = load_audio_batch(args.acc_files, device, seed=1)
    ref_scores = score_files(base_pipe, acc_wav, batch=4)

    dtype = torch.float16 if args.onnx_dtype == "fp16" else torch.float32
    results, accs = [], {}

    for variant in args.variants.split(","):
        for b in [int(x) for x in args.batches.split(",")]:
            onnx_path = ART_DIR / f"enc_{variant}_{args.onnx_dtype}_b{b}.onnx"
            if not onnx_path.exists():
                results.append(failed(f"trt-{variant}", device, b, "?",
                                      f"{onnx_path.name} not exported"))
                continue
            for prec in args.precision.split(","):
                label = f"trt-{variant}-{prec}"
                eng = ART_DIR / f"eng_{variant}_{args.onnx_dtype}_b{b}_{prec}_{gpu_tag}.plan"
                try:
                    calib = None
                    if prec == "int8":
                        cal_wavs = [load_audio_batch(b, device, seed=100 + k)
                                    for k in range(args.calib_batches)]
                        with torch.no_grad():
                            mels = [frontend(x).to(dtype) for x in cal_wavs]
                        calib = make_calibrator(
                            ART_DIR / f"calib_{args.onnx_dtype}_b{b}.cache", mels)
                    data, build_s = build_engine(onnx_path, eng, prec, args.workspace_gb,
                                                 calibrator=calib)
                    enc = TrtEncoder(data, device, b, variant)
                    pipe = Pipeline(frontend, enc, head, w, enc_dtype=dtype)
                    wav = load_audio_batch(b, device, seed=0)
                    pipe(wav)
                    torch.cuda.synchronize(device)
                    r = bench(label, lambda: pipe(wav), batch=b, precision=prec,
                              device=device, iters=args.iters, build_s=build_s,
                              notes=f"engine {eng.stat().st_size / 1024**2:.0f} MB")
                    results.append(r)
                    print(f"  {label} bs={b}: {r.latency_ms_mean:.2f} ms "
                          f"(engine build {build_s:.0f}s)")
                    if label not in accs:
                        accs[label] = accuracy_vs_baseline(
                            score_files(pipe, acc_wav, batch=b), ref_scores)
                    del enc, pipe
                    torch.cuda.empty_cache()
                except Exception as e:
                    traceback.print_exc()
                    results.append(failed(label, device, b, prec, str(e)))
                    torch.cuda.empty_cache()

    print()
    print_table(results)
    for k, v in accs.items():
        print(f"{k:<40} {v}")
    tag = args.tag or f"trt_{device.replace(':', '')}_{args.onnx_dtype}"
    print("wrote", save_results(tag, results, accs))


if __name__ == "__main__":
    main()
