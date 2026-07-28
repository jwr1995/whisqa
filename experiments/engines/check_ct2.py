"""
CTranslate2 / faster-whisper: verify the "final layer only" limitation for
real, and measure what CT2 *would* buy if the WhiSQA head were retrained to
use only the last hidden state.

    python experiments/engines/check_ct2.py --device cuda:0

What this checks:
  1. the Python API surface (Whisper.encode, Encoder.forward_batch) --
     does anything return intermediate states?
  2. an actual conversion + encode() call: output rank and shape
  3. numeric agreement of CT2's encoder output with HF's last_hidden_state
  4. encode() latency, i.e. the ceiling for a hypothetical last-layer-only
     WhiSQA
"""
from __future__ import annotations

import argparse
import inspect
import json
import subprocess
import sys
import time

import numpy as np
import torch

from common import ART_DIR, Frontend, bench, build_parts, load_audio_batch, print_table, save_results


def api_surface() -> dict:
    import ctranslate2

    out = {"version": ctranslate2.__version__}
    out["Whisper_methods"] = [m for m in dir(ctranslate2.models.Whisper) if not m.startswith("_")]
    # CT2's methods are pybind11 builtins; inspect.signature raises ValueError
    # ("no signature found for builtin") rather than returning anything, and
    # hasattr(..., "__doc__") is always true, so it never guarded this.
    try:
        out["Whisper_encode_sig"] = str(inspect.signature(ctranslate2.models.Whisper.encode))
    except (ValueError, TypeError):
        out["Whisper_encode_sig"] = "unavailable (pybind11 builtin); see __doc__"
    out["Whisper_encode_doc"] = inspect.getdoc(ctranslate2.models.Whisper.encode)
    out["EncoderForwardOutput_fields"] = [
        m for m in dir(ctranslate2.EncoderForwardOutput) if not m.startswith("_")
    ]
    out["any_hidden_states_api"] = any(
        "hidden_state" in m and m != "last_hidden_state"
        for m in out["Whisper_methods"] + out["EncoderForwardOutput_fields"]
    )
    return out


def convert(model_dir):
    if (model_dir / "model.bin").exists():
        return 0.0
    t0 = time.perf_counter()
    subprocess.run(
        [sys.executable, "-m", "ctranslate2.converters.transformers",
         "--model", "openai/whisper-small",
         "--output_dir", str(model_dir),
         "--copy_files", "tokenizer.json", "preprocessor_config.json",
         "--quantization", "float16"],
        check=True,
    )
    return time.perf_counter() - t0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--iters", type=int, default=20)
    args = ap.parse_args()

    import ctranslate2

    surface = api_surface()
    print(json.dumps({k: v for k, v in surface.items() if k != "Whisper_encode_doc"}, indent=2))
    print("\nWhisper.encode docstring:\n", surface["Whisper_encode_doc"])

    device = args.device
    device_id = int(device.split(":")[1])
    torch.cuda.set_device(torch.device(device))

    model_dir = ART_DIR / "ct2_whisper_small_fp16"
    model_dir.parent.mkdir(parents=True, exist_ok=True)
    build_s = convert(model_dir)
    print(f"\nconversion took {build_s:.1f}s -> {model_dir}")

    ct2_model = ctranslate2.models.Whisper(
        str(model_dir), device="cuda", device_index=device_id, compute_type="float16"
    )

    _, frontend, hf_enc, _, _ = build_parts("single", device)
    results = []
    detail = {}

    for b in [int(x) for x in args.batches.split(",")]:
        wav = load_audio_batch(b, device, seed=0)
        with torch.no_grad():
            mel = frontend(wav)

        sv = ctranslate2.StorageView.from_array(
            np.ascontiguousarray(mel.cpu().numpy().astype(np.float32))
        )
        out = ct2_model.encode(sv, to_cpu=True)
        arr = np.asarray(out)
        if b == 1:
            print(f"\nencode() returns type={type(out).__name__} shape={arr.shape} "
                  f"(rank {arr.ndim}) -- one tensor, not 13")
            detail["encode_output_shape"] = list(arr.shape)
            detail["encode_output_rank"] = int(arr.ndim)

            with torch.no_grad():
                hf = hf_enc(input_features=mel, return_dict=True,
                            output_hidden_states=True)
            last = hf.last_hidden_state.float().cpu().numpy()
            ct2_f = arr.astype(np.float32)
            detail["vs_hf_last_hidden_state_max_abs"] = float(np.max(np.abs(ct2_f - last)))
            detail["vs_hf_last_hidden_state_corr"] = float(
                np.corrcoef(ct2_f.ravel(), last.ravel())[0, 1]
            )
            print("CT2 encode() vs HF last_hidden_state: "
                  f"max|d|={detail['vs_hf_last_hidden_state_max_abs']:.4f} "
                  f"corr={detail['vs_hf_last_hidden_state_corr']:.6f}")
            # and against an intermediate state, to show it is NOT one of those
            devs = [float(np.max(np.abs(ct2_f - h.float().cpu().numpy())))
                    for h in hf.hidden_states]
            detail["max_abs_vs_each_hidden_state"] = devs
            print("max|d| vs each of the 13 hidden states:",
                  [round(d, 3) for d in devs])

        def run():
            ct2_model.encode(sv, to_cpu=False)

        results.append(bench("ct2-whisper-encode-LASTLAYERONLY", run, batch=b,
                             precision="fp16", device=device, iters=args.iters,
                             build_s=build_s,
                             notes="NOT usable by WhiSQA: final layer only"))

    print()
    print_table(results)
    detail["api_surface"] = surface
    detail["verdict"] = (
        "CTranslate2 exposes only the final encoder output. Whisper.encode() returns a "
        "single StorageView and Encoder.forward_batch() returns an EncoderForwardOutput "
        "with fields (last_hidden_state, pooler_output) only. In src/layers/transformer.cc "
        "TransformerEncoder::operator() writes every layer into one `output` StorageView "
        "and does `input = std::move(output)`, so intermediate activations are destroyed "
        "as it goes -- there is no buffer to expose. Serving WhiSQA on CT2 would require "
        "a C++ fork."
    )
    print("\n" + detail["verdict"])
    print("wrote", save_results(f"ct2_{device.replace(':', '')}", results, detail))


if __name__ == "__main__":
    main()
