"""
Export the frozen Whisper-small encoder to ONNX, in the three shapes that
matter for WhiSQA:

  stack13  mel (B,80,3000) -> one (B,1500,768,13) output   (what the model wants)
  multi13  mel (B,80,3000) -> 13 x (B,1500,768) outputs    (same data, 13 graph outputs)
  fused    mel (B,80,3000) -> one (B,1500,768) output      (layer weights folded in)

`multi13` exists specifically to test the question "does declaring the 13
intermediate hidden states as graph outputs defeat graph optimisation?" --
every hidden state becomes a graph output, so no fusion can cross a layer
boundary. `fused` is the control: same maths, one output, optimiser free to
fuse the whole thing.

    python experiments/engines/export_onnx.py --variants stack13,multi13,fused --batches 1,4,8
"""
from __future__ import annotations

import argparse
import time
import traceback

import torch
from torch import Tensor, nn

from common import ART_DIR, EncoderFused, EncoderStack13, N_HIDDEN_STATES, build_parts


class EncoderMulti13(nn.Module):
    """mel -> tuple of 13 separate (B, 1500, 768) outputs."""

    def __init__(self, hf_encoder: nn.Module):
        super().__init__()
        self.model = hf_encoder

    def forward(self, mel: Tensor):
        out = self.model(input_features=mel, return_dict=True, output_hidden_states=True)
        return tuple(out.hidden_states)


def build(variant: str, hf_enc, w, dtype):
    import copy

    m = copy.deepcopy(hf_enc).eval()
    if dtype is not torch.float32:
        m = m.to(dtype)
    if variant == "stack13":
        mod, names = EncoderStack13(m), ["feats"]
    elif variant == "multi13":
        mod, names = EncoderMulti13(m), [f"h{i}" for i in range(N_HIDDEN_STATES)]
    elif variant == "fused":
        mod, names = EncoderFused(m, w.to(dtype)), ["feats"]
    else:
        raise ValueError(variant)
    return mod.eval(), names


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variants", default="stack13,multi13,fused")
    ap.add_argument("--batches", default="1,4,8")
    ap.add_argument("--dtype", default="fp32", choices=["fp32", "fp16"])
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--dynamo", action="store_true", help="use the dynamo exporter")
    args = ap.parse_args()

    ART_DIR.mkdir(parents=True, exist_ok=True)
    dtype = torch.float16 if args.dtype == "fp16" else torch.float32
    _, _, hf_enc, _, w = build_parts("single", args.device)

    for variant in args.variants.split(","):
        for b in [int(x) for x in args.batches.split(",")]:
            path = ART_DIR / f"enc_{variant}_{args.dtype}_b{b}.onnx"
            if path.exists():
                print(f"skip {path.name} (exists)")
                continue
            mod, out_names = build(variant, hf_enc, w, dtype)
            dummy = torch.randn(b, 80, 3000, device=args.device, dtype=dtype)
            t0 = time.perf_counter()
            try:
                with torch.no_grad():
                    torch.onnx.export(
                        mod,
                        (dummy,),
                        str(path),
                        input_names=["mel"],
                        output_names=out_names,
                        opset_version=args.opset,
                        dynamo=args.dynamo,
                        # static shapes on purpose: pad_or_trim guarantees them
                        dynamic_axes=None,
                    )
                size_mb = path.stat().st_size / 1024**2
                extra = sum(
                    f.stat().st_size for f in path.parent.glob(path.stem + "*.data")
                ) / 1024**2
                print(f"OK   {path.name}  {time.perf_counter() - t0:.1f}s  "
                      f"{size_mb:.1f} MB (+{extra:.1f} MB external)")
            except Exception:
                traceback.print_exc()
                print(f"FAIL {path.name} after {time.perf_counter() - t0:.1f}s")
            del mod
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
