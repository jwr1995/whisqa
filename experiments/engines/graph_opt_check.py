"""
Structural answer to "does declaring the 13 hidden states as graph outputs
defeat graph optimisation?"

Dumps ORT's optimised graph for each variant and counts node types. A graph
output is a hard barrier: ORT will not fuse across a node whose result must
be materialised. If the 13-output graphs really are less optimisable than the
single-output one, it shows up as fewer fused ops and more raw ones -- and
that is visible without timing anything.

    python experiments/engines/graph_opt_check.py --provider cpu
    python experiments/engines/graph_opt_check.py --provider cuda --device-id 0
"""
from __future__ import annotations

import argparse
import collections
import json

from common import ART_DIR, RES_DIR


def counts_for(path, provider, device_id):
    import onnx
    import onnxruntime as ort

    opt = ART_DIR / f"opt_{provider}_{path.stem}.onnx"
    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    so.optimized_model_filepath = str(opt)
    so.log_severity_level = 3
    provs = ([("CUDAExecutionProvider", {"device_id": device_id})]
             if provider == "cuda" else ["CPUExecutionProvider"])
    ort.InferenceSession(str(path), so, providers=provs)
    m = onnx.load(str(opt))
    c = collections.Counter(n.op_type for n in m.graph.node)
    return {
        "total_nodes": len(m.graph.node),
        "n_graph_outputs": len(m.graph.output),
        "top_ops": dict(c.most_common(14)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--device-id", type=int, default=0)
    ap.add_argument("--dtype", default="fp32")
    ap.add_argument("--batch", type=int, default=1)
    args = ap.parse_args()

    import onnxruntime as ort

    try:
        ort.preload_dlls()
    except Exception:
        pass

    out = {}
    for variant in ["stack13", "multi13", "fused"]:
        p = ART_DIR / f"enc_{variant}_{args.dtype}_b{args.batch}.onnx"
        if not p.exists():
            print(f"missing {p.name}")
            continue
        out[variant] = counts_for(p, args.provider, args.device_id)
        print(f"\n{variant}: {out[variant]['total_nodes']} nodes after optimisation, "
              f"{out[variant]['n_graph_outputs']} graph outputs")
        for k, v in out[variant]["top_ops"].items():
            print(f"    {k:<28} {v}")

    path = RES_DIR / f"graphopt_{args.provider}_{args.dtype}_b{args.batch}.json"
    RES_DIR.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print("\nwrote", path)


if __name__ == "__main__":
    main()
