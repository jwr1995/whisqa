"""
Collate every results/*.json into markdown tables, with speedups expressed
against the fp32 eager baseline measured on the same GPU.

    python experiments/engines/summarise.py            # all
    python experiments/engines/summarise.py --batch 1  # one batch size
"""
from __future__ import annotations

import argparse
import json

from common import RES_DIR

BASELINE = "eager-fp32-shipped-model"


def load_all():
    rows, accs = [], {}
    for p in sorted(RES_DIR.glob("*.json")):
        if p.stem == "smoke":
            continue
        d = json.loads(p.read_text())
        if "results" not in d:  # e.g. graphopt_*.json, a different shape
            continue
        for r in d["results"]:
            r["_file"] = p.stem
            rows.append(r)
        for k, v in d.get("accuracy", {}).items():
            if isinstance(v, dict) and "max_abs_dev" in v:
                accs.setdefault((d["results"][0]["gpu"] if d["results"] else "?", k), v)
    return rows, accs


def gpu_short(g):
    return g.replace("NVIDIA GeForce ", "").replace("RTX ", "")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--metric", default="min", choices=["min", "mean"])
    args = ap.parse_args()

    rows, accs = load_all()
    # older result files predate the min/best fields
    lat = lambda r: (r.get("latency_ms_min") or r["latency_ms_mean"]) \
        if args.metric == "min" else r["latency_ms_mean"]
    ips = lambda r: (r.get("items_per_s_best") or r["items_per_s"]) \
        if args.metric == "min" else r["items_per_s"]

    base = {}
    for r in rows:
        if r["engine"] == BASELINE and r["ok"]:
            k = (r["gpu"], r["batch"])
            if k not in base or lat(r) < base[k]:
                base[k] = lat(r)

    batches = sorted({r["batch"] for r in rows}) if args.batch is None else [args.batch]
    for gpu in sorted({r["gpu"] for r in rows}):
        for b in batches:
            sel = [r for r in rows if r["gpu"] == gpu and r["batch"] == b]
            if not sel:
                continue
            print(f"\n### {gpu_short(gpu)} — batch {b}   (latency = {args.metric} of run)\n")
            print("| engine | precision | latency ms | items/s | speedup | peak MB | build s | note |")
            print("|---|---|---|---|---|---|---|---|")
            ok = sorted([r for r in sel if r["ok"]], key=lat)
            for r in ok:
                sp = base.get((gpu, b), 0) / lat(r) if lat(r) and (gpu, b) in base else 0
                note = r.get("notes", "")
                if "contended_by_pids" in (r.get("extra") or {}):
                    note = (note + " **contended**").strip()
                print(f"| {r['engine']} | {r['precision']} | {lat(r):.2f} | {ips(r):.1f} | "
                      f"{sp:.2f}x | {r['peak_mem_mb']:.0f} | {r['build_s']:.0f} | {note[:70]} |")
            for r in [r for r in sel if not r["ok"]]:
                err = (r["error"] or "").splitlines()
                print(f"| {r['engine']} | {r['precision']} | FAILED | | | | | "
                      f"{(err[-1] if err else '')[:90]} |")

    print("\n\n### Accuracy vs fp32 eager baseline (32 real files, MOS scale 1-5)\n")
    print("| engine | max abs dev | mean abs dev | RMSE | bias | Pearson r | Spearman |")
    print("|---|---|---|---|---|---|---|")
    for (gpu, k), v in sorted(accs.items()):
        print(f"| {k} ({gpu_short(gpu)}) | {v['max_abs_dev']:.2e} | {v['mean_abs_dev']:.2e} | "
              f"{v['rmse']:.2e} | {v['bias']:+.2e} | {v['pearson']:.8f} | {v['spearman']:.6f} |")


if __name__ == "__main__":
    main()
