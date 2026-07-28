"""
Storage feed-rate benchmark: can the disk actually supply items fast enough
for the GPU to be the bottleneck?

This is step 0 of the engine study. The 3090 already scores ~95 it/s with
`torch.compile(max-autotune)` and ~109 it/s on the batching branch, both with
**GPU-resident data**. A real annotation run has to read every file first. If
storage cannot sustain that rate, a faster encoder buys nothing.

Two modes:

    # synthesise a corpus of real-speech wavs (also used as the accuracy set)
    python bench_io.py make --outdir DIR --n 400 --dur 30

    # measure sustained read throughput, page cache evicted
    python bench_io.py read --dir DIR

Page cache is defeated with ``posix_fadvise(POSIX_FADV_DONTNEED)``, which
needs no root and drops exactly the clean pages of the files under test.
Every pass re-drops the whole set first, so no pass reads from RAM.

The audio is derived from the two real 16 kHz speech clips in ``tests/audio``
(clean and babble-at-0 dB), mixed at a spread of SNRs and tiled to length.
It is real speech, not noise, so MOS predictions on it are non-degenerate and
spread out -- which is what the accuracy checks in the other harnesses need.
Using it at all is a consequence of ``/mnt/data`` being unmounted; see the
README section "What we could not measure".
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import json
import os
import statistics
import time
from pathlib import Path

import numpy as np
import soundfile as sf

SR = 16000
SRC_CLEAN = Path("/home/will/repos/whisqa/tests/audio/speech.wav")
SRC_NOISY = Path("/home/will/repos/whisqa/tests/audio/speech_bab_0dB.wav")


# ---------------------------------------------------------------- corpus gen
def make_corpus(outdir: Path, n: int, dur: float, seed: int = 0) -> None:
    outdir.mkdir(parents=True, exist_ok=True)
    clean, sr_c = sf.read(SRC_CLEAN, dtype="float32", always_2d=True)
    noisy, sr_n = sf.read(SRC_NOISY, dtype="float32", always_2d=True)
    assert sr_c == SR and sr_n == SR, (sr_c, sr_n)
    clean, noisy = clean[:, 0], noisy[:, 0]
    noise = noisy - clean  # the babble component, recovered exactly

    need = int(round(dur * SR))
    rng = np.random.default_rng(seed)
    for i in range(n):
        # a spread of degradations -> a spread of true MOS
        snr_db = float(rng.uniform(-5.0, 25.0))
        gain = float(rng.uniform(0.3, 1.0))
        off = int(rng.integers(0, len(clean)))
        c = np.roll(clean, off)
        nz = np.roll(noise, int(rng.integers(0, len(noise))))
        p_c = float(np.mean(c**2)) + 1e-12
        p_n = float(np.mean(nz**2)) + 1e-12
        scale = np.sqrt(p_c / (p_n * 10 ** (snr_db / 10.0)))
        y = c + scale * nz
        reps = int(np.ceil(need / len(y)))
        y = np.tile(y, reps)[:need]
        y = gain * y / (np.max(np.abs(y)) + 1e-9)
        sf.write(outdir / f"s{i:05d}.wav", y.astype(np.float32), SR, subtype="PCM_16")

    # make sure everything is on the platter before anyone measures a read
    dfd = os.open(outdir, os.O_RDONLY)
    os.fsync(dfd)
    os.close(dfd)
    total = sum(p.stat().st_size for p in outdir.glob("*.wav"))
    print(f"wrote {n} files, {dur:g}s each, {total / 1024**2:.1f} MB total, "
          f"{total / n / 1024:.0f} kB/file -> {outdir}")


# ------------------------------------------------------------- cache control
def drop_cache(files: list[Path]) -> None:
    """Evict these files' clean pages. No root needed."""
    for p in files:
        fd = os.open(p, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


# ------------------------------------------------------------------ workload
def read_bytes(p: Path) -> int:
    fd = os.open(p, os.O_RDONLY)
    try:
        n = 0
        while True:
            b = os.read(fd, 1 << 20)
            if not b:
                return n
            n += len(b)
    finally:
        os.close(fd)


def read_decode(p: Path) -> int:
    """What the annotation runner actually does per item."""
    data, sr = sf.read(p, dtype="float32", always_2d=True)
    x = data[:, 0]
    if len(x) > 480_000:
        x = x[:480_000]
    elif len(x) < 480_000:
        x = np.pad(x, (0, 480_000 - len(x)))
    return int(x.shape[0])


def timed_pass(files: list[Path], fn, workers: int) -> dict:
    drop_cache(files)
    t0 = time.perf_counter()
    if workers == 1:
        for p in files:
            fn(p)
    else:
        with cf.ThreadPoolExecutor(workers) as ex:
            list(ex.map(fn, files))
    dt = time.perf_counter() - t0
    nbytes = sum(p.stat().st_size for p in files)
    return {
        "workers": workers,
        "files": len(files),
        "seconds": round(dt, 3),
        "files_per_s": round(len(files) / dt, 2),
        "MB_per_s": round(nbytes / 1024**2 / dt, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["make", "read"])
    ap.add_argument("--dir", "--outdir", dest="dir", required=True)
    ap.add_argument("--n", type=int, default=400)
    ap.add_argument("--dur", type=float, default=30.0)
    ap.add_argument("--workers", default="1,4,8,16")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    d = Path(args.dir)
    if args.mode == "make":
        make_corpus(d, args.n, args.dur)
        return

    files = sorted(d.glob("*.wav"))
    if not files:
        raise SystemExit(f"no wavs under {d}")
    nbytes = sum(p.stat().st_size for p in files)
    print(f"{len(files)} files, {nbytes / 1024**2:.1f} MB, "
          f"{nbytes / len(files) / 1024:.0f} kB/file, on {d}")

    out = {"dir": str(d), "files": len(files), "total_MB": round(nbytes / 1024**2, 1),
           "kB_per_file": round(nbytes / len(files) / 1024, 1), "passes": []}
    for name, fn in (("read_bytes", read_bytes), ("read_decode", read_decode)):
        for w in [int(x) for x in args.workers.split(",")]:
            runs = [timed_pass(files, fn, w) for _ in range(args.repeats)]
            best = max(runs, key=lambda r: r["files_per_s"])
            rec = dict(best)
            rec["op"] = name
            rec["files_per_s_median"] = round(
                statistics.median(r["files_per_s"] for r in runs), 2)
            rec["MB_per_s_median"] = round(
                statistics.median(r["MB_per_s"] for r in runs), 2)
            out["passes"].append(rec)
            print(f"  {name:<12} workers={w:<3} "
                  f"{rec['files_per_s_median']:>8.1f} files/s (best {rec['files_per_s']:>8.1f})  "
                  f"{rec['MB_per_s_median']:>8.1f} MB/s")

    if args.tag:
        res = Path(__file__).resolve().parent / "results" / f"{args.tag}.json"
        res.parent.mkdir(parents=True, exist_ok=True)
        res.write_text(json.dumps(out, indent=2))
        print("wrote", res)


if __name__ == "__main__":
    main()
