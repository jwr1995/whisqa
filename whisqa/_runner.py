"""
Multi-process, multi-GPU orchestration for mass annotation.

Parallelism model
-----------------
Two (or N) *independent single-GPU processes*, one pinned per card, each with
its own slice of the work list and its own output shard. Inference has no
gradients, so there is nothing to all-reduce — DDP would add a process group
for no benefit, and DataParallel is GIL-bound in a single process. NVLink is
irrelevant here for the same reason.

Work is split statically by a per-device weight (default 0.65/0.35 for a
3090 + 2080 Ti) rather than dynamically, because every item costs exactly the
same (all inputs are padded to a fixed 30 s), so a static split is predictable
and needs no coordination.

Durability
----------
Each process appends JSONL to ``<output>.shard<i>``, flushing every N batches.
JSONL rather than CSV: appends are atomic-ish per line and a run killed
mid-write loses at most one trailing line, which the reader discards. On
restart the shards are read back into a done-set keyed on the path relative to
the scan root, and finished work is filtered out of the list.
"""
import json
import multiprocessing as mp
import os
import queue
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch

from whisqa._data import WindowIndex, build_window_index, find_audio_files, make_loader

__all__ = ["run_annotation", "read_shards", "merge_shards"]

DEFAULT_DEVICE_WEIGHTS = {"cuda:0": 0.65, "cuda:1": 0.35}


# --------------------------------------------------------------------------- #
# Shard IO                                                                     #
# --------------------------------------------------------------------------- #

def shard_path(output: Union[str, Path], i: int) -> Path:
    return Path(str(output) + f".shard{i}")


def truncate_to_last_newline(path: Path) -> int:
    """Drop a partial trailing line so appends start on a clean boundary.

    A run killed mid-write can leave a shard whose last line has no newline.
    Reading tolerates that, but *appending* to it would glue the next record
    onto the fragment and destroy a second, otherwise-good record. Called
    before reopening a shard in append mode. Returns bytes removed.
    """
    if not path.exists():
        return 0
    size = path.stat().st_size
    if size == 0:
        return 0
    with path.open("rb+") as f:
        f.seek(-1, os.SEEK_END)
        if f.read(1) == b"\n":
            return 0
        # Walk back to the last newline.
        block = 65536
        pos = size
        while pos > 0:
            start = max(0, pos - block)
            f.seek(start)
            chunk = f.read(pos - start)
            nl = chunk.rfind(b"\n")
            if nl != -1:
                keep = start + nl + 1
                f.truncate(keep)
                return size - keep
            pos = start
        f.truncate(0)
        return size


def read_shards(output: Union[str, Path], n_shards: Optional[int] = None) -> Dict[str, dict]:
    """Read every shard for *output* into ``{record_key: record}``.

    A run killed mid-flush can leave a truncated final line; it is dropped
    silently, and the item is simply re-done on the next pass.
    """
    records: Dict[str, dict] = {}
    out = Path(output)
    candidates = sorted(out.parent.glob(out.name + ".shard*")) if out.parent.exists() else []
    if n_shards is not None:
        candidates = [shard_path(output, i) for i in range(n_shards)]

    for sp in candidates:
        if not sp.exists():
            continue
        with sp.open("r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    continue  # truncated tail from a killed run
                key = rec.get("_key")
                if key is not None:
                    records[key] = rec
    return records


def done_work(output: Union[str, Path], fmt: str = "jsonl") -> Tuple[set, set]:
    """Work already completed, as ``(done_record_keys, done_files)``.

    Reads two sources, because both can hold finished work:

    * ``<output>.shard*`` — written during a run, keyed per window. Present
      when a run was killed.
    * ``<output>`` itself — the merged result of an *earlier completed* run.
      Shards are deleted on merge, so without this a second ``--resume`` after
      a finished run would redo the entire corpus.

    Merged rows in ``windows`` mode are aggregated per file and no longer carry
    window numbers, so they mark the whole file done rather than individual
    windows.
    """
    keys = {rec["_key"] for rec in read_shards(output).values() if "_key" in rec}
    files = set()
    for rec in read_output(output, fmt):
        f = rec.get("file")
        if not f:
            continue
        if "window" in rec and rec["window"] not in ("", None):
            keys.add(f"{f}#{rec['window']}")
        else:
            files.add(f)
            keys.add(f)
    return keys, files


def merge_shards(
    output: Union[str, Path],
    n_shards: int,
    fmt: str = "jsonl",
    aggregate_windows: bool = True,
    cleanup: bool = True,
) -> int:
    """Merge shards into the final output file. Returns the record count.

    Any pre-existing *output* (from an earlier completed run) is folded in
    first and shard records overlay it, so merging is idempotent and a resume
    that finds nothing left to do cannot blank an existing result file.
    """
    records: Dict[str, dict] = {}
    for rec in read_output(output, fmt):
        f = rec.get("file")
        if not f:
            continue
        rec = {
            k: (v if k == "file" else _maybe_num(v))
            for k, v in rec.items()
            if v not in ("", None)
        }
        key = f if "window" not in rec else f"{f}#{rec['window']}"
        rec["_key"] = key
        records[key] = rec
    records.update(read_shards(output, n_shards))
    rows = _finalise(records, aggregate_windows)

    out = Path(output)
    tmp = out.with_suffix(out.suffix + ".tmp")

    if fmt == "csv":
        import csv

        fieldnames = sorted({k for r in rows for k in r})
        # keep 'file' first for readability
        if "file" in fieldnames:
            fieldnames.remove("file")
            fieldnames.insert(0, "file")
        with tmp.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            w.writeheader()
            w.writerows(rows)
    else:
        with tmp.open("w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    os.replace(tmp, out)  # atomic swap

    if cleanup:
        for i in range(n_shards):
            sp = shard_path(output, i)
            if sp.exists():
                sp.unlink()
    return len(rows)


def _maybe_num(v):
    """CSV round-trips everything as strings; restore numbers where possible."""
    if not isinstance(v, str):
        return v
    try:
        return int(v) if v.lstrip("-").isdigit() else float(v)
    except ValueError:
        return v


def _finalise(records: Dict[str, dict], aggregate_windows: bool) -> List[dict]:
    """Strip internals and, in windows mode, average each file's windows."""
    if not aggregate_windows:
        rows = []
        for rec in records.values():
            r = {k: v for k, v in rec.items() if not k.startswith("_")}
            rows.append(r)
        return sorted(rows, key=lambda r: (r.get("file", ""), r.get("window", 0)))

    by_file: Dict[str, List[dict]] = {}
    for rec in records.values():
        by_file.setdefault(rec["file"], []).append(rec)

    rows = []
    for path, recs in by_file.items():
        score_keys = [
            k for k in recs[0] if not k.startswith("_") and k not in ("file", "window")
        ]
        if len(recs) == 1:
            row = {"file": path}
            row.update({k: recs[0][k] for k in score_keys})
        else:
            recs.sort(key=lambda r: r.get("window", 0))
            row = {"file": path, "n_windows": len(recs)}
            for k in score_keys:
                vals = [r[k] for r in recs if isinstance(r.get(k), (int, float))]
                if vals:
                    row[k] = round(sum(vals) / len(vals), 4)
        rows.append(row)
    return sorted(rows, key=lambda r: r["file"])


# --------------------------------------------------------------------------- #
# Single-device worker                                                         #
# --------------------------------------------------------------------------- #

def _worker(
    shard_id: int,
    device: str,
    items: List[WindowIndex],
    output: str,
    model_type: str,
    batch_size: int,
    workers: int,
    flush_every: int,
    progress: bool,
    dtype: Optional[str],
    result_q,
):
    """Score *items* on *device*, appending to shard *shard_id*."""
    try:
        import whisqa
        from whisqa.batch import _rows_to_dicts, score_waveforms

        if not items:
            result_q.put((shard_id, 0, 0.0, None))
            return

        torch_dtype = getattr(torch, dtype) if dtype else None
        model = whisqa.load_model(model_type, dtype=torch_dtype, device=device)
        is_multi = type(model).__name__ == "MultiHeadPredictor"

        loader = make_loader(
            items,
            batch_size=batch_size,
            workers=workers,
            pin_memory=torch.device(device).type == "cuda",
        )

        sp = shard_path(output, shard_id)
        dropped = truncate_to_last_newline(sp)
        if dropped and progress:
            print(
                f"[{device}] discarded {dropped} B partial trailing line from "
                f"{sp.name} before appending.",
                file=sys.stderr,
            )
        n_done = 0
        t0 = time.perf_counter()

        with sp.open("a") as fh:
            for bi, (waves, idx, ok) in enumerate(loader):
                scores = score_waveforms(model, waves)
                dicts = _rows_to_dicts(scores, is_multi)

                for row, i, good in zip(dicts, idx.tolist(), ok.tolist()):
                    if not good:
                        continue
                    it = items[i]
                    rec = {"_key": it.record_key, "file": it.key}
                    if it.window >= 0:
                        rec["window"] = it.window
                    rec.update(row)
                    fh.write(json.dumps(rec) + "\n")
                    n_done += 1

                if (bi + 1) % flush_every == 0:
                    fh.flush()
                    os.fsync(fh.fileno())
                    if progress:
                        el = time.perf_counter() - t0
                        print(
                            f"[{device}] {n_done}/{len(items)} "
                            f"({n_done / el:.1f} items/s)",
                            file=sys.stderr,
                            flush=True,
                        )
            fh.flush()
            os.fsync(fh.fileno())

        result_q.put((shard_id, n_done, time.perf_counter() - t0, None))
    except Exception as exc:  # noqa: BLE001 - report to parent, don't hang it
        import traceback

        result_q.put((shard_id, 0, 0.0, traceback.format_exc()))


# --------------------------------------------------------------------------- #
# Orchestration                                                                #
# --------------------------------------------------------------------------- #

def _split(items: Sequence[WindowIndex], devices: Sequence[str]) -> List[List[WindowIndex]]:
    """Static weighted contiguous split across devices."""
    if len(devices) == 1:
        return [list(items)]
    weights = [DEFAULT_DEVICE_WEIGHTS.get(d, 1.0 / len(devices)) for d in devices]
    total = sum(weights)
    weights = [w / total for w in weights]

    out, start, n = [], 0, len(items)
    for k, w in enumerate(weights):
        end = n if k == len(weights) - 1 else start + int(round(w * n))
        out.append(list(items[start:end]))
        start = end
    return out


def _collect(q, procs, devices) -> List[tuple]:
    """Collect one result per worker, without hanging on a died-hard worker.

    A worker killed by the OOM killer or a segfault never reaches its
    ``result_q.put``, so a plain ``[q.get() for _ in procs]`` would block
    forever — the worst possible failure mode for an overnight run. Poll
    instead, and give up once every process has exited without reporting.
    Work already flushed to that worker's shard is still on disk and is picked
    up by ``--resume``.
    """
    results: List[tuple] = []
    while len(results) < len(procs):
        try:
            results.append(q.get(timeout=5.0))
        except queue.Empty:
            if any(p.is_alive() for p in procs):
                continue
            reported = {r[0] for r in results}
            missing = [
                (i, devices[i], procs[i].exitcode)
                for i in range(len(procs))
                if i not in reported
            ]
            detail = ", ".join(
                f"shard{i} on {d} (exit code {c})" for i, d, c in missing
            )
            raise RuntimeError(
                f"Worker process(es) exited without reporting: {detail}. "
                f"This usually means the process was killed (OOM) or crashed. "
                f"Completed work is preserved in the shard files — rerun with "
                f"resume=True to continue."
            )
    return results


def run_annotation(
    paths_or_dir: Union[str, Path, Sequence[Union[str, Path]]],
    output: Union[str, Path],
    model_type: str = "single",
    devices: Optional[Sequence[str]] = None,
    batch_size: int = 16,
    workers: Optional[int] = None,
    resume: bool = False,
    chunk_mode: str = "first",
    recursive: bool = True,
    fmt: str = "jsonl",
    flush_every: int = 8,
    progress: bool = True,
    root: Optional[Union[str, Path]] = None,
    dtype: Optional[str] = None,
) -> List[dict]:
    """Score a directory (or explicit file list) and write *output*.

    Returns the merged records. See :mod:`whisqa.cli` for the CLI wrapper.

    ``dtype`` (e.g. ``"float16"``) forces one encoder dtype on every device.
    By default each device picks its best (bfloat16 on sm_80+, float16 below),
    which is fastest but makes scores differ by ~0.01 MOS between a 3090 and a
    2080 Ti. Force a single dtype when corpus-wide homogeneity matters more
    than throughput.
    """
    # ---- build the work list ------------------------------------------- #
    if isinstance(paths_or_dir, (str, Path)) and Path(paths_or_dir).is_dir():
        root = Path(root) if root is not None else Path(paths_or_dir)
        paths = find_audio_files(paths_or_dir, recursive=recursive)
    else:
        paths = [Path(p) for p in (
            [paths_or_dir] if isinstance(paths_or_dir, (str, Path)) else paths_or_dir
        )]
        root = Path(root) if root is not None else None

    if not paths:
        return []

    items = build_window_index(paths, root=root, chunk_mode=chunk_mode)
    total_items = len(items)

    # ---- resume --------------------------------------------------------- #
    if resume:
        done_keys, done_files = done_work(output, fmt)
        if done_keys or done_files:
            before = len(items)
            items = [
                it
                for it in items
                if it.record_key not in done_keys and it.key not in done_files
            ]
            if progress:
                print(
                    f"Resuming: {before - len(items)}/{before} items already done.",
                    file=sys.stderr,
                )
    else:
        for sp in Path(output).parent.glob(Path(output).name + ".shard*"):
            sp.unlink()

    if devices is None:
        devices = _auto_devices()
    devices = list(devices)

    if not items:
        n = merge_shards(output, len(devices), fmt=fmt,
                         aggregate_windows=chunk_mode == "windows")
        if progress:
            print(f"Nothing to do; merged {n} records into {output}.", file=sys.stderr)
        return read_output(output, fmt)

    slices = _split(items, devices)
    if workers is None:
        workers = max(2, (os.cpu_count() or 8) // max(1, len(devices)))

    t0 = time.perf_counter()

    # ---- run ------------------------------------------------------------ #
    if len(devices) == 1:
        q: "mp.Queue" = _SyncQueue()
        _worker(0, devices[0], slices[0], str(output), model_type, batch_size,
                workers, flush_every, progress, dtype, q)
        results = [q.get()]
    else:
        ctx = mp.get_context("spawn")   # CUDA cannot be initialised after fork
        q = ctx.Queue()
        procs = []
        for i, (dev, sl) in enumerate(zip(devices, slices)):
            p = ctx.Process(
                target=_worker,
                args=(i, dev, sl, str(output), model_type, batch_size,
                      workers, flush_every, progress, dtype, q),
            )
            p.start()
            procs.append(p)

        results = _collect(q, procs, devices)
        for p in procs:
            p.join()

    elapsed = time.perf_counter() - t0

    for shard_id, n_done, _t, err in results:
        if err:
            raise RuntimeError(f"Worker {shard_id} ({devices[shard_id]}) failed:\n{err}")

    n_scored = sum(r[1] for r in results)
    if progress:
        print(
            f"Scored {n_scored} items in {elapsed:.1f}s "
            f"({n_scored / max(elapsed, 1e-9):.1f} items/s) on {', '.join(devices)}.",
            file=sys.stderr,
        )

    n = merge_shards(output, len(devices), fmt=fmt,
                     aggregate_windows=chunk_mode == "windows")
    if progress:
        print(f"Wrote {n} records to {output} (from {total_items} work items).",
              file=sys.stderr)
    return read_output(output, fmt)


def read_output(output: Union[str, Path], fmt: str = "jsonl") -> List[dict]:
    p = Path(output)
    if not p.exists():
        return []
    if fmt == "csv":
        import csv

        with p.open() as f:
            return list(csv.DictReader(f))
    with p.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def _auto_devices() -> List[str]:
    if torch.cuda.is_available():
        return [f"cuda:{i}" for i in range(torch.cuda.device_count())]
    return ["cpu"]


class _SyncQueue:
    """Minimal stand-in for mp.Queue in the single-process path."""

    def __init__(self):
        self._items = []

    def put(self, x):
        self._items.append(x)

    def get(self):
        return self._items.pop(0)
