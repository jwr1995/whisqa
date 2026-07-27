"""
Tests for the mass-annotation runner: sharding, checkpointing and resume.

The shard/merge/resume logic is pure file handling and is tested without a
model. The end-to-end runs are marked ``integration``.
"""
import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from whisqa._data import build_window_index
from whisqa._runner import (
    done_work,
    merge_shards,
    read_shards,
    shard_path,
    truncate_to_last_newline,
)


def _write_wavs(d: Path, n: int, dur: float = 1.0, sr: int = 16000):
    paths = []
    for i in range(n):
        t = np.arange(int(sr * dur), dtype=np.float32) / sr
        sig = (0.2 * np.sin(2 * np.pi * (100 + 30 * i) * t)).astype(np.float32)
        p = d / f"f{i:03d}.wav"
        sf.write(str(p), sig, sr)
        paths.append(p)
    return paths


# --------------------------------------------------------------------------- #
# Truncated-tail handling                                                      #
# --------------------------------------------------------------------------- #

class TestTruncatedTail:
    def test_no_change_when_file_ends_with_newline(self, tmp_path):
        p = tmp_path / "s.jsonl"
        p.write_text('{"a": 1}\n{"a": 2}\n')
        assert truncate_to_last_newline(p) == 0
        assert p.read_text() == '{"a": 1}\n{"a": 2}\n'

    def test_partial_line_is_removed(self, tmp_path):
        p = tmp_path / "s.jsonl"
        p.write_text('{"a": 1}\n{"a": 2}\n{"a"')
        removed = truncate_to_last_newline(p)
        assert removed == 4
        assert p.read_text() == '{"a": 1}\n{"a": 2}\n'

    def test_single_partial_line_empties_file(self, tmp_path):
        p = tmp_path / "s.jsonl"
        p.write_text('{"a"')
        truncate_to_last_newline(p)
        assert p.read_text() == ""

    def test_missing_file_is_fine(self, tmp_path):
        assert truncate_to_last_newline(tmp_path / "nope.jsonl") == 0

    def test_partial_line_spanning_blocks(self, tmp_path):
        """Fragment longer than the 64 KiB scan block."""
        p = tmp_path / "s.jsonl"
        p.write_text('{"a": 1}\n' + "x" * 200_000)
        truncate_to_last_newline(p)
        assert p.read_text() == '{"a": 1}\n'

    def test_read_shards_skips_truncated_line(self, tmp_path):
        out = tmp_path / "out.jsonl"
        shard_path(out, 0).write_text(
            '{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n'
            '{"_key": "b.wav", "file": "b.wav", "mos": 4.0}\n'
            '{"_key": "c.wav", "fi'
        )
        recs = read_shards(out)
        assert set(recs) == {"a.wav", "b.wav"}


# --------------------------------------------------------------------------- #
# Merge                                                                        #
# --------------------------------------------------------------------------- #

class TestMerge:
    def test_merge_jsonl_and_cleanup(self, tmp_path):
        out = tmp_path / "out.jsonl"
        shard_path(out, 0).write_text('{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n')
        shard_path(out, 1).write_text('{"_key": "b.wav", "file": "b.wav", "mos": 4.0}\n')

        assert merge_shards(out, 2) == 2
        rows = [json.loads(l) for l in out.read_text().splitlines()]
        assert [r["file"] for r in rows] == ["a.wav", "b.wav"]
        assert not shard_path(out, 0).exists()
        assert not shard_path(out, 1).exists()

    def test_merge_csv(self, tmp_path):
        out = tmp_path / "out.csv"
        shard_path(out, 0).write_text('{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n')
        merge_shards(out, 1, fmt="csv")
        text = out.read_text()
        assert "file,mos" in text.replace(" ", "")
        assert "a.wav" in text

    def test_internal_keys_are_stripped(self, tmp_path):
        out = tmp_path / "out.jsonl"
        shard_path(out, 0).write_text('{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n')
        merge_shards(out, 1)
        assert "_key" not in json.loads(out.read_text().splitlines()[0])

    def test_windows_are_averaged(self, tmp_path):
        out = tmp_path / "out.jsonl"
        shard_path(out, 0).write_text(
            '{"_key": "a.wav#0", "file": "a.wav", "window": 0, "mos": 3.0}\n'
            '{"_key": "a.wav#1", "file": "a.wav", "window": 1, "mos": 4.0}\n'
        )
        merge_shards(out, 1, aggregate_windows=True)
        row = json.loads(out.read_text().splitlines()[0])
        assert row["mos"] == 3.5
        assert row["n_windows"] == 2

    def test_merge_is_idempotent(self, tmp_path):
        """Re-merging with no shards must not blank an existing result."""
        out = tmp_path / "out.jsonl"
        shard_path(out, 0).write_text('{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n')
        merge_shards(out, 1)
        first = out.read_text()
        assert merge_shards(out, 1) == 1
        assert out.read_text() == first

    def test_shards_override_previous_output(self, tmp_path):
        out = tmp_path / "out.jsonl"
        out.write_text('{"file": "a.wav", "mos": 1.0}\n')
        shard_path(out, 0).write_text('{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n')
        merge_shards(out, 1)
        assert json.loads(out.read_text().splitlines()[0])["mos"] == 3.0


# --------------------------------------------------------------------------- #
# Done-set / resume bookkeeping                                                #
# --------------------------------------------------------------------------- #

class TestDoneWork:
    def test_done_from_shards(self, tmp_path):
        out = tmp_path / "out.jsonl"
        shard_path(out, 0).write_text('{"_key": "a.wav", "file": "a.wav", "mos": 3.0}\n')
        keys, files = done_work(out)
        assert "a.wav" in keys

    def test_done_from_merged_output(self, tmp_path):
        out = tmp_path / "out.jsonl"
        out.write_text('{"file": "a.wav", "mos": 3.0}\n')
        keys, files = done_work(out)
        assert "a.wav" in keys and "a.wav" in files

    def test_merged_windows_row_marks_whole_file_done(self, tmp_path):
        out = tmp_path / "out.jsonl"
        out.write_text('{"file": "a.wav", "mos": 3.0, "n_windows": 4}\n')
        _, files = done_work(out)
        assert "a.wav" in files


# --------------------------------------------------------------------------- #
# Window index                                                                 #
# --------------------------------------------------------------------------- #

class TestWindowIndex:
    def test_short_file_is_one_item(self, tmp_path):
        p = _write_wavs(tmp_path, 1, dur=2.0)[0]
        items = build_window_index([p], chunk_mode="windows")
        assert len(items) == 1

    def test_long_file_is_windowed(self, tmp_path):
        p = tmp_path / "long.wav"
        sf.write(str(p), np.zeros(16000 * 95, dtype=np.float32), 16000)
        items = build_window_index([p], chunk_mode="windows")
        assert len(items) == 4                     # 95 s -> 30+30+30+5
        assert [i.window for i in items] == [0, 1, 2, 3]
        assert items[-1].frames == 16000 * 5

    def test_first_mode_warns_on_truncation(self, tmp_path):
        p = tmp_path / "long.wav"
        sf.write(str(p), np.zeros(16000 * 95, dtype=np.float32), 16000)
        with pytest.warns(UserWarning, match="longer than 30 s"):
            items = build_window_index([p], chunk_mode="first")
        assert len(items) == 1

    def test_keys_are_relative_to_root(self, tmp_path):
        sub = tmp_path / "spk"
        sub.mkdir()
        p = _write_wavs(sub, 1)[0]
        items = build_window_index([p], root=tmp_path, chunk_mode="first")
        assert items[0].key == "spk/f000.wav"

    def test_bad_chunk_mode_raises(self, tmp_path):
        with pytest.raises(ValueError, match="chunk_mode"):
            build_window_index([], chunk_mode="nope")


# --------------------------------------------------------------------------- #
# End-to-end                                                                   #
# --------------------------------------------------------------------------- #

@pytest.mark.integration
class TestRunnerEndToEnd:
    def test_annotate_directory(self, tmp_path):
        import whisqa

        d = tmp_path / "wavs"
        d.mkdir()
        _write_wavs(d, 6)
        out = tmp_path / "out.jsonl"
        rows = whisqa.annotate(d, out, batch_size=4, workers=0, progress=False)
        assert len(rows) == 6
        assert all("mos" in r for r in rows)

    def test_resume_after_partial_shard(self, tmp_path):
        """A killed run's shard is honoured; the rest is scored and merged."""
        import whisqa

        d = tmp_path / "wavs"
        d.mkdir()
        paths = _write_wavs(d, 6)
        out = tmp_path / "out.jsonl"

        # Pretend a previous run finished 2 items, then died mid-write.
        shard_path(out, 0).write_text(
            '{"_key": "f000.wav", "file": "f000.wav", "mos": 1.111}\n'
            '{"_key": "f001.wav", "file": "f001.wav", "mos": 2.222}\n'
            '{"_key": "f002.wav", "fi'
        )

        rows = whisqa.annotate(
            d, out, batch_size=4, workers=0, resume=True, progress=False
        )
        by_file = {r["file"]: r["mos"] for r in rows}
        assert len(rows) == 6
        # already-done records preserved verbatim, not rescored
        assert by_file["f000.wav"] == 1.111
        assert by_file["f001.wav"] == 2.222
        # the truncated one was redone properly
        assert by_file["f002.wav"] != 1.111

    def test_resume_after_completed_run_is_a_noop(self, tmp_path):
        import whisqa

        d = tmp_path / "wavs"
        d.mkdir()
        _write_wavs(d, 4)
        out = tmp_path / "out.jsonl"

        first = whisqa.annotate(d, out, batch_size=4, workers=0, progress=False)
        second = whisqa.annotate(
            d, out, batch_size=4, workers=0, resume=True, progress=False
        )
        assert first == second

    def test_windows_mode_scores_whole_file(self, tmp_path):
        import whisqa

        d = tmp_path / "wavs"
        d.mkdir()
        sr = 16000
        t = np.arange(sr * 70, dtype=np.float32) / sr
        sf.write(str(d / "long.wav"), (0.2 * np.sin(2 * np.pi * 220 * t)).astype(np.float32), sr)

        out = tmp_path / "out.jsonl"
        rows = whisqa.annotate(
            d, out, batch_size=4, workers=0, chunk_mode="windows", progress=False
        )
        assert len(rows) == 1
        assert rows[0]["n_windows"] == 3

    def test_batch_size_does_not_change_scores(self, tmp_path):
        import whisqa

        d = tmp_path / "wavs"
        d.mkdir()
        _write_wavs(d, 8)

        a = whisqa.annotate(d, tmp_path / "a.jsonl", batch_size=1, workers=0, progress=False)
        b = whisqa.annotate(d, tmp_path / "b.jsonl", batch_size=8, workers=0, progress=False)
        am = {r["file"]: r["mos"] for r in a}
        bm = {r["file"]: r["mos"] for r in b}
        assert set(am) == set(bm)
        for k in am:
            assert abs(am[k] - bm[k]) < 1e-3, f"{k}: {am[k]} vs {bm[k]}"


class TestWorkerFailureHandling:
    """A worker that dies without reporting must not hang the parent."""

    def test_collect_raises_when_worker_dies_silently(self):
        import queue as _q

        from whisqa._runner import _collect

        class DeadProc:
            exitcode = -9

            def is_alive(self):
                return False

        empty = _q.Queue()
        with pytest.raises(RuntimeError, match="without reporting"):
            _collect(empty, [DeadProc()], ["cuda:0"])

    def test_collect_returns_results_when_workers_report(self):
        import queue as _q

        from whisqa._runner import _collect

        class LiveProc:
            exitcode = 0

            def is_alive(self):
                return False

        q = _q.Queue()
        q.put((0, 5, 1.0, None))
        assert _collect(q, [LiveProc()], ["cuda:0"]) == [(0, 5, 1.0, None)]


class TestCsvRoundTrip:
    def test_numeric_filename_stays_a_string(self, tmp_path):
        """CSV reads everything back as text; 'file' must not be coerced."""
        out = tmp_path / "out.csv"
        shard_path(out, 0).write_text(
            '{"_key": "1234", "file": "1234", "mos": 3.5}\n'
        )
        merge_shards(out, 1, fmt="csv")
        merge_shards(out, 1, fmt="csv")   # re-merge folds the CSV back in
        text = out.read_text()
        assert "1234" in text
        rows = [r for r in text.splitlines() if r and not r.startswith("file")]
        assert rows[0].split(",")[0] == "1234"
