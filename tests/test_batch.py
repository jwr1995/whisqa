"""
Batch-equivalence regression tests.

The whole point of batching this model is that a score must not depend on
which other files happened to share its batch. These tests are the gate: they
score the same real audio at batch=1 and at batch>1 and require the results to
match. They are marked ``integration`` because they need the real Whisper
encoder.

Historical note — the bug these guard against: ``log_mel_spectrogram`` applied
its -80 dB floor with a scalar ``log_spec.max()`` over the whole tensor. At
batch=1 that is per-item and matches OpenAI Whisper; at batch=N the floor was
set by the loudest file in the batch, shifting scores by up to ~0.19 MOS.
"""
import numpy as np
import pytest
import soundfile as sf
import torch

import whisqa
from whisqa._models.whisper_wrapper import N_SAMPLES, pad_or_trim


def _make_varied_audio(n: int, seed: int = 0):
    """n mono 16 kHz clips with deliberately different lengths and levels.

    Level variation is the important part: a shared -80 dB floor only shows up
    when the batch contains items of differing loudness.
    """
    rng = np.random.default_rng(seed)
    clips = []
    for i in range(n):
        dur = 1.0 + 2.5 * rng.random()
        t = np.arange(int(16000 * dur), dtype=np.float32) / 16000.0
        f0 = 90.0 + 200.0 * rng.random()
        sig = np.zeros_like(t)
        for h in range(1, 6):
            sig += np.sin(2 * np.pi * f0 * h * t) / h
        sig += 0.05 * rng.standard_normal(t.shape[0]).astype(np.float32)
        # amplitudes spanning ~54 dB
        sig *= float(10.0 ** (-i % 4 * 0.9)) * 0.3
        clips.append(sig.astype(np.float32))
    return clips


@pytest.fixture(scope="module")
def batch_model():
    return whisqa.load_model("single")


def _stack(clips, device):
    return torch.stack(
        [pad_or_trim(torch.from_numpy(c), length=N_SAMPLES) for c in clips]
    ).to(device)


@pytest.mark.integration
class TestBatchEquivalence:
    """Scores must be invariant to batch size and batch composition."""

    def test_batch8_matches_batch1_synthetic(self, batch_model):
        clips = _make_varied_audio(8)
        device = next(batch_model.parameters()).device
        batch = _stack(clips, device)

        with torch.inference_mode():
            one = torch.cat(
                [batch_model(batch[i : i + 1]) for i in range(len(clips))]
            ).flatten()
            eight = batch_model(batch).flatten()

        assert torch.allclose(one, eight, atol=1e-4, rtol=0), (
            f"batch=1 {one.tolist()} != batch=8 {eight.tolist()} "
            f"(max diff {(one - eight).abs().max().item():.3e})"
        )

    def test_batch_composition_does_not_matter(self, batch_model):
        """The same file scored alongside loud vs quiet neighbours must agree."""
        clips = _make_varied_audio(8, seed=3)
        device = next(batch_model.parameters()).device
        probe = clips[0]

        loud = [probe] + [c * 8.0 for c in clips[1:4]]
        quiet = [probe] + [c * 0.01 for c in clips[1:4]]

        with torch.inference_mode():
            s_loud = batch_model(_stack(loud, device)).flatten()[0]
            s_quiet = batch_model(_stack(quiet, device)).flatten()[0]

        assert torch.allclose(s_loud, s_quiet, atol=1e-4, rtol=0), (
            f"same file scored {s_loud.item()} among loud neighbours but "
            f"{s_quiet.item()} among quiet ones"
        )

    def test_real_files_batch1_vs_batch8(self, batch_model, tmp_path):
        """Real bundled audio, repeated and level-scaled to fill a batch."""
        paths = []
        for i in range(8):
            data, sr = sf.read(
                str(whisqa_test_wav(i)), dtype="float32", always_2d=False
            )
            data = data * float(10.0 ** (-(i % 4) * 0.7))
            p = tmp_path / f"f{i}.wav"
            sf.write(str(p), data, sr)
            paths.append(p)

        device = next(batch_model.parameters()).device
        clips = [sf.read(str(p), dtype="float32")[0] for p in paths]
        batch = _stack(clips, device)

        with torch.inference_mode():
            one = torch.cat([batch_model(batch[i : i + 1]) for i in range(8)]).flatten()
            eight = batch_model(batch).flatten()

        assert torch.allclose(one, eight, atol=1e-4, rtol=0), (
            f"max diff {(one - eight).abs().max().item():.3e}"
        )

    @pytest.mark.parametrize("bs", [2, 4, 16])
    def test_various_batch_sizes(self, batch_model, bs):
        clips = _make_varied_audio(bs, seed=bs)
        device = next(batch_model.parameters()).device
        batch = _stack(clips, device)

        with torch.inference_mode():
            one = torch.cat([batch_model(batch[i : i + 1]) for i in range(bs)]).flatten()
            many = batch_model(batch).flatten()

        assert torch.allclose(one, many, atol=1e-4, rtol=0)


def whisqa_test_wav(i: int):
    """Alternate between the two bundled test files."""
    from tests.conftest import CLEAN_WAV, NOISY_WAV

    return CLEAN_WAV if i % 2 == 0 else NOISY_WAV


@pytest.mark.integration
class TestPredictBatchAPI:
    """The public batch API must agree with the per-file API."""

    def test_predict_batch_matches_predict(self, tmp_path):
        scorer = whisqa.WhiSQA("single")
        paths = []
        for i, clip in enumerate(_make_varied_audio(6, seed=11)):
            p = tmp_path / f"b{i}.wav"
            sf.write(str(p), clip, 16000)
            paths.append(p)

        one_by_one = [scorer.predict(p)["mos"] for p in paths]
        batched = [r["mos"] for r in scorer.predict_batch(paths, batch_size=6)]

        for a, b in zip(one_by_one, batched):
            assert abs(a - b) < 1e-3, f"{one_by_one} != {batched}"

    def test_unreadable_file_does_not_stall_the_stream(self, tmp_path):
        """A corrupt file must be skipped, not block every file after it."""
        scorer = whisqa.WhiSQA("single")
        clips = _make_varied_audio(4, seed=21)

        paths = []
        for i, clip in enumerate(clips):
            p = tmp_path / f"d{i}.wav"
            sf.write(str(p), clip, 16000)
            paths.append(p)

        bad = tmp_path / "d1_broken.wav"
        bad.write_bytes(b"RIFF____WAVEjunk not really audio")
        paths.insert(1, bad)

        results = scorer.predict_batch(paths, batch_size=2)
        files = [r["file"] for r in results]
        assert str(bad) not in files
        assert files == [str(p) for p in paths if p != bad]

    def test_predict_batch_preserves_order(self, tmp_path):
        scorer = whisqa.WhiSQA("single")
        paths = []
        for i, clip in enumerate(_make_varied_audio(5, seed=12)):
            p = tmp_path / f"c{i}.wav"
            sf.write(str(p), clip, 16000)
            paths.append(p)

        results = scorer.predict_batch(paths, batch_size=2)
        assert [r["file"] for r in results] == [str(p) for p in paths]
