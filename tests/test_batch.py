"""
Batch-equivalence regression tests.

The whole point of batching this model is that a score must not depend on how
the work was divided into batches. These tests are the gate: they score the
same audio at several batch sizes and in several batch *compositions* and
require the results to match. They are marked ``integration`` because they
need the real Whisper encoder.

Two distinct hazards are guarded here, and they have different signatures and
different tolerances.

**1. Batch-composition dependence — a correctness bug, guarded exactly.**
``log_mel_spectrogram`` used to apply its -80 dB floor with a scalar
``log_spec.max()`` over the whole tensor. At batch=1 that is per-item and
matches OpenAI Whisper; at batch=N the floor was set by the loudest file in
the batch. Measured on this branch, reverting the fix moves a single file's
score by up to **1.2e-1** (0.6 MOS) purely by changing its neighbours. With
the ``amax(dim=(-2,-1))`` fix in place the same probe is **bit-identical**
across every composition tried, on both GPUs. So this is asserted at 1e-6 —
five orders of magnitude below the bug it is there to catch.

**2. Batch-size-dependent arithmetic — floating-point noise, bounded.**
Different batch sizes can select different kernels, so reductions happen in a
different order. This is bounded, not eliminated, and the bound depends on the
encoder dtype; see ``_BATCH_SIZE_ATOL`` for the derivation. Note that this is
*not* composition dependence: at a fixed batch size the answer is exact
regardless of which files share the batch, which is what test 1 checks.

The residue is small-batch-only, and the two cards get there differently:

* **Ampere** — entirely upstream of the encoder. ``torch.stft`` takes a
  different path for a batch of one than for a batch of two or more, so the
  float32 log-mel differs by up to 2.4e-7 (one float32 ulp at its ~1.4
  magnitude) between ``B=1`` and ``B>=2``. Given identical mel the encoder is
  bit-identical at every batch size, in float16 and bfloat16 alike — that is
  what ``_exact_reduction`` buys, and it is asserted below.
* **Turing** — the opposite. The mel is bit-identical at every batch size
  including one; the memory-efficient SDPA kernel restructures its reduction
  for a small batch dimension, so ``B=1`` and ``B=2`` differ from ``B>=4``.

From ``B=4`` up both cards agree to 6.0e-8, i.e. float32 head noise.
"""
import numpy as np
import pytest
import soundfile as sf
import torch

import whisqa
from whisqa._models.whisper_wrapper import (
    N_SAMPLES,
    _attention_ctx,
    _exact_reduction,
    log_mel_spectrogram,
    pad_or_trim,
)

# --------------------------------------------------------------------------- #
# Tolerances
# --------------------------------------------------------------------------- #

# Same file, same batch size, different neighbours. This must be exact: the
# per-item mel floor makes each item's features independent of the rest of the
# batch, and every kernel below it sees the same shapes. Measured spread over
# 8 randomised compositions (neighbour levels spanning 10^-3..10^2, probe at a
# randomised position in the batch): 0.0 on both the RTX 3090 (bf16) and the
# RTX 2080 Ti (fp16). 1e-6 is a token allowance, not a fitted value.
_COMPOSITION_ATOL = 1e-6

# Same file, *different* batch size. Bounded per encoder dtype:
#
#   float32   — measured worst pair over B in {1,2,4,8,16}: 1.7e-6 (RTX 3090,
#               32 real 30 s files).
#   bfloat16  — 6.0e-08 (RTX 3090). ``_exact_reduction`` in
#               ``whisqa._models.whisper_wrapper`` pins cuBLAS split-K partial
#               sums to float32, which makes the encoder bit-identical at every
#               batch size, so all that is left is the float32 head reducing
#               over the batch dimension. Without that guard the same figure is
#               5.8e-4. bf16 also happens to be too coarse to resolve the
#               front-end difference below, which is why it looks exact.
#   float16   — 1.4e-04 (RTX 2080 Ti, sm_75) and 6.2e-05 (RTX 3090, sm_86).
#               **Ampere is not materially tighter than Turing here, and on
#               Ampere the reason is not the attention kernel at all.** With
#               ``_exact_reduction`` in force the fp16 encoder is bit-identical
#               across batch sizes on sm_86 given identical input; what leaks
#               there is ``torch.stft``, which takes a different path at ``B=1``
#               and moves the float32 log-mel by one float32 ulp. fp16 has the
#               resolution to carry that into the encoder (bf16 rounds it away)
#               and 12 layers amplify it. Turing has the mirror image: its mel
#               is exact at every batch size, and its memory-efficient SDPA
#               kernel restructures its reduction for a small batch dimension,
#               so ``B=1`` and ``B=2`` differ from ``B>=4`` and cannot be
#               pinned. Only ``B<=2`` is affected on either card.
#
#               The bound stays at one fp16 ulp at the observed output
#               magnitude — eps(fp16) = 2**-10 = 9.77e-4, scores sit around
#               0.3, so 9.77e-4 * 0.3 = 2.9e-4 — i.e. "the two answers are
#               within one representable fp16 step of each other", which is the
#               tightest claim fp16 supports. Tightening it to the 6.2e-5
#               observed on Ampere would be calibrating below the dtype's own
#               resolution, which is the mistake this file has made before.
#
# Every one of these is at least two orders of magnitude below the ~1e-1 that
# the batch-composition bug produced, so the fp16 bound does not blind the
# gate to the bug it exists to catch.
_BATCH_SIZE_ATOL = {
    torch.float32: 1e-5,
    torch.bfloat16: 1e-5,
    torch.float16: 3e-4,
}


def batch_size_atol(model) -> float:
    """Batch-size tolerance for *model*, keyed on its encoder dtype."""
    return _BATCH_SIZE_ATOL[model.feat_extract.dtype]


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
        [
            pad_or_trim(
                torch.from_numpy(np.ascontiguousarray(c, dtype=np.float32)),
                length=N_SAMPLES,
            )
            for c in clips
        ]
    ).to(device)


def _score(model, clips, batch_size):
    """Score *clips* in chunks of *batch_size*, returned in input order."""
    device = next(model.parameters()).device
    batch = _stack(clips, device)
    with torch.inference_mode():
        return torch.cat(
            [model(batch[i : i + batch_size]) for i in range(0, len(clips), batch_size)]
        ).flatten().float()


@pytest.mark.integration
class TestBatchComposition:
    """The gate. A score must not depend on which files share its batch."""

    def test_composition_does_not_change_a_score(self, batch_model):
        """One probe file, fixed batch size, eight different sets of neighbours.

        Neighbour levels span five orders of magnitude and the probe sits at a
        different position in the batch each time. This is the exact signature
        of the mel-floor bug: it moves the probe's score when the neighbours
        change, whereas reduction-order noise does not.
        """
        probe = _make_varied_audio(1, seed=99)[0]
        pool = _make_varied_audio(30, seed=7)
        rng = np.random.default_rng(3)

        scores = []
        for _ in range(8):
            idx = rng.choice(len(pool), 7, replace=False)
            scale = float(10.0 ** rng.uniform(-3, 2))
            items = [probe] + [pool[i] * scale for i in idx]
            order = rng.permutation(8)
            s = _score(batch_model, [items[i] for i in order], 8)
            scores.append(s[int(np.argsort(order)[0])].item())

        spread = max(scores) - min(scores)
        assert spread < _COMPOSITION_ATOL, (
            f"the same file scored {scores} depending only on which files "
            f"shared its batch (spread {spread:.3e}); batch composition must "
            "not affect a score"
        )

    def test_composition_does_not_change_a_score_loud_vs_quiet(self, batch_model):
        """The narrow, deterministic version of the above."""
        clips = _make_varied_audio(8, seed=3)
        probe = clips[0]

        loud = _score(batch_model, [probe] + [c * 8.0 for c in clips[1:4]], 4)[0]
        quiet = _score(batch_model, [probe] + [c * 0.01 for c in clips[1:4]], 4)[0]

        assert abs(loud.item() - quiet.item()) < _COMPOSITION_ATOL, (
            f"same file scored {loud.item()} among loud neighbours but "
            f"{quiet.item()} among quiet ones"
        )


@pytest.mark.integration
class TestBatchSizeEquivalence:
    """Scores must be invariant to batch size, to within the dtype's precision."""

    def test_batch8_matches_batch1_synthetic(self, batch_model):
        clips = _make_varied_audio(8)
        one = _score(batch_model, clips, 1)
        eight = _score(batch_model, clips, 8)

        atol = batch_size_atol(batch_model)
        assert torch.allclose(one, eight, atol=atol, rtol=0), (
            f"batch=1 {one.tolist()} != batch=8 {eight.tolist()} "
            f"(max diff {(one - eight).abs().max().item():.3e}, atol {atol:.1e})"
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

        clips = [sf.read(str(p), dtype="float32")[0] for p in paths]
        one = _score(batch_model, clips, 1)
        eight = _score(batch_model, clips, 8)

        atol = batch_size_atol(batch_model)
        assert torch.allclose(one, eight, atol=atol, rtol=0), (
            f"max diff {(one - eight).abs().max().item():.3e}, atol {atol:.1e}"
        )

    @pytest.mark.parametrize("bs", [2, 4, 16])
    def test_various_batch_sizes(self, batch_model, bs):
        clips = _make_varied_audio(bs, seed=bs)
        one = _score(batch_model, clips, 1)
        many = _score(batch_model, clips, bs)

        atol = batch_size_atol(batch_model)
        assert torch.allclose(one, many, atol=atol, rtol=0), (
            f"max diff {(one - many).abs().max().item():.3e}, atol {atol:.1e}"
        )

    def test_encoder_is_bit_exact_across_batch_sizes(self, batch_model):
        """The direct regression test for ``_exact_reduction``.

        With cuBLAS left to accumulate split-K partial sums in the input dtype,
        a batch of 1 takes a split-K GEMV and a batch of 4 does not, so the two
        disagree — by 2.0e-2 RMS-relative at the last hidden state in bf16,
        which is what leaked 5.8e-4 (~0.004 MOS) into the score. Pinned to
        float32 accumulation the encoder is bit-identical, in float16 as well
        as bfloat16.

        The mel is computed **once** and sliced, so this isolates the encoder.
        Feeding it from the waveform instead would fold in the front end, whose
        ``B=1`` path differs by one float32 ulp
        (``test_mel_frontend_is_exact_for_every_batch_size_above_one``) — an
        effect fp16 is fine enough to resolve and bf16 is not. An earlier
        version of this test did exactly that and passed only because the
        probe item it happened to look at was one of the unaffected ones: at
        ``seed=0`` and ``seed=6`` the same assertion fails in fp16.

        Skipped below sm_80: on Turing the memory-efficient SDPA kernel also
        varies its reduction with the batch dimension and cannot be pinned.
        """
        device = next(batch_model.parameters()).device
        if device.type != "cuda" or torch.cuda.get_device_capability(device)[0] < 8:
            pytest.skip("bit-exactness across batch sizes needs sm_80 or newer")

        encoder = batch_model.feat_extract
        batch = _stack(_make_varied_audio(4, seed=0), device)

        def hidden(mel):
            with _attention_ctx(device), _exact_reduction(device):
                return encoder.model(
                    input_features=mel, return_dict=True, output_hidden_states=True
                ).hidden_states

        with torch.inference_mode():
            mel = log_mel_spectrogram(batch).to(encoder.dtype)
            four = hidden(mel)
            # every item, not just the first: the effect this guards against
            # does not hit every item in a batch, so a single probe can miss it
            for item in range(4):
                one = hidden(mel[item : item + 1])
                for i, (a, b) in enumerate(zip(one, four)):
                    assert torch.equal(a[0], b[item]), (
                        f"encoder hidden state {i} of item {item} differs "
                        f"between batch=1 and batch=4 by "
                        f"{(a[0].float() - b[item].float()).abs().max().item():.3e} "
                        f"on bit-identical input; _exact_reduction is not "
                        f"holding in {encoder.dtype}"
                    )

    def test_mel_frontend_is_exact_for_every_batch_size_above_one(self, batch_model):
        """Locate the front end's contribution to the batch-size spread, and bound it.

        On sm_86 ``torch.stft`` takes a different path for a batch of one, so
        the float32 log-mel of a file scored alone differs from the same file
        scored in company. Every batch size *above* one agrees bit-for-bit, so
        a corpus run at a fixed batch size is unaffected; only the comparison
        against ``predict()`` (which is always B=1) sees it. On sm_75 even
        ``B=1`` is bit-identical and this test is trivially satisfied — there
        the small-batch spread comes from the attention kernel instead.

        The ``B=1`` case is bounded at one float32 ulp of the mel's own
        magnitude (~1.4, so 2**-23 * 2 = 2.4e-7) rather than asserted exact,
        because it is a property of the stft kernel, not of this package. It is
        upstream of the encoder dtype and applies to float32 runs too — fp16
        merely has the resolution to carry it forward where bf16 rounds it away.
        """
        device = next(batch_model.parameters()).device
        if device.type != "cuda":
            pytest.skip("measured against the CUDA stft path")

        batch = _stack(_make_varied_audio(8, seed=0), device)
        with torch.inference_mode():
            eight = log_mel_spectrogram(batch)
            for b in (2, 4):
                for start in range(0, 8, b):
                    chunk = log_mel_spectrogram(batch[start : start + b])
                    for j in range(b):
                        assert torch.equal(chunk[j], eight[start + j]), (
                            f"float32 log-mel of item {start + j} differs between "
                            f"batch={b} and batch=8 by "
                            f"{(chunk[j] - eight[start + j]).abs().max().item():.3e}; "
                            "only batch=1 is expected to differ"
                        )
            solo = torch.cat([log_mel_spectrogram(batch[i : i + 1]) for i in range(8)])

        dev = (solo - eight).abs().max().item()
        assert dev < 1e-6, (
            f"batch=1 log-mel is {dev:.3e} from the batched one — expected at "
            "most one float32 ulp (2.4e-7) at the mel's ~1.4 magnitude"
        )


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

        # Both APIs round to 4 dp on the MOS (x5) scale, so the floor here is
        # 1e-4 regardless of arithmetic; batch_size_atol * 5 is the arithmetic
        # part.
        atol = max(1e-4, batch_size_atol(scorer.model) * 5)
        for a, b in zip(one_by_one, batched):
            assert abs(a - b) <= atol, f"{one_by_one} != {batched} (atol {atol:.1e})"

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
