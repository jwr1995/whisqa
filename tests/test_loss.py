"""
Tests for the differentiable WhiSQA loss.

Unit tests need ``openai-whisper`` (for the Mel front end) but no network:
the end-to-end test builds the real WhiSQA architecture with a randomly
initialised Whisper encoder. Integration tests use the real weights.
"""
import numpy as np
import pytest
import soundfile as sf
import torch
from torch import nn

pytest.importorskip("whisper")

import whisqa
from whisqa import WhiSQALoss, whisper_log_mel
from whisqa._models.whisper_wrapper import log_mel_spectrogram, pad_or_trim


def _speechlike(batch=2, seconds=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    return 0.1 * torch.randn(batch, int(16000 * seconds), generator=g)


# ---------------------------------------------------------------------------
# Feature front end
# ---------------------------------------------------------------------------

class TestWhisperLogMel:
    def test_shape(self):
        assert whisper_log_mel(_speechlike(3)).shape == (3, 80, 3000)

    def test_1d_input(self):
        assert whisper_log_mel(torch.zeros(16000)).shape == (1, 80, 3000)

    def test_bad_ndim_raises(self):
        with pytest.raises(ValueError, match="shape"):
            whisper_log_mel(torch.zeros(1, 1, 16000))

    def test_matches_inference_features(self):
        """The openai-whisper port matches the features WhiSQA uses at inference."""
        x = _speechlike(2)
        ours = whisper_log_mel(x)
        for i in range(2):
            ref = log_mel_spectrogram(pad_or_trim(x[i]))
            torch.testing.assert_close(ours[i], ref, rtol=1e-5, atol=1e-5)

    def test_items_are_independent_of_batch(self):
        """Dynamic-range clamp is per item, not across the batch."""
        quiet = _speechlike(1, seed=1) * 1e-3
        loud = _speechlike(1, seed=2)
        batched = whisper_log_mel(torch.cat([quiet, loud]))
        torch.testing.assert_close(batched[0], whisper_log_mel(quiet)[0])

    def test_trims_long_audio(self):
        assert whisper_log_mel(torch.zeros(1, 16000 * 31)).shape == (1, 80, 3000)

    def test_differentiable(self):
        x = _speechlike(2).requires_grad_(True)
        whisper_log_mel(x).sum().backward()
        assert x.grad is not None
        assert torch.isfinite(x.grad).all()
        assert x.grad.abs().sum() > 0


# ---------------------------------------------------------------------------
# Loss wrapper (tiny stand-in model)
# ---------------------------------------------------------------------------

class _TinyModel(nn.Module):
    """Mimics the predictors' forward_mel output shapes."""

    def __init__(self, n_out=1):
        super().__init__()
        self.proj = nn.Linear(80, n_out)
        self.drop = nn.Dropout(0.5)
        self.n_out = n_out

    def forward_mel(self, mel):
        s = torch.sigmoid(self.proj(self.drop(mel.mean(-1))))  # (B, n_out)
        return s if self.n_out == 1 else s.unsqueeze(-1)       # (B,1) | (B,5,1)


class TestWhiSQALossWrapper:
    def test_scalar_loss_and_grad(self):
        crit = WhiSQALoss(model=_TinyModel())
        x = _speechlike(2).requires_grad_(True)
        loss = crit(x)
        assert loss.ndim == 0
        assert 0.0 <= loss.item() <= 1.0
        loss.backward()
        assert x.grad.abs().sum() > 0

    def test_model_is_frozen(self):
        crit = WhiSQALoss(model=_TinyModel())
        assert not any(p.requires_grad for p in crit.parameters())

    def test_stays_in_eval_after_train(self):
        crit = WhiSQALoss(model=_TinyModel())
        crit.train()
        assert not crit.model.training
        x = _speechlike(1)
        assert crit(x) == crit(x)  # no dropout randomness

    def test_reduction_none(self):
        crit = WhiSQALoss(model=_TinyModel(), reduction="none")
        assert crit(_speechlike(3)).shape == (3,)

    def test_reduction_sum(self):
        x = _speechlike(3)
        none = WhiSQALoss(model=_TinyModel(), reduction="none")
        summed = WhiSQALoss(model=none.model, reduction="sum")
        torch.testing.assert_close(summed(x), none(x).sum())

    def test_bad_reduction_raises(self):
        with pytest.raises(ValueError, match="reduction"):
            WhiSQALoss(model=_TinyModel(), reduction="max")

    def test_multi_scores_shape(self):
        crit = WhiSQALoss(model=_TinyModel(5))
        assert crit.scores(_speechlike(2)).shape == (2, 5)

    def test_multi_weights(self):
        crit = WhiSQALoss(model=_TinyModel(5), weights=[1, 0, 0, 0, 0], reduction="none")
        x = _speechlike(2)
        torch.testing.assert_close(crit(x), 1 - crit.scores(x)[:, 0])

    def test_bad_weights_raise(self):
        with pytest.raises(ValueError, match="5 elements"):
            WhiSQALoss(model=_TinyModel(5), weights=[1, 1])

    def test_resamples_input(self):
        crit = WhiSQALoss(model=_TinyModel(), sample_rate=8000)
        x = torch.randn(1, 8000, requires_grad=True)
        crit(x).backward()
        assert x.grad.shape == x.shape


# ---------------------------------------------------------------------------
# Real WhiSQA architecture, random Whisper weights (no download)
# ---------------------------------------------------------------------------

@pytest.fixture
def random_whisper(monkeypatch):
    from transformers import WhisperConfig, WhisperModel

    # d_model=768 and 12 layers match whisper-small (head expects 768 x 13);
    # the rest is shrunk to keep the test fast.
    cfg = WhisperConfig(
        d_model=768, encoder_layers=12, encoder_attention_heads=4,
        encoder_ffn_dim=256, decoder_layers=1, decoder_attention_heads=4,
        decoder_ffn_dim=256, num_mel_bins=80, max_source_positions=1500,
    )

    def fake_from_pretrained(*args, torch_dtype=None, **kwargs):
        return WhisperModel(cfg).to(torch_dtype or torch.float32)

    monkeypatch.setattr(WhisperModel, "from_pretrained", fake_from_pretrained)


@pytest.mark.parametrize("model_type", ["single", "multi"])
def test_end_to_end_gradient(random_whisper, model_type):
    torch.manual_seed(0)
    model = whisqa.load_model(model_type, dtype=torch.float32).cpu()
    crit = WhiSQALoss(model=model)
    x = _speechlike(1).requires_grad_(True)
    loss = crit(x)
    loss.backward()
    assert torch.isfinite(loss)
    assert torch.isfinite(x.grad).all()
    assert x.grad.abs().sum() > 0


def test_forward_mel_matches_forward(random_whisper):
    """forward_mel(whisper_log_mel(x)) == forward(x): same features, same scores."""
    torch.manual_seed(0)
    model = whisqa.load_model("single", dtype=torch.float32).cpu()
    model.feat_extract.device = "cpu"
    x = _speechlike(1)
    with torch.no_grad():
        torch.testing.assert_close(
            model.forward_mel(whisper_log_mel(x)), model(x), rtol=1e-4, atol=1e-4
        )


# ---------------------------------------------------------------------------
# Integration — real weights
# ---------------------------------------------------------------------------

@pytest.mark.integration
class TestLossIntegration:
    def test_loss_matches_predict(self, clean_wav):
        crit = WhiSQALoss()
        audio, _ = sf.read(str(clean_wav), dtype="float32")
        x = torch.from_numpy(audio).unsqueeze(0)
        mos_loss = 5 * (1 - crit(x).item())
        mos_pred = whisqa.predict(x, sample_rate=16000, model=crit.model)["mos"]
        assert mos_loss == pytest.approx(mos_pred, abs=1e-3)

    def test_noisy_has_higher_loss(self, clean_wav, noisy_wav):
        crit = WhiSQALoss()
        clean = torch.from_numpy(sf.read(str(clean_wav), dtype="float32")[0])
        noisy = torch.from_numpy(sf.read(str(noisy_wav), dtype="float32")[0])
        assert crit(noisy.unsqueeze(0)) > crit(clean.unsqueeze(0))

    def test_gradient_is_finite(self, noisy_wav):
        crit = WhiSQALoss()
        x = torch.from_numpy(sf.read(str(noisy_wav), dtype="float32")[0])
        x = x.unsqueeze(0).requires_grad_(True)
        crit(x).backward()
        assert torch.isfinite(x.grad).all()
        assert x.grad.abs().sum() > 0
