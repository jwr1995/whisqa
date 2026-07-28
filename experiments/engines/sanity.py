"""
Sanity check: the decomposed Frontend/Encoder/Head pipeline must reproduce
the shipped ``SingleHeadPredictor.forward`` exactly at batch size 1 (the only
batch size the shipped ``predict()`` ever uses).

Also prints the encoder shapes the whole exercise depends on, and quantifies
the batch-dependence of the shipped mel front-end.

    python experiments/engines/sanity.py
"""
from __future__ import annotations

import sys

import torch

from common import EncoderStack13, Frontend, Pipeline, build_parts, load_audio_batch


def main() -> int:
    device = "cuda:0"
    torch.manual_seed(0)
    model, frontend, hf_enc, head, w = build_parts("single", device)
    enc = EncoderStack13(hf_enc).eval()
    pipe = Pipeline(frontend, enc, head, w)

    wav = load_audio_batch(4, device)

    # --- batch-1 equivalence: must be exact ---
    devs = []
    for i in range(wav.shape[0]):
        one = wav[i : i + 1]
        with torch.no_grad():
            ref = model(one).float().cpu()
        got = pipe(one).float().cpu()
        devs.append((ref - got).abs().max().item())
    worst = max(devs)
    print(f"batch-1 decomposition max abs deviation: {worst:.3e}")

    # --- shapes ---
    with torch.no_grad():
        mel = frontend(wav)
        states = hf_enc(input_features=mel, return_dict=True, output_hidden_states=True)
    print("mel shape        :", tuple(mel.shape))
    print("n hidden states  :", len(states.hidden_states))
    print("hidden state[0]  :", tuple(states.hidden_states[0].shape))
    print("last_hidden_state:", tuple(states.last_hidden_state.shape))
    print("hidden_states[-1] is last_hidden_state:",
          torch.equal(states.hidden_states[-1], states.last_hidden_state))
    print("layer weights (softmaxed):", [round(x, 4) for x in w.cpu().tolist()])

    # --- shipped front-end is batch-dependent ---
    shipped_fe = Frontend(device, per_item_max=False).to(device)
    shipped_pipe = Pipeline(shipped_fe, enc, head, w)
    with torch.no_grad():
        grouped = shipped_pipe(wav).float().cpu().ravel() * 5
        alone = torch.cat([shipped_pipe(wav[i:i + 1]) for i in range(4)]).float().cpu().ravel() * 5
    print()
    print("shipped global-max mel, scored as a batch of 4:", [round(x, 4) for x in grouped.tolist()])
    print("shipped global-max mel, scored one at a time  :", [round(x, 4) for x in alone.tolist()])
    print(f"  -> batch-size-induced MOS shift up to {(grouped - alone).abs().max():.4f}")

    if worst > 1e-5:
        print("FAIL: decomposition does not match the shipped model")
        return 1
    print("OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
