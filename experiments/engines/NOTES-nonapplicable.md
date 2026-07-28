# Engines that were ruled out without benchmarking, and why

Evidence collected for the write-up; the conclusions are folded into
`README.md`.

## vLLM — not applicable

vLLM is a serving stack for **autoregressive decoding**. Everything that makes
it fast — paged KV-cache attention, continuous batching, chunked prefill,
speculative decoding, prefix caching — exists to manage a growing KV cache
across many sequences generating tokens at different rates. WhiSQA has no
decoder, no tokens, no KV cache and no variable-length generation: it is one
fixed-size forward pass of an encoder producing a single scalar. None of
vLLM's machinery has anything to act on.

vLLM *does* ship a Whisper implementation
(`vllm/model_executor/models/whisper.py`), but it is
`WhisperForConditionalGeneration` for the transcription endpoint. Its
`WhisperEncoder.forward` returns a single tensor:

```python
for encoder_layer in self.layers:
    hidden_states = encoder_layer(hidden_states)
hidden_states = self.layer_norm(hidden_states)
return hidden_states
```

The per-layer states are overwritten, exactly as in every other engine
surveyed here, and the only public entry points are `generate()` /
transcription and the pooling API — neither of which can return 13 states.
Serving WhiSQA on vLLM would mean writing a new vLLM model class *and* a
pooler, to get an encoder forward pass that PyTorch already does in one line.

## TensorRT-LLM — not applicable, same reason

TensorRT-LLM is TensorRT plus LLM-specific plugins: paged KV cache, in-flight
batching, attention plugins parameterised by past-sequence-length, and
decoding runtimes. Its Whisper example builds two engines (encoder + decoder)
and drives them through a generation loop. For WhiSQA only the encoder engine
would be used, and that is exactly what plain TensorRT already gives — with
none of TensorRT-LLM's build-time complexity or its much heavier install.
There is no measurement to make: the correct comparison is "TensorRT", which
*is* benchmarked here.

## BetterTransformer — superseded, not a separate option

`optimum.bettertransformer` is deprecated and refuses to run against modern
`transformers`. Its entire contribution was replacing the hand-written
attention with `torch.nn.functional.scaled_dot_product_attention`, which
`transformers` now does natively (`attn_implementation="sdpa"`, the default).
The "sdpa" row in the attention sweep *is* the BetterTransformer result.

## FlashAttention-2 (the `flash-attn` package)

Requires sm_80+, so it can never cover the 2080 Ti. On the 3090 it competes
with PyTorch's built-in SDPA flash backend, which is already in use. Both are
covered by the attention sweep (`bench_attn.py`).
