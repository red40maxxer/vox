---
license: cc-by-4.0
language:
- en
base_model:
- kyutai/pocket-tts
pipeline_tag: text-to-speech
library_name: onnxruntime
tags:
- tts
- onnx
- onnxruntime-web
- pocket-tts
---

# Pocket TTS English: 4-bit ONNX for the browser

A format conversion of [Kyutai](https://kyutai.org/)'s [Pocket TTS](https://github.com/kyutai-labs/pocket-tts)
English model (6 layers), not a new model. Weights:
`hf://kyutai/pocket-tts-without-voice-cloning/languages/english/model.safetensors@e7205b6ee50e654a5ea19f0e9df2b0813b05e921`.

| Files | For | Scheme |
| --- | --- | --- |
| `*_q4.onnx` (`manifest.models`) | WebGPU | 4-bit MatMulNBits (block 64, symmetric), fp16 scales, int8 conv weights; ~54 MB |
| `*_int8.onnx` (`manifest.models_wasm`) | WASM CPU | dynamic int8, unchanged from [Vincweb/pocket-tts-english-onnx](https://huggingface.co/Vincweb/pocket-tts-english-onnx); ~109 MB |

Both sets have identical inputs and outputs. A client downloads one of them, plus `text_embeddings.f16`,
`tokenizer.json` and a voice. The q4 set also runs on WASM, but its MatMulNBits kernels are several times
slower there than int8, so use int8 on CPU.

`voices/alba.f16` is a predefined voice stored as the flow LM's key/value cache. **Voice cloning is not
included**: these weights cannot encode new voices.

## License and attribution

- Model weights: *Pocket TTS by Kyutai*, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). These
  files are an adaptation (ONNX conversion and quantization) under the same license.
- Alba voice (`kyutai/tts-voices/alba-mackenna/casual.wav`): recorded by Alba McKenna, CC BY 4.0. Credit
  Alba McKenna when you use it.
- Export scripts and int8 files based on Vincweb/pocket-tts-english-onnx.

Kyutai's terms apply: no voice impersonation or cloning without consent, no deceptive content, no presenting
generated speech as a genuine recording of a real person. See the
[Pocket TTS model card](https://huggingface.co/kyutai/pocket-tts).
