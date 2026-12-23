# Pocket TTS bundle: how it was built

Published at https://huggingface.co/0utsideness/pocket-tts-onnx-q4 (pin a commit sha in the app).

Run from a scratch directory outside the repo; `S=/path/to/stt/scripts/pocket`, `M=/path/to/int8/bundle`
(Vincweb/pocket-tts-english-onnx, also `spike/pocket/model`). `venv/Scripts/python` is `venv/bin/python`
off Windows.

```sh
python -m venv --system-site-packages venv
venv/Scripts/python -m pip install pocket-tts==3.3.0 "onnx>=1.17" "onnxruntime>=1.22" onnx_ir openai-whisper -U numba
export PYTHONUTF8=1
venv/Scripts/python $S/export_onnx.py english fp32                 # fp32 graphs (pocket-tts 3.3.0 pins weights e7205b6)
venv/Scripts/python $S/quantize_q4.py fp32 q4                       # 4-bit, block 64
venv/Scripts/python $S/make_bundle.py $M q4 bundle
venv/Scripts/python $S/check.py wav int8=$M q4=bundle               # Whisper WER gate, writes wavs
npm i onnxruntime-web@1.31.1 && node $S/smoke.mjs bundle node_modules/onnxruntime-web
venv/Scripts/python $S/upload.py bundle                             # prints the commit sha
```

`export_onnx.py`, `quantize.py` (int8), `prepare_repo.py` and `generate_onnx.py` come from the Vincweb repo;
only `export_onnx.py` is changed (it forces the non-cloning weights).

## Why two model sets

WebGPU cannot run the int8 ops, and ONNX Runtime Web's wasm kernels for 4-bit MatMulNBits are slow
(backbone step, desktop, 80 ms of audio per step: 1 thread 128 ms vs 17 ms int8; 4 threads 48 ms vs 9 ms).
So `manifest.models` is q4 for WebGPU and `manifest.models_wasm` is int8 for the CPU fallback.
