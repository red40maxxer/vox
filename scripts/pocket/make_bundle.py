"""Assemble the folder that gets uploaded.

usage: make_bundle.py INT8_BUNDLE_DIR Q4_DIR OUT_DIR
INT8_BUNDLE_DIR is Vincweb/pocket-tts-english-onnx (manifest, tokenizer, embeddings, voice, int8 graphs).
"""
import json
import shutil
import sys
from pathlib import Path

base, q4, out = map(Path, sys.argv[1:4])
(out / "voices").mkdir(parents=True, exist_ok=True)
man = json.loads((base / "manifest.json").read_text())
wasm = man["models"]
man["models"] = {k: f"{k}_q4.onnx" for k in wasm}
man["models_wasm"] = wasm
man["quant"] = {
    "models": "4-bit MatMulNBits, block 64, symmetric, fp16 scales, int8 conv weights (for webgpu)",
    "models_wasm": "dynamic int8 MatMul/Gemm (for wasm CPU; does not run on webgpu)",
}
for name in man["models"].values():
    shutil.copy(q4 / name, out / name)
for name in [*wasm.values(), "text_embeddings.f16", man["tokenizer"], *(v["file"] for v in man["voices"].values())]:
    shutil.copy(base / name, out / name)
(out / "manifest.json").write_text(json.dumps(man, indent=1, ensure_ascii=False), encoding="utf-8")
shutil.copy(Path(__file__).with_name("MODEL_CARD.md"), out / "README.md")
for path in sorted(out.rglob("*")):
    if path.is_file():
        print(f"{path.relative_to(out).as_posix():32s} {path.stat().st_size:>11,d}")
