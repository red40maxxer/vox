# Source: hf://Vincweb/pocket-tts-english-onnx export/prepare_repo.py (CC BY 4.0 repo), copied into VOX.
import json
import shutil
import sys
from pathlib import Path

import numpy as np
from huggingface_hub import hf_hub_download
from safetensors import safe_open

from pocket_tts.utils.config import load_config
from pocket_tts.utils.utils import _ORIGINS_OF_PREDEFINED_VOICES, get_predefined_voice

LANGUAGE, BUNDLE, OUT, VOICE = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4]
CONFIG = Path(__file__).resolve().parent.parent / "ptts-src" / "pocket_tts" / "config" / f"{LANGUAGE}.yaml"
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "voices").mkdir(exist_ok=True)
(OUT / "export").mkdir(exist_ok=True)

config = load_config(str(CONFIG))


def hf_file(uri: str) -> str:
    path, revision = uri.removeprefix("hf://").split("@")
    owner, repo, *rest = path.split("/")
    return hf_hub_download(f"{owner}/{repo}", "/".join(rest), revision=revision)


for name in ["flow_lm_main_int8.onnx", "flow_lm_flow_int8.onnx", "mimi_decoder_int8.onnx", "text_embeddings.f16"]:
    shutil.copy(BUNDLE / name, OUT / name)
shutil.copy(hf_file(str(config.flow_lm.lookup_table.tokenizer_path)), OUT / "tokenizer.json")

manifest = json.loads((BUNDLE / "manifest.json").read_text())
voice_path = hf_file(get_predefined_voice(LANGUAGE, VOICE))
parts, offsets = [], []
with safe_open(voice_path, framework="np") as handle:
    for layer in manifest["flow_layers"]:
        offset = int(handle.get_tensor(f"{layer['name']}/offset").reshape(-1)[0])
        parts.append(handle.get_tensor(f"{layer['name']}/cache")[:, :, :offset].astype(np.float16).ravel())
        offsets.append(offset)
np.concatenate(parts).tofile(OUT / "voices" / f"{VOICE}.f16")

manifest.update(
    {
        "format": "volume-board/pocket-tts-onnx@1",
        "models": {
            "flow_lm_main": "flow_lm_main_int8.onnx",
            "flow_lm_flow": "flow_lm_flow_int8.onnx",
            "mimi_decoder": "mimi_decoder_int8.onnx",
        },
        "tokenizer": "tokenizer.json",
        "append_terminal_punctuation": bool(config.append_terminal_punctuation),
        "capitalize_first_letter": bool(config.capitalize_first_letter),
        "max_tokens_per_chunk": 50,
        "default_voice": VOICE,
        "voices": {VOICE: {"file": f"voices/{VOICE}.f16", "dtype": "float16", "offsets": offsets, "origin": _ORIGINS_OF_PREDEFINED_VOICES.get(VOICE)}},
        "source": {
            "weights": str(config.weights_path_without_voice_cloning),
            "tokenizer": str(config.flow_lm.lookup_table.tokenizer_path),
            "voice": get_predefined_voice(LANGUAGE, VOICE),
        },
    }
)
(OUT / "manifest.json").write_text(json.dumps(manifest, indent=1, ensure_ascii=False))

here = Path(__file__).resolve().parent
for script in ["export_onnx.py", "quantize.py", "generate_onnx.py", "prepare_repo.py"]:
    shutil.copy(here / script, OUT / "export" / script)

sizes = {path.relative_to(OUT).as_posix(): path.stat().st_size for path in OUT.rglob("*") if path.is_file()}
print(json.dumps({key: round(value / 1e6, 2) for key, value in sizes.items()}, indent=1))
