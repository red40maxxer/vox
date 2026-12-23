# Source: hf://Vincweb/pocket-tts-english-onnx export/generate_onnx.py (CC BY 4.0 repo), copied into VOX.
import json
import math
import os
import sys
import time
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from safetensors import safe_open
from tokenizers import Tokenizer

from pocket_tts.models.text_chunking import prepare_text_prompt

BUNDLE = Path(sys.argv[1])
SUFFIX = sys.argv[2] if len(sys.argv) > 2 else ""
VOICE = sys.argv[3]
TOKENIZER = sys.argv[4]
TEXT = os.environ.get("TEXT", "Bonjour, je suis l'assistant du board. Le ticket quarante-huit est en cours de revue.")
OUT = os.environ.get("OUT", "onnx.wav")
THREADS = int(os.environ.get("THREADS", "1"))
SEED = int(os.environ.get("SEED", "0"))

manifest = json.loads((BUNDLE / "manifest.json").read_text())
options = ort.SessionOptions()
options.intra_op_num_threads = THREADS
options.inter_op_num_threads = 1


def session(name):
    path = BUNDLE / f"{name}{SUFFIX}.onnx"
    if not path.exists():
        path = BUNDLE / f"{name}.onnx"
    return ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])


main, flow, decoder = session("flow_lm_main"), session("flow_lm_flow"), session("mimi_decoder")
table = np.fromfile(BUNDLE / "text_embeddings.f16", dtype=np.float16).reshape(
    manifest["text_embeddings"]["rows"], manifest["text_embeddings"]["dim"]
)
tokenizer = Tokenizer.from_file(TOKENIZER)
layers = manifest["flow_layers"]


def voice_states():
    feeds = {}
    with safe_open(VOICE, framework="np") as handle:
        for index, layer in enumerate(layers):
            cache = handle.get_tensor(f"{layer['name']}/cache")
            offset = int(handle.get_tensor(f"{layer['name']}/offset").reshape(-1)[0])
            feeds[f"cache_{index}"] = cache[:, :, :offset].astype(np.float32)
            feeds[f"offset_{index}"] = np.array([offset], dtype=np.int64)
    return feeds


def mimi_states():
    feeds = {}
    for index, entry in enumerate(manifest["mimi_states"]):
        dtype = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[entry["dtype"]]
        if entry["key"] == "first":
            feeds[f"mimi_{index}"] = np.ones(entry["shape"], dtype)
        else:
            feeds[f"mimi_{index}"] = np.zeros(entry["shape"], dtype)
    return feeds


def carry(feeds, outputs, names):
    for name, value in zip(names, outputs):
        feeds[name[4:]] = value


main_outputs = [output.name for output in main.get_outputs()]
decoder_outputs = [output.name for output in decoder.get_outputs()]
prepared, frames_guess = prepare_text_prompt(
    TEXT,
    manifest["pad_with_spaces_for_short_inputs"],
    manifest["remove_semicolons"],
    replace_characters=manifest["replace_characters"],
)
frames_after_eos = manifest["frames_after_eos"] if manifest["frames_after_eos"] is not None else frames_guess + 2
ids = tokenizer.encode(prepared).ids
rng = np.random.default_rng(SEED)
start = time.time()
feeds = voice_states()
text_embeddings = table[np.array(ids)][None].astype(np.float32)
result = main.run(None, {"sequence": np.zeros((1, 0, 32), np.float32), "text_embeddings": text_embeddings, **feeds})
carry(feeds, result[2:], main_outputs[2:])
empty_text = np.zeros((1, 0, manifest["conditioning_dim"]), np.float32)
latent = np.full((1, 1, 32), np.nan, np.float32)
limit = math.ceil((len(ids) / manifest["tokens_per_second"] + manifest["gen_seconds_padding"]) * manifest["frame_rate"])
std = math.sqrt(manifest["temperature"])
latents, eos_step = [], None
for step in range(limit):
    result = main.run(None, {"sequence": latent, "text_embeddings": empty_text, **feeds})
    carry(feeds, result[2:], main_outputs[2:])
    if result[1].reshape(-1)[0] > manifest["eos_threshold"] and eos_step is None and step >= manifest["min_frames_before_eos"]:
        eos_step = step
    if eos_step is not None and step >= eos_step + frames_after_eos:
        break
    x = rng.normal(0.0, std, (1, 32)).astype(np.float32)
    x = x + flow.run(None, {"c": result[0], "s": np.zeros((1, 1), np.float32), "t": np.ones((1, 1), np.float32), "x": x})[0]
    latent = x.reshape(1, 1, 32)
    latents.append(latent)
generated = time.time() - start
mimi = mimi_states()
audio = []
decode_start = time.time()
stacked = np.concatenate(latents, axis=1)
for index in range(0, stacked.shape[1], 12):
    result = decoder.run(None, {"latent": stacked[:, index : index + 12], **mimi})
    audio.append(result[0])
    carry(mimi, result[1:], decoder_outputs[1:])
decoded = time.time() - decode_start
audio = np.concatenate(audio)
fade = min(len(audio), manifest["sample_rate"] // 200)
audio[:fade] *= np.linspace(0, 1, fade)
seconds = len(audio) / manifest["sample_rate"]
print(f"{OUT}: tokens={len(ids)} frames={stacked.shape[1]} eos={eos_step} audio={seconds:.2f}s generate={generated:.2f}s decode={decoded:.2f}s RTF={(generated + decoded) / seconds:.3f} threads={THREADS}")
with wave.open(OUT, "wb") as handle:
    handle.setnchannels(1)
    handle.setsampwidth(2)
    handle.setframerate(manifest["sample_rate"])
    handle.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
