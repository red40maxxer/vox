"""Quality gate: run the reference generation loop on model bundles, transcribe with Whisper, compare WER.

usage: check.py OUT_DIR name=BUNDLE_DIR [name=BUNDLE_DIR[,flow_lm_main=path.onnx,...] ...] [--seeds 3] [--whisper small.en]
BUNDLE_DIR has manifest.json (volume-board/pocket-tts-onnx@1). Loop ported from generate_onnx.py.
"""
import argparse
import json
import math
import re
import wave
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from pocket_tts.models.text_chunking import prepare_text_prompt

SENTENCES = [
    "Hello",
    "Water",
    "Tea",
    "Coffee",
    "Yes",
    "Thank you, that helps.",
    "Could you open the window, please?",
    "I would like a cup of tea with milk.",
    "My sister is coming to visit on Thursday afternoon.",
    "The quick brown fox jumps over the lazy dog.",
    "Please turn off the lights before you go to bed.",
    "I am not feeling very well today, can you call the doctor?",
    "She sells seashells by the seashore.",
    "After the long meeting we walked down to the river and talked about our plans for the coming summer holiday.",
]


class Bundle:
    def __init__(self, spec):
        folder, *overrides = spec.split(",")
        self.dir = Path(folder)
        self.man = json.loads((self.dir / "manifest.json").read_text())
        paths = {k: self.dir / v for k, v in self.man["models"].items()}
        paths.update({k: Path(v) for k, v in (o.split("=", 1) for o in overrides)})
        self.main, self.flow, self.dec = [
            ort.InferenceSession(str(paths[k]), providers=["CPUExecutionProvider"])
            for k in ("flow_lm_main", "flow_lm_flow", "mimi_decoder")
        ]
        emb = self.man["text_embeddings"]
        self.table = np.fromfile(self.dir / "text_embeddings.f16", np.float16).reshape(emb["rows"], emb["dim"])
        self.tok = Tokenizer.from_file(str(self.dir / self.man["tokenizer"]))
        voice = self.man["voices"][self.man["default_voice"]]
        flat = np.fromfile(self.dir / voice["file"], np.float16).astype(np.float32)
        self.voice, at = {}, 0
        for i, (layer, t) in enumerate(zip(self.man["flow_layers"], voice["offsets"])):
            n = 2 * t * layer["heads"] * layer["head_dim"]
            self.voice[f"cache_{i}"] = flat[at : at + n].reshape(2, 1, t, layer["heads"], layer["head_dim"])
            self.voice[f"offset_{i}"] = np.array([t], np.int64)
            at += n

    def say(self, text, seed):
        man = self.man
        prepared, guess = prepare_text_prompt(
            text, man["pad_with_spaces_for_short_inputs"], man["remove_semicolons"], replace_characters=man["replace_characters"]
        )
        after = man["frames_after_eos"] if man["frames_after_eos"] is not None else guess + 2
        ids = self.tok.encode(prepared).ids
        rng = np.random.default_rng(seed)

        def carry(feeds, session, outputs):
            for out, value in zip(session.get_outputs(), outputs):
                if out.name.startswith("out_"):
                    feeds[out.name[4:]] = value

        feeds = dict(self.voice)
        empty = np.zeros((1, 0, man["conditioning_dim"]), np.float32)
        result = self.main.run(None, {"sequence": np.zeros((1, 0, 32), np.float32), "text_embeddings": self.table[ids][None].astype(np.float32), **feeds})
        carry(feeds, self.main, result)
        mimi = {}
        for i, e in enumerate(man["mimi_states"]):
            dtype = {"float32": np.float32, "int64": np.int64, "bool": np.bool_}[e["dtype"]]
            mimi[f"mimi_{i}"] = (np.ones if e["key"] == "first" else np.zeros)(e["shape"], dtype)
        latent = np.full((1, 1, 32), np.nan, np.float32)
        limit = math.ceil((len(ids) / man["tokens_per_second"] + man["gen_seconds_padding"]) * man["frame_rate"])
        std, eos, audio = math.sqrt(man["temperature"]), None, []
        for step in range(limit):
            result = self.main.run(None, {"sequence": latent, "text_embeddings": empty, **feeds})
            carry(feeds, self.main, result)
            if eos is None and step >= man["min_frames_before_eos"] and result[1].reshape(-1)[0] > man["eos_threshold"]:
                eos = step
            if eos is not None and step >= eos + after:
                break
            x = rng.normal(0.0, std, (1, 32)).astype(np.float32)
            x = x + self.flow.run(None, {"c": result[0], "s": np.zeros((1, 1), np.float32), "t": np.ones((1, 1), np.float32), "x": x})[0]
            latent = x.reshape(1, 1, 32)
            out = self.dec.run(None, {"latent": latent, **mimi})
            carry(mimi, self.dec, out)
            audio.append(out[0])
        return np.concatenate(audio), eos is not None


def words(text):
    return re.sub(r"[^a-z' ]", " ", text.lower().replace("-", " ")).split()


def edits(ref, hyp):
    row = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        prev, row[0] = row[0], i
        for j, h in enumerate(hyp, 1):
            prev, row[j] = row[j], min(row[j] + 1, row[j - 1] + 1, prev + (r != h))
    return row[-1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("sets", nargs="+")
    p.add_argument("--seeds", type=int, default=3)
    p.add_argument("--whisper", default="small.en")
    args = p.parse_args()
    import torch
    import whisper

    asr = whisper.load_model(args.whisper, device="cuda" if torch.cuda.is_available() else "cpu")
    summary = {}
    for item in args.sets:
        name, spec = item.split("=", 1)
        bundle = Bundle(spec)
        (args.out / name).mkdir(parents=True, exist_ok=True)
        errors = total = no_eos = 0
        for n, text in enumerate(SENTENCES):
            for seed in range(args.seeds):
                audio, ended = bundle.say(text, seed * 100 + n)
                no_eos += not ended
                pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
                with wave.open(str(args.out / name / f"{n:02d}_{seed}.wav"), "wb") as handle:
                    handle.setnchannels(1)
                    handle.setsampwidth(2)
                    handle.setframerate(bundle.man["sample_rate"])
                    handle.writeframes(pcm.tobytes())
                # Whisper wants 16 kHz float; a little silence helps it with single short words
                x = np.pad(audio, 12000)
                x = np.interp(np.arange(0, len(x), 1.5), np.arange(len(x)), x).astype(np.float32)
                heard = asr.transcribe(x, language="en", temperature=0.0, fp16=False, condition_on_previous_text=False)["text"]
                e = edits(words(text), words(heard))
                errors += e
                total += len(words(text))
                if e:
                    print(f"  [{name}] #{n} seed{seed}: {text!r} -> {heard.strip()!r}")
        summary[name] = (errors, total, no_eos)
        print(f"{name}: WER {100 * errors / total:.1f}% ({errors}/{total} words), no-EOS {no_eos}", flush=True)
    print("\nSUMMARY (onnxruntime", ort.__version__, ")")
    for name, (e, t, no_eos) in summary.items():
        print(f"{name:12s} WER {100 * e / t:5.1f}%  {e}/{t}  no-EOS {no_eos}")


if __name__ == "__main__":
    main()
