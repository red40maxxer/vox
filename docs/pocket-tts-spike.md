# Pocket TTS spike: findings

2026-12-22. Throwaway spike to see whether Kyutai's Pocket TTS (100M) can be a third VOX engine that speaks in a cloned voice, in an iPhone browser, fast enough for word mode.

**Verdict:** works in desktop Chrome on one WASM thread, fast enough for word mode with one tweak. Two things are still unproven and decide go/no-go: **speed on an iPhone** and **cloned-voice quality**. Both need you (a phone and a voice clip).

## What was built

- `spike/pocket/` (git-excluded via `.git/info/exclude`, not committed):
  - `worker.js` (~130 lines): ONNX Runtime Web in a module worker. Ports the reference loop from `Vincweb/pocket-tts-english-onnx` `export/generate_onnx.py`: text prep, Unigram tokenizer, flow LM prefill + step loop, flow head, streaming Mimi decoder. Each 80 ms frame is posted as soon as it is decoded.
  - `index.html`: word-mode test page (each word speaks at the space, Enter speaks the rest) with a timing log.
  - `model/`: the community ONNX int8 bundle, downloaded unchanged from Hugging Face.
- Reuses VOX's vendored `onnxruntime-web-1.31.1`: no new runtime.

## Model bundle (`Vincweb/pocket-tts-english-onnx`)

| File | Size |
|---|---|
| `flow_lm_main_int8.onnx` (backbone) | 76 MB |
| `mimi_decoder_int8.onnx` (latents → 24 kHz audio) | 23 MB |
| `flow_lm_flow_int8.onnx` (flow head) | 10 MB |
| `text_embeddings.f16` | 8 MB |
| `voices/alba.f16` (one voice) | 3 MB |
| **Total download** | **~120 MB** (Kitten nano ~13 MB, Piper ~37 MB) |

- English only (6-layer model). Weights are Kyutai's, CC BY 4.0. The voice is Alba McKenna, CC BY 4.0: credit both.
- Built from Kyutai's **"without voice cloning"** weights, so the phone can't clone. It doesn't need to: a voice is just the flow LM's attention cache (6 layers × `[2, 1, T, 16, 64]` float16), which is exactly what `pocket-tts export-voice` writes. Clone once on a PC, ship a ~3 MB voice file.

## Measurements (desktop Chrome, headless, 1 WASM thread)

| | Result |
|---|---|
| Tokenizer vs Python `tokenizers` | Identical ids on 3 reference strings |
| Model load (from disk cache) | ~1.0 s |
| Sentence, 9 words | First audio **76 ms**, 30 frames, RTF 0.47 |
| Single word, first audio | **50–85 ms** (Kitten pico ~140, nano ~280, Piper ~115–160) |
| Single word, total compute (default padding) | ~470 ms for ~0.9 s of audio (11–13 frames) |
| Single word, total compute (padding cut to 1 frame) | **~270 ms** for ~0.6 s (7–10 frames) |

### Word-mode finding

For one word the model hits its built-in minimum (`min_frames_before_eos = 6`, 0.48 s), then pads `frames_after_eos` (default 5 for short inputs). The audio is mostly trailing silence, and since words generate one after another, **fast typing queues up**: with instant typing, the 6th word was heard 2.3 s after it was sent. Cutting the padding to 1 frame (`after=1`) nearly halves the work per word. Whether that clips word endings needs a listen:

- `C:\Users\16479\AppData\Local\Temp\claude\s\080218721697\scratchpad\pocket-words-after-default.wav`
- `C:\Users\16479\AppData\Local\Temp\claude\s\080218721697\scratchpad\pocket-words-after-1.wav`
- `C:\Users\16479\AppData\Local\Temp\claude\s\080218721697\scratchpad\pocket-words-after-0.wav`
- `C:\Users\16479\AppData\Local\Temp\claude\s\080218721697\scratchpad\pocket-sample.wav` (6 words + a sentence, default padding)

(These are in the session scratchpad, which can be cleared. Copy any you want to keep.)

At ~270 ms of work per word on desktop, normal human typing (a word every 1–2 s) keeps up comfortably. **On an iPhone, expect 2–4× slower** (a guess, not measured). That's still fine at typing pace, but near the edge for very fast typists.

## Not tested

1. **iPhone speed.** The deciding number. To try it on the phone, run `node test/serve.mjs 8787` on the PC and open `http://<PC's LAN IP>:8787/spike/pocket/index.html` on the same Wi-Fi. Windows may ask to allow Node through the firewall. The log on the page shows send-to-first-audio per word.
2. **Cloning your voice.** Steps: accept the terms for `kyutai/pocket-tts` on Hugging Face (the cloning weights are gated) → `pip install pocket-tts` → `pocket-tts export-voice your_clip.wav you.safetensors` (5–30 s, one speaker) → convert to `.f16` with the same few lines as the export's `prepare_repo.py`.
   - **Risk:** the voice cache has to come from the same flow-LM weights as the ONNX graphs. The bundle was built from the "without voice cloning" repo. If its LM weights differ from the gated repo's, re-export the ONNX from the gated weights with the bundle's own `export/` scripts (`export_onnx.py`, `quantize.py`).
3. **Quality by ear,** including word endings with the padding cut.
4. **iOS memory** with ~120 MB of models loaded next to Kitten or Piper. VOX loads one engine at a time, so it should be fine, but it's unverified.

## If we go ahead: integration sketch

- `worker.js` becomes a vendored engine (like Kitten), wrapped by a `loadPocket(id)` in `index.html` exposing the same interface the others use: `say`, `stop`, `isTalking`, `broken`, `audioContext`. It needs real cancel support (the spike only checks a cancelled set between frames) and a shared playhead like Kitten's.
- Word mode passes a short end padding (1 frame). Sentences keep the default.
- **Hosting ~120 MB:** either in the repo (each file is under GitHub's 100 MB limit, but over its 50 MB warning; check Vercel's static file limits), or fetched from Hugging Face at load time. There's precedent for the second: Moonshine already downloads its G2P files from `download.moonshine.ai`. That needs CORS that works with VOX's COEP header.
- New `<optgroup>` "Pocket (US, cloned voice)" with Alba plus your voice file.
- e2e checks mirroring Kitten's: loads, speaks, word at the space, Stop, crash fallback.
- **Size:** similar to the Kitten integration, roughly a day of focused work. Exporting the voice, and possibly re-exporting the ONNX, is separate and depends on step 2 above.

## Licence and consent

Kyutai's terms forbid cloning a voice without the speaker's consent and presenting generated speech as a real recording. Cloning your own voice for VOX is fine.
