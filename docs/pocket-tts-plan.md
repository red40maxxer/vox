# Pocket TTS integration: plan and contract

Branch `feat/pocket-tts`. Agents edit only the files their track owns, and do not commit (the lead commits).

## Tracks
| Track | Owns | Output |
|---|---|---|
| Q: quantize + host | `scripts/pocket/*` | q4 ONNX set on HF `0utsideness/pocket-tts-onnx-q4`, pinned commit sha, manifest |
| A: engine | `pocket/worker.js`, `pocket/pocket.js`, `vendor/onnxruntime-web-1.31.1/*` (add WebGPU build) | `loadPocket()` |
| B: loader/cache | `pocket/fetch-cache.js` | `cachedFetch()` |
| C: UI + e2e | `index.html`, `test/e2e.mjs`, `README.md` | menu entry, wiring, checks |

## Contract

`pocket/fetch-cache.js` (B), usable in a worker and the page:
```js
// Fetches url via the Cache API (cache name 'pocket-tts-v1'). Cache hit = no network.
// onBytes(loadedBytesForThisUrl) called as bytes arrive. Returns Uint8Array.
export async function cachedFetch(url, onBytes) {}
```
Only URLs that are immutable (pinned HF commit, or versioned paths) go through it.

`pocket/pocket.js` (A):
```js
// base: model folder URL ending in '/', containing manifest.json (spike format, volume-board/pocket-tts-onnx@1).
// voice: voice key in manifest.voices (default manifest.default_voice).
// onProgress(fraction 0..1). device: 'auto' | 'webgpu' | 'wasm' ('auto' = webgpu if navigator.gpu adapter, else wasm; fall back to wasm if webgpu session creation fails).
export async function loadPocket({ base, voice, onProgress, ortBase, device = 'auto' }) -> engine
engine = {
  get isTalking(),      // any audio scheduled or playing
  get broken(),         // true once the worker died / errored fatally, else false
  backend,              // 'webgpu' | 'wasm' actually in use
  audioContext(ctx),    // set AudioContext; new ctx resets the shared playhead
  say(text) -> Promise, // sentence: default end padding; resolves when all audio is scheduled; rejects on engine error
  sayWord(word) -> Promise, // word mode: end padding 1 frame (frames_after_eos = 1)
  stop(),               // cancels the generating item and everything queued, stops playing audio, resets playhead
  close(),              // terminate worker
}
```
Playback mirrors `loadKitten` in index.html: one shared playhead `at`, WORD_GAP 0.1 s between items, chunks start at `max(at, currentTime)`.
Stop semantics match e2e: queued and in-progress items are dropped; an item sent after stop() plays once, whole.

Dev model: `spike/pocket/model/` (int8, local). Production: `https://huggingface.co/0utsideness/pocket-tts-onnx-q4/resolve/<sha>/`.

## Menu (C)
New first `<optgroup label="Pocket (US, best quality, slowest)">` with `<option value="pocket:alba">US / Alba / female</option>`. Default voice unchanged.
Credit Kyutai (Pocket TTS, CC BY 4.0) and Alba McKenna voice (CC BY 4.0) in README.

Engine code lives in `pocket/`, not `vendor/`: `vendor/*` is served immutable for a year, so our own code there would never update for returning visitors.

## Outcome (2026-12-23)

- HF repo `0utsideness/pocket-tts-onnx-q4` @ `5f9bca01d7bb66f0b88f62854b30c694cd8f9410` holds two model sets: `models` (q4 MatMulNBits block 64, ~65 MB total, for WebGPU) and `models_wasm` (int8, ~120 MB, for WASM). The worker downloads only the set for its backend.
- Whisper small.en WER: int8 1.1%, q4 1.1% (270 words).
- Default device is **WASM + int8**: on desktop it is 5–7x faster per step than q4 on either backend (flow_lm_main per step, 4 threads: int8 9 ms, q4 48 ms). WebGPU pays per-step dispatch overhead, and this is a small step-by-step model. `?pocketDevice=webgpu` opts in to WebGPU + q4 for comparison on the phone.
- iPhone speed is unmeasured. It needs HTTPS (preview deploy): over plain LAN HTTP, iOS disables threads, WebGPU and the Cache API.
