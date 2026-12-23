// Main-thread side of the Pocket TTS engine: owns the worker and pushes audio to an AudioPlayer.
import { createAudioPlayer, WORD_GAP } from '../lib/audio.js';

const isIOS = typeof navigator !== 'undefined' && (/iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1));

// base: model folder URL ending in '/', holding manifest.json. device: 'auto' | 'webgpu' | 'wasm'.
export async function loadPocket({
  base,
  voice,
  onProgress,
  ortBase = new URL('../vendor/onnxruntime-web-1.31.1/', import.meta.url),
  device = 'auto',
  threads = isIOS ? 1 : undefined,
  player,
}) {
  const audio = player ?? createAudioPlayer({ isIOS });
  const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  const pending = new Map(); // id -> item being generated or queued
  let nextId = 0, broken = false, closed = false, lastActivity = 0;
  let loaded, failed;
  const ready = new Promise((resolve, reject) => { loaded = resolve; failed = reject; });

  const die = (error) => {
    broken = true;
    failed(error);
    pending.forEach((p) => p.reject(error));
    pending.clear();
    worker.terminate();
  };

  worker.onerror = (e) => die(new Error(e.message || 'Pocket TTS worker failed to start'));
  worker.onmessage = ({ data: m }) => {
    if (m.type === 'progress') return onProgress?.(m.fraction);
    if (m.type === 'loaded') return loaded(m.backend);
    if (m.type === 'error' && m.id === undefined) return die(new Error(m.message));
    const item = pending.get(m.id); // gone after stop(): late audio is dropped
    if (item && m.type === 'chunk') {
      lastActivity = Date.now();
      try {
        const first = !item.started;
        item.started = true;
        audio.push(m.audio, m.sampleRate, { gap: first ? WORD_GAP : 0, adaptive: !first });
      } catch (e) {
        worker.postMessage({ type: 'cancel', id: m.id });
        pending.delete(m.id);
        item.reject(e);
      }
    } else if (item && m.type === 'flush') {
      audio.flush();
    } else if (item) {
      pending.delete(m.id);
      if (m.type === 'done') {
        audio.flush();
        item.resolve();
      } else {
        item.reject(new Error(m.message));
      }
    }
    if (m.type === 'error' && m.fatal) die(new Error(m.message));
  };

  worker.postMessage({ type: 'load', base: new URL(base, location.href).href, voice, device, ortBase: new URL(ortBase, location.href).href, threads });
  const backend = await ready;

  function send(text, after) {
    if (broken || closed) return Promise.reject(new Error('Pocket TTS is not running'));
    const id = ++nextId;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ type: 'say', id, text, after });
    });
  }

  return {
    backend,
    get isTalking() { return audio.isTalking; },
    get broken() { return broken; },
    get lastActivity() { return Math.max(lastActivity, audio.lastActivity); },
    say(text) { return send(text); },
    sayWord(word) { return send(word, 1); },
    stop() {
      if (!broken && !closed) worker.postMessage({ type: 'cancelAll' });
      pending.forEach((p) => p.resolve());
      pending.clear();
      audio.stop();
    },
    close() {
      this.stop();
      closed = true;
      worker.terminate();
    },
  };
}
