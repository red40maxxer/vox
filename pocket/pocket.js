// Main-thread side of the Pocket TTS engine: owns the worker and schedules its audio.
const WORD_GAP = 0.1; // seconds between items that queue up back to back
const isIOS = typeof navigator !== 'undefined' && (/iP(hone|ad|od)/.test(navigator.userAgent) || (navigator.platform === 'MacIntel' && navigator.maxTouchPoints > 1));

// base: model folder URL ending in '/', holding manifest.json. device: 'auto' | 'webgpu' | 'wasm'.
export async function loadPocket({ base, voice, onProgress, ortBase = new URL('../vendor/onnxruntime-web-1.31.1/', import.meta.url), device = 'auto', threads = isIOS ? 1 : undefined }) {
  const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' });
  const pending = new Map(), playing = new Set(); // id -> item being generated or queued; audio sources
  // lead: extra head start, grown each time playback runs dry mid-item (a device slower than real time)
  let ctx, at = 0, lead = 0, nextId = 0, broken = false, closed = false, lastActivity = 0;
  let loaded, failed;
  const ready = new Promise((resolve, reject) => { loaded = resolve; failed = reject; });

  const die = (error) => {
    broken = true;
    failed(error);
    pending.forEach((p) => p.reject(error));
    pending.clear();
    worker.terminate();
  };

  function play(item, audio, sampleRate) {
    lastActivity = Date.now();
    if (ctx.state === 'suspended') ctx.resume().catch(() => {});
    const buf = ctx.createBuffer(1, audio.length, sampleRate);
    buf.copyToChannel(audio, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);
    at += item.started ? 0 : WORD_GAP;
    if (at < ctx.currentTime) {
      if (item.started) lead = Math.min(lead + 0.1, 0.6);
      at = ctx.currentTime + lead;
    }
    item.started = true;
    src.start(at);
    at += buf.duration;
    playing.add(src);
    src.onended = () => playing.delete(src);
  }

  worker.onerror = (e) => die(new Error(e.message || 'Pocket TTS worker failed to start'));
  worker.onmessage = ({ data: m }) => {
    if (m.type === 'progress') return onProgress?.(m.fraction);
    if (m.type === 'loaded') return loaded(m.backend);
    if (m.type === 'error' && m.id === undefined) return die(new Error(m.message));
    const item = pending.get(m.id); // gone after stop(): late audio is dropped
    if (item && m.type === 'chunk') {
      try {
        play(item, m.audio, m.sampleRate);
      } catch (e) {
        worker.postMessage({ type: 'cancel', id: m.id });
        pending.delete(m.id);
        item.reject(e);
      }
    } else if (item) {
      pending.delete(m.id);
      if (m.type === 'done') item.resolve();
      else item.reject(new Error(m.message));
    }
    if (m.type === 'error' && m.fatal) die(new Error(m.message));
  };

  worker.postMessage({ type: 'load', base: new URL(base, location.href).href, voice, device, ortBase: new URL(ortBase, location.href).href, threads });
  const backend = await ready;

  function send(text, after) {
    if (broken || closed) return Promise.reject(new Error('Pocket TTS is not running'));
    ctx ??= new AudioContext();
    const id = ++nextId;
    return new Promise((resolve, reject) => {
      pending.set(id, { resolve, reject });
      worker.postMessage({ type: 'say', id, text, after });
    });
  }

  return {
    backend,
    get isTalking() { return playing.size > 0; },
    get broken() { return broken; },
    get lastActivity() { return lastActivity; },
    audioContext(c) { if (c !== ctx) at = 0; ctx = c; return this; },
    say(text) { return send(text); },
    sayWord(word) { return send(word, 1); },
    stop() {
      if (!broken && !closed) worker.postMessage({ type: 'cancelAll' });
      pending.forEach((p) => p.resolve());
      pending.clear();
      playing.forEach((s) => s.stop());
      playing.clear();
      at = 0;
    },
    close() {
      this.stop();
      closed = true;
      worker.terminate();
    },
  };
}
