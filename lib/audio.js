// Unified audio playback backend for all TTS engines.
//
// - HtmlAudioPlayer ('html', default on iOS): plays PCM directly as 16-bit mono WAV Blobs on a
//   single persistent DOM-attached <audio playsinline hidden> element (native AVPlayer pipeline).
//   Zero AudioContext usage, avoiding WKWebView's silent Web Audio destination bug after app
//   switching on Firefox iOS / Safari iOS.
// - WebAudioPlayer ('webaudio', default on desktop/Android): schedules Float32 PCM buffers via
//   AudioContext with adaptive lead buffering and background recovery.

export const WORD_GAP = 0.1; // seconds between back-to-back utterances

// 20 ms of 8 kHz 8-bit unsigned mono PCM silence (0x80) used to bless <audio> inside a user tap.
const SILENT_WAV =
  'data:audio/wav;base64,UklGRsQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YaAAAACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA';

const DRIFT_MS = 2500;
const HTML_MIN_STAGE_S = 4.0; // buffer full sentences on HTML5 <audio> (4 s cap for long run-ons)
const HTML_LEAD_SILENCE_S = 0.03; // 30 ms ramp-up cushion so iOS AVPlayer doesn't clip/stutter the first consonant

function setAudioSession() {
  if (typeof navigator !== 'undefined' && navigator.audioSession) {
    try { navigator.audioSession.type = 'playback'; } catch {}
  }
}

// Encode one or more Float32Array mono PCM chunks into a 16-bit little-endian WAV Blob,
// computing peak amplitude in the same pass for debug telemetry.
function encodeWav(chunks, totalSamples, sampleRate) {
  const dataSize = totalSamples * 2;
  const buffer = new ArrayBuffer(44 + dataSize);
  const view = new DataView(buffer);

  // RIFF header
  view.setUint32(0, 0x52494646, false); // "RIFF"
  view.setUint32(4, 36 + dataSize, true);
  view.setUint32(8, 0x57415645, false); // "WAVE"

  // fmt chunk (PCM, mono, 16-bit)
  view.setUint32(12, 0x666d7420, false); // "fmt "
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);

  // data chunk
  view.setUint32(36, 0x64617461, false); // "data"
  view.setUint32(40, dataSize, true);

  const fadeSamples = Math.min(Math.floor(totalSamples / 2), Math.round(0.003 * sampleRate));
  let offset = 44;
  let sampleIdx = 0;
  let peak = 0;
  for (const chunk of chunks) {
    for (let i = 0; i < chunk.length; i++, sampleIdx++) {
      let s = chunk[i];
      if (s > 1) s = 1;
      else if (s < -1) s = -1;
      else if (!(s >= -1)) s = 0; // guard NaN
      if (sampleIdx < fadeSamples) s *= sampleIdx / fadeSamples;
      else if (sampleIdx >= totalSamples - fadeSamples) s *= (totalSamples - 1 - sampleIdx) / fadeSamples;
      const abs = s < 0 ? -s : s;
      if (abs > peak) peak = abs;
      view.setInt16(offset, s < 0 ? Math.round(s * 0x8000) : Math.round(s * 0x7fff), true);
      offset += 2;
    }
  }

  return {
    blob: new Blob([buffer], { type: 'audio/wav' }),
    duration: totalSamples / sampleRate,
    peak,
  };
}

function attachBackgroundWatchers({ isIOS, onBackground, onVisible, onLog }) {
  let blurredAt = 0;
  let lastTick = Date.now();

  function checkDrift() {
    if (!isIOS) return false;
    const now = Date.now();
    const drifted = now - lastTick > DRIFT_MS;
    lastTick = now;
    if (drifted) onBackground('timer drift');
    return drifted;
  }

  if (typeof document !== 'undefined') {
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) {
        onBackground('hidden');
      } else {
        lastTick = Date.now();
        onVisible?.();
      }
      onLog?.(document.visibilityState);
    });
  }

  if (typeof addEventListener === 'function') {
    addEventListener('pagehide', () => onBackground('pagehide'));
    if (isIOS) {
      addEventListener('blur', () => { blurredAt = Date.now(); });
      addEventListener('focus', () => {
        const now = Date.now();
        lastTick = now;
        if (blurredAt && now - blurredAt > 500) {
          blurredAt = 0;
          onBackground('focus after blur');
        }
      });
      setInterval(() => { if (typeof document === 'undefined' || !document.hidden) checkDrift(); }, 1000);
    }
  }

  return { checkDrift };
}

function createHtmlAudioPlayer({ isIOS, onLog }) {
  let el = null;
  let unlocked = false;
  let unlocking = false;
  let dirty = false;
  let playing = false;
  let playGen = 0;
  let currentUrl = null;
  let currentWaiters = [];
  let backgroundedAt = 0;
  let lastActivity = 0;

  // Staged PCM chunks waiting to be coalesced into the next WAV Blob.
  let staged = [];
  let stagedSamples = 0;
  let stagedRate = 0;
  let stagedFlushed = false;
  let stagedWaiters = [];

  // Ready-to-play batches (used if sample rate changes mid-queue).
  const queue = [];

  function ensureEl() {
    if (el) return el;
    el = document.createElement('audio');
    el.playsInline = true;
    el.setAttribute('playsinline', '');
    el.setAttribute('webkit-playsinline', '');
    el.preload = 'auto';
    el.hidden = true;
    document.body.appendChild(el);
    return el;
  }

  function resolveAll(waiters) {
    for (const fn of waiters) fn();
    waiters.length = 0;
  }

  function cleanupCurrent() {
    if (currentUrl) {
      URL.revokeObjectURL(currentUrl);
      currentUrl = null;
    }
  }

  function commitStaged() {
    if (staged.length === 0) return;
    queue.push({
      chunks: staged,
      totalSamples: stagedSamples,
      sampleRate: stagedRate,
      waiters: stagedWaiters,
    });
    staged = [];
    stagedSamples = 0;
    stagedRate = 0;
    stagedFlushed = false;
    stagedWaiters = [];
  }

  function drain() {
    if (playing) return;
    if (queue.length === 0) {
      if (staged.length === 0) return;
      const stagedDuration = stagedRate ? stagedSamples / stagedRate : 0;
      if (!stagedFlushed && stagedDuration < HTML_MIN_STAGE_S) return;
      commitStaged();
    }
    const batch = queue.shift();
    if (!batch) return;

    const audioEl = ensureEl();
    const { blob, duration, peak } = encodeWav(batch.chunks, batch.totalSamples, batch.sampleRate);
    const url = URL.createObjectURL(blob);
    const gen = ++playGen;

    unlocking = false;
    playing = true;
    currentUrl = url;
    currentWaiters = batch.waiters;
    lastActivity = Date.now();

    onLog(`play html (${duration.toFixed(2)}s, ${batch.sampleRate}Hz, peak=${peak.toFixed(2)})`);

    const finish = (continueDrain) => {
      if (gen !== playGen) return;
      audioEl.onended = null;
      audioEl.onerror = null;
      audioEl.onpause = null;
      cleanupCurrent();
      playing = false;
      const waiters = currentWaiters;
      currentWaiters = [];
      resolveAll(waiters);
      if (continueDrain) drain();
    };

    audioEl.onended = null;
    audioEl.onerror = null;
    audioEl.onpause = null;
    audioEl.src = url;
    audioEl.onended = () => finish(true);
    audioEl.onerror = () => {
      if (gen !== playGen) return;
      onLog(`html audio error (code=${audioEl.error?.code ?? 'unknown'})`);
      finish(true);
    };
    const p = audioEl.play();
    if (p && typeof p.then === 'function') {
      p.then(
        () => {
          if (gen !== playGen) return;
          unlocked = true;
          dirty = false;
          audioEl.onpause = () => {
            // Ignore normal pause-at-end; handle external OS interruptions (phone call, Siri, etc.).
            if (gen !== playGen || audioEl.ended) return;
            onLog('html audio interrupted');
            unlocked = false;
            dirty = true;
            finish(false);
          };
        },
        (e) => {
          if (gen !== playGen) return;
          onLog(`html audio play err: ${e?.name ?? e}`);
          if (e?.name === 'NotAllowedError') {
            unlocked = false;
            finish(false);
          } else {
            finish(true);
          }
        },
      );
    }
  }

  function markBackgrounded(reason) {
    backgroundedAt = Date.now();
    dirty = true;
    unlocked = false;
    if (el && !playing && !el.paused) {
      el.pause();
    }
    onLog(`html audio backgrounded (${reason})`);
  }

  const { checkDrift } = attachBackgroundWatchers({
    isIOS,
    onBackground: markBackgrounded,
    onLog: (vis) => onLog(`${vis}, audio ${playing ? 'playing' : (unlocked ? 'ready' : 'locked')}`),
  });

  function unlock() {
    checkDrift();
    setAudioSession();
    const audioEl = ensureEl();
    if (playing || unlocking) return;
    if (unlocked && !dirty) return;

    const gen = ++playGen;
    unlocking = true;
    audioEl.onended = null;
    audioEl.onerror = null;
    audioEl.onpause = null;
    audioEl.src = SILENT_WAV;
    const p = audioEl.play();
    if (p && typeof p.then === 'function') {
      p.then(
        () => {
          if (gen !== playGen) return;
          unlocking = false;
          unlocked = true;
          dirty = false;
          onLog('html audio unlocked');
        },
        (e) => {
          if (gen !== playGen) return;
          unlocking = false;
          unlocked = false;
          onLog(`html audio unlock err: ${e?.name ?? e}`);
        },
      );
    } else {
      unlocking = false;
      unlocked = true;
      dirty = false;
    }
  }

  function push(audio, sampleRate, { gap = 0, flush = false } = {}) {
    lastActivity = Date.now();
    if (!audio?.length) {
      if (flush) flushStaged();
      return Promise.resolve();
    }

    if (staged.length > 0 && sampleRate !== stagedRate) {
      commitStaged();
    }

    // Only prepend inter-utterance silence when audio is already playing or queued back-to-back;
    // when starting from idle, add a tiny 30 ms lead-in so iOS AVPlayer doesn't clip the first consonant.
    const active = playing || staged.length > 0 || queue.length > 0;
    const padSec = active ? gap : HTML_LEAD_SILENCE_S;
    if (padSec > 0) {
      const padSamples = Math.round(padSec * sampleRate);
      if (padSamples > 0) {
        staged.push(new Float32Array(padSamples));
        stagedSamples += padSamples;
      }
    }

    stagedRate = sampleRate;
    staged.push(audio);
    stagedSamples += audio.length;
    if (flush) stagedFlushed = true;

    let resolveDone;
    const done = new Promise((r) => { resolveDone = r; });
    stagedWaiters.push(resolveDone);

    drain();
    return done;
  }

  function flushStaged() {
    if (staged.length === 0) return;
    stagedFlushed = true;
    drain();
  }

  function stop() {
    playGen++;
    playing = false;
    unlocking = false;

    const waiters = [...currentWaiters, ...stagedWaiters];
    currentWaiters = [];
    stagedWaiters = [];
    for (const batch of queue) waiters.push(...batch.waiters);
    queue.length = 0;

    staged = [];
    stagedSamples = 0;
    stagedRate = 0;
    stagedFlushed = false;

    if (el) {
      el.onended = null;
      el.onerror = null;
      el.onpause = null;
      el.pause();
      el.removeAttribute('src');
      el.load();
    }
    cleanupCurrent();
    resolveAll(waiters);
  }

  return {
    backend: 'html',
    unlock,
    push,
    flush: flushStaged,
    stop,
    get isTalking() { return playing || queue.length > 0; },
    get state() { return playing ? 'playing' : (unlocked ? 'ready' : 'locked'); },
    get currentTime() { return el?.currentTime ?? 0; },
    get backgroundedAt() { return backgroundedAt; },
    get lastActivity() { return lastActivity; },
  };
}

function createWebAudioPlayer({ isIOS, onBeforeReplace, onLog }) {
  let ctx = null;
  let ctxAt = 0;
  let ctxDirty = false;
  let at = 0;
  let lead = 0;
  let backgroundedAt = 0;
  let lastActivity = 0;
  const playing = new Set();

  function releaseIdle(reason) {
    if (!ctx || ctx.state === 'closed' || playing.size > 0) return;
    const old = ctx;
    ctx = null;
    at = 0;
    onLog(`audio released (${reason}, was ${old.state})`);
    old.close().catch(() => {});
  }

  function markBackgrounded(reason) {
    backgroundedAt = Date.now();
    if (ctx) ctxDirty = true;
    releaseIdle(reason);
  }

  const { checkDrift } = attachBackgroundWatchers({
    isIOS,
    onBackground: markBackgrounded,
    onVisible: () => { if (ctx && ctxDirty) releaseIdle('visible'); },
    onLog: (vis) => onLog(`${vis}, audio ${ctx?.state ?? 'none'}`),
  });

  function unlock(allowReplace = true) {
    checkDrift();
    setAudioSession();

    const stuckNonRunning = !!ctx && ctx.state !== 'running' && (playing.size === 0 || Date.now() - ctxAt > 1000);
    const shouldCreate = !ctx || ctx.state === 'closed' || (allowReplace && (ctxDirty || stuckNonRunning));

    if (shouldCreate) {
      if (playing.size > 0) onBeforeReplace();
      const old = ctx;
      ctx = new AudioContext();
      ctxAt = Date.now();
      ctxDirty = false;
      at = 0;
      lead = 0;
      const tracked = ctx;
      tracked.onstatechange = () => onLog(`audio -> ${tracked.state} (t=${tracked.currentTime.toFixed(2)}, sr=${tracked.sampleRate})`);
      if (old && old.state !== 'closed') {
        let closed = false;
        const finishClose = () => { if (!closed) { closed = true; old.close().catch(() => {}); } };
        ctx.resume().then(finishClose, finishClose);
        setTimeout(finishClose, 500);
      }
    }

    const wasRunning = ctx.state === 'running';
    ctx.resume().catch(() => {});
    if (!wasRunning) {
      const silent = ctx.createBufferSource();
      silent.buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
      silent.connect(ctx.destination);
      silent.start();
    }
  }

  function push(audio, sampleRate, { gap = 0, adaptive = false } = {}) {
    lastActivity = Date.now();
    if (!audio?.length) return Promise.resolve();
    if (!ctx || ctx.state === 'closed') unlock(false);
    if (ctx.state === 'suspended') ctx.resume().catch(() => {});

    const buf = ctx.createBuffer(1, audio.length, sampleRate);
    buf.copyToChannel(audio, 0);
    const src = ctx.createBufferSource();
    src.buffer = buf;
    src.connect(ctx.destination);

    at += gap;
    if (at < ctx.currentTime) {
      if (adaptive) lead = Math.min(lead + 0.1, 0.6);
      at = ctx.currentTime + (adaptive ? lead : 0);
    }

    let resolveDone;
    const done = new Promise((r) => { resolveDone = r; });
    const entry = { src, resolve: resolveDone };
    playing.add(entry);
    src.onended = () => {
      playing.delete(entry);
      resolveDone();
    };
    src.start(at);
    at += buf.duration;
    return done;
  }

  function stop() {
    for (const entry of playing) {
      entry.src.onended = null;
      try { entry.src.stop(); } catch {}
      try { entry.src.disconnect(); } catch {}
      entry.resolve();
    }
    playing.clear();
    at = 0;
  }

  return {
    backend: 'webaudio',
    unlock,
    push,
    flush() {},
    stop,
    get isTalking() { return playing.size > 0; },
    get state() { return ctx?.state ?? 'none'; },
    get currentTime() { return ctx?.currentTime ?? 0; },
    get backgroundedAt() { return backgroundedAt; },
    get lastActivity() { return lastActivity; },
  };
}

export function createAudioPlayer({ mode = 'auto', isIOS = false, onBeforeReplace = () => {}, onLog = () => {} } = {}) {
  const backend = mode === 'html' || (mode !== 'webaudio' && isIOS) ? 'html' : 'webaudio';
  onLog(`audio backend: ${backend}`);
  onLog(`audioSession: ${typeof navigator !== 'undefined' && navigator.audioSession ? navigator.audioSession.type : 'unsupported'}`);
  return backend === 'html'
    ? createHtmlAudioPlayer({ isIOS, onLog })
    : createWebAudioPlayer({ isIOS, onBeforeReplace, onLog });
}
