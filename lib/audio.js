// Self-contained Web Audio lifecycle manager with iOS WebKit / WKWebView (Safari & Firefox iOS)
// background recovery.
//
// On iOS WKWebView, switching apps can drop/mute the underlying AVAudioSession hardware route
// while AudioContext.state still reports "running" (and visibilitychange may not even fire).
// To recover reliably:
// 1. Detect backgrounding via visibilitychange, pagehide, blur/focus, and a Date.now() drift check.
// 2. Proactively close idle AudioContexts when leaving or waking so no zombie context survives.
// 3. Unconditionally recreate AudioContext after any background transition (even if state === 'running').
// 4. On iOS, play a one-shot 20 ms silent HTML5 <audio> WAV pulse inside the tap gesture to force
//    WKWebView to re-acquire iOS's AVAudioSession playback route.

// 20 ms of 8 kHz 8-bit unsigned mono PCM silence (0x80).
const SILENT_WAV =
  'data:audio/wav;base64,UklGRsQAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YaAAAACAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICA';

const DRIFT_MS = 2500;

export function createAudioManager({ isIOS = false, isBusy = () => false, onBeforeReplace = () => {}, onLog = () => {} } = {}) {
  let ctx = null;
  let ctxAt = 0;
  let ctxDirty = false;
  let backgroundedAt = 0;
  let blurredAt = 0;
  let lastTick = Date.now();
  let wakeEl = null;
  let idleTimer = 0;

  const setAudioSession = () => {
    if (navigator.audioSession) {
      try { navigator.audioSession.type = 'playback'; } catch {}
    }
  };

  // On iOS WKWebView (Firefox iOS), Web Audio can stay muted after app switching or when the
  // hardware silent switch is on unless an attached HTML5 <audio> element holds the playback
  // AVAudioSession active while speech is synthesizing/playing.
  function startMediaSession() {
    if (!isIOS || typeof Audio === 'undefined') return;
    clearTimeout(idleTimer);
    try {
      if (!wakeEl) {
        wakeEl = document.createElement('audio');
        wakeEl.src = SILENT_WAV;
        wakeEl.loop = true;
        wakeEl.playsInline = true;
        wakeEl.setAttribute('playsinline', '');
        wakeEl.preload = 'auto';
        wakeEl.volume = 0.01; // iOS ignores muted / volume === 0 for AVAudioSession activation
        wakeEl.hidden = true;
        document.body.appendChild(wakeEl);
      }
      if (wakeEl.paused) {
        wakeEl.play().then(
          () => onLog('wake audio ok'),
          (e) => onLog(`wake audio err: ${e?.name ?? e}`),
        );
      }
    } catch (e) {
      onLog(`wake audio err: ${e?.message ?? e}`);
    }
  }

  function scheduleIdlePause() {
    if (!wakeEl) return;
    clearTimeout(idleTimer);
    idleTimer = setTimeout(() => {
      if (isBusy()) return scheduleIdlePause();
      if (wakeEl && !wakeEl.paused) wakeEl.pause();
    }, 1500);
  }

  function releaseIdle(reason) {
    if (wakeEl && !wakeEl.paused && !isBusy()) wakeEl.pause();
    if (!ctx || ctx.state === 'closed' || isBusy()) return;
    const old = ctx;
    ctx = null;
    onLog(`audio released (${reason}, was ${old.state})`);
    old.close().catch(() => {});
  }

  function markBackgrounded(reason) {
    backgroundedAt = Date.now();
    if (ctx) ctxDirty = true;
    releaseIdle(reason);
  }

  function checkDrift() {
    if (!isIOS) return false;
    const now = Date.now();
    const drifted = now - lastTick > DRIFT_MS;
    lastTick = now;
    if (drifted) markBackgrounded('timer drift');
    return drifted;
  }

  // Lifecycle listeners to catch backgrounding across Safari and Firefox iOS (WKWebView).
  document.addEventListener('visibilitychange', () => {
    if (document.hidden) {
      markBackgrounded('hidden');
    } else {
      lastTick = Date.now();
      // If an AudioContext somehow survived backgrounding, close it while idle so the next tap
      // gets a clean CoreAudio route (even if WKWebView still reports state === "running").
      if (ctx && ctxDirty) releaseIdle('visible');
    }
    onLog(`${document.visibilityState}, audio ${ctx?.state ?? 'none'}`);
  });

  addEventListener('pagehide', () => markBackgrounded('pagehide'));

  if (isIOS) {
    addEventListener('blur', () => { blurredAt = Date.now(); });
    addEventListener('focus', () => {
      const now = Date.now();
      lastTick = now;
      if (blurredAt && now - blurredAt > 500) {
        blurredAt = 0;
        markBackgrounded('focus after blur');
      }
    });
    setInterval(() => { if (!document.hidden) checkDrift(); }, 1000);
  }

  // Acquire a ready AudioContext synchronously inside a user tap.
  function acquire(allowReplace = true) {
    checkDrift();
    setAudioSession();
    startMediaSession();

    const stuckNonRunning = !!ctx && ctx.state !== 'running' && (!isBusy() || Date.now() - ctxAt > 1000);
    const shouldCreate = !ctx || ctx.state === 'closed' || (allowReplace && (ctxDirty || stuckNonRunning));

    if (shouldCreate) {
      if (isBusy()) onBeforeReplace();
      const old = ctx;
      ctx = new AudioContext();
      ctxAt = Date.now();
      ctxDirty = false;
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
      const unlock = ctx.createBufferSource();
      unlock.buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
      unlock.connect(ctx.destination);
      unlock.start();
    }
    scheduleIdlePause();
    return ctx;
  }

  onLog(`audioSession: ${navigator.audioSession ? navigator.audioSession.type : 'unsupported'}`);

  return {
    acquire,
    notifyActivity: scheduleIdlePause,
    get current() { return ctx; },
    get state() { return ctx?.state ?? 'none'; },
    get backgroundedAt() { return backgroundedAt; },
  };
}
