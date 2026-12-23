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

  const setAudioSession = () => {
    if (navigator.audioSession) {
      try { navigator.audioSession.type = 'playback'; } catch {}
    }
  };
  setAudioSession();

  function pulseMediaSession() {
    if (!isIOS || typeof Audio === 'undefined') return;
    try {
      if (!wakeEl) {
        wakeEl = new Audio(SILENT_WAV);
        wakeEl.setAttribute('playsinline', '');
        wakeEl.preload = 'auto';
        wakeEl.volume = 0.01; // iOS ignores muted / volume === 0 for AVAudioSession activation
      }
      wakeEl.currentTime = 0;
      wakeEl.play().catch(() => {});
    } catch {}
  }

  function releaseIdle(reason) {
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
    setAudioSession();
    checkDrift();

    const stuckNonRunning = !!ctx && ctx.state !== 'running' && (!isBusy() || Date.now() - ctxAt > 1000);
    const shouldCreate = !ctx || ctx.state === 'closed' || (allowReplace && (ctxDirty || stuckNonRunning));

    if (shouldCreate) {
      if (isBusy()) onBeforeReplace();
      const old = ctx;
      ctx = new AudioContext();
      ctxAt = Date.now();
      ctxDirty = false;
      const tracked = ctx;
      tracked.onstatechange = () => onLog(`audio -> ${tracked.state} (t=${tracked.currentTime.toFixed(2)})`);
      if (old && old.state !== 'closed') {
        let closed = false;
        const finishClose = () => { if (!closed) { closed = true; old.close().catch(() => {}); } };
        ctx.resume().then(finishClose, finishClose);
        setTimeout(finishClose, 500);
      }
      pulseMediaSession();
    }

    const wasRunning = ctx.state === 'running';
    ctx.resume().catch(() => {});
    if (!wasRunning) {
      const unlock = ctx.createBufferSource();
      unlock.buffer = ctx.createBuffer(1, 1, ctx.sampleRate);
      unlock.connect(ctx.destination);
      unlock.start();
    }
    return ctx;
  }

  onLog(`audioSession: ${navigator.audioSession?.type ?? 'unsupported'}`);

  return {
    acquire,
    get current() { return ctx; },
    get state() { return ctx?.state ?? 'none'; },
    get backgroundedAt() { return backgroundedAt; },
  };
}
