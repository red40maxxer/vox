// Soprano-1.1-80M (ekwek) on ONNX Runtime Web, in a module worker.
// Uses KevinAHM/soprano-1.1-onnx int8 exports (backbone with KV cache + Vocos decoder).
//
// in:  {type:'load', base, device, ortBase, threads} | {type:'say', id, text} | {type:'cancel', id} | {type:'cancelAll'}
// out: {type:'progress', fraction} | {type:'loaded', backend, note} | {type:'chunk', id, audio, sampleRate}
//      | {type:'done', id, stats} | {type:'error', id, fatal, message}
import { cachedFetch } from './fetch-cache.js';
import { createTokenizer, STOP_ID } from './tokenizer.js';
import { prepareSentences } from './text.js';

const SAMPLE_RATE = 32000;
const TOKEN_SIZE = 2048;
const NUM_LAYERS = 17;
const HIDDEN_SIZE = 512;
const HEAD_DIM = 128;
const VOCAB_SIZE = 8192;
const MAX_POSITIONS = 512;
const REP_PENALTY = 1.2;
const RECEPTIVE_FIELD = 4;
const FIRST_CHUNK_TOKENS = 8; // 512 ms initial WebAudio buffer prevents first-chunk underrun
const STREAM_CHUNK_TOKENS = 8;
const SENTENCE_MAX_CHUNK_TOKENS = 64; // ~4.1 s safety cap for very long unpunctuated sentences in sentence mode
const HALLUCINATION_DIFF_THRESHOLD = 300;
const HALLUCINATION_MAX_RUN = 16;

// Files in KevinAHM/soprano-1.1-onnx with approximate byte sizes for smooth progress reporting.
const ASSETS = [
  ['tokenizer.json', 1630675],
  ['onnx/soprano_backbone_kv_int8.onnx', 80938986],
  ['onnx/soprano_decoder_int8.onnx', 30793092],
];

let ort, backbone, decoder, tokenizer, backend, streamChunks = true;
let queue = [], current = null, busy = false, failures = 0;

const message = (e) => String(e?.message ?? e);
const isFatalError = (msg) =>
  /out of memory|\boom\b|bad_alloc|allocation failed|memory access out of bounds|out of bounds memory|aborted\(/i.test(msg);

// onnxruntime-web on one thread runs synchronously, so awaiting run() never lets a cancel message in.
// A MessageChannel round trip yields immediately without setTimeout's 4 ms clamp.
const channel = new MessageChannel();
let wake;
channel.port1.onmessage = () => wake();
const breathe = () => new Promise((r) => { wake = r; channel.port2.postMessage(0); });

async function hasAdapter() {
  try { return !!(await navigator.gpu?.requestAdapter()); } catch { return false; }
}

async function importOrt(gpu, ortBase, threads) {
  const o = await import(new URL(gpu ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs', ortBase).href);
  o.env.wasm.wasmPaths = ortBase;
  o.env.wasm.numThreads = threads ?? (self.crossOriginIsolated ? Math.min(4, navigator.hardwareConcurrency || 1) : 1);
  o.env.logLevel = 'error';
  return o;
}

const T = (type, data, dims) => new ort.Tensor(type, data, dims);
const free = (t) => { if (t?.location === 'gpu-buffer') t.dispose(); };

function pickGreedy(logits, seen) {
  let bestId = 0;
  let bestVal = -Infinity;
  for (let i = 0; i < VOCAB_SIZE; i++) {
    let v = logits[i];
    if (seen.has(i)) v = v > 0 ? v / REP_PENALTY : v * REP_PENALTY;
    if (v > bestVal) {
      bestVal = v;
      bestId = i;
    }
  }
  return bestId;
}

function l1Diff(a, b) {
  let sum = 0;
  for (let i = 0; i < HIDDEN_SIZE; i++) sum += Math.abs(a[i] - b[i]);
  return sum;
}

async function load({ base, device = 'wasm', ortBase, threads, stream = true }) {
  streamChunks = stream;
  let gpu = device === 'webgpu' && await hasAdapter();
  let note = '';

  const files = ASSETS.map(([file, size]) => ({ file, size, part: 0 }));
  const total = files.reduce((a, f) => a + f.size, 0);
  let shown = 0;
  const report = () => {
    const fraction = files.reduce((a, f) => a + f.part * f.size, 0) / total;
    if (fraction - shown >= 0.005 || (fraction === 1 && shown < 1)) {
      postMessage({ type: 'progress', fraction: (shown = fraction) });
    }
  };
  const fetchAsset = async (i) => {
    const f = files[i];
    const bytes = await cachedFetch(base + f.file, (n) => {
      f.part = Math.max(f.part, Math.min(n / f.size, 0.99));
      report();
    });
    f.part = 1;
    report();
    return bytes;
  };

  // Parse the tokenizer first so its raw JSON bytes can be GC'd before allocating ONNX sessions.
  {
    const tokBytes = await fetchAsset(0);
    tokenizer = createTokenizer(JSON.parse(new TextDecoder().decode(tokBytes)));
  }

  // Load and instantiate each ONNX graph sequentially so raw model buffers are freed between sessions.
  const createSessions = async (provider) => {
    const opts = {
      executionProviders: [provider],
      logSeverityLevel: 3,
      logVerbosityLevel: 0,
      ...(provider === 'wasm' ? { enableCpuMemArena: false } : {}),
    };
    let bb = null;
    let dec = null;
    try {
      {
        const bytes = await fetchAsset(1);
        bb = await ort.InferenceSession.create(bytes, opts);
      }
      {
        const bytes = await fetchAsset(2);
        dec = await ort.InferenceSession.create(bytes, opts);
      }
    } catch (e) {
      await Promise.allSettled([bb?.release(), dec?.release()]);
      throw e;
    }
    backbone = bb;
    decoder = dec;
  };

  if (gpu) {
    try {
      ort = await importOrt(true, ortBase, threads);
      await createSessions('webgpu');
      const probe = [];
      await synthSentence('hello.', () => false, (audio) => probe.push(...audio), 12);
      if (!probe.length || !probe.every(Number.isFinite)) throw new Error('WebGPU produced no usable audio');
      backend = 'webgpu';
      (await ort.env.webgpu.device)?.lost.then((i) =>
        postMessage({ type: 'error', fatal: true, message: 'GPU device lost: ' + i.message }),
      );
    } catch (e) {
      note = 'webgpu failed: ' + message(e);
      console.warn('Soprano TTS, ' + note);
      await Promise.allSettled([backbone?.release(), decoder?.release()]);
      backbone = decoder = null;
      gpu = false;
    }
  }

  if (!gpu) {
    ort = await importOrt(false, ortBase, threads);
    await createSessions('wasm');
    backend = 'wasm';
  }

  postMessage({ type: 'loaded', backend, note });
}

async function decodeWindow(windowStates, run) {
  const len = windowStates.length;
  const input = new Float32Array(HIDDEN_SIZE * len);
  for (let t = 0; t < len; t++) {
    const h = windowStates[t];
    for (let c = 0; c < HIDDEN_SIZE; c++) input[c * len + t] = h[c];
  }
  const out = await run(decoder, { hidden_states: T('float32', input, [1, HIDDEN_SIZE, len]) });
  return out ? out.audio.data : null;
}

async function synthSentence(sentence, cancelled, onChunk, maxTokensOverride) {
  const run = async (session, feeds) => {
    await breathe();
    return cancelled() ? null : session.run(feeds);
  };

  const promptIds = tokenizer.encodePrompt(sentence, 256);
  const maxSteps = Math.min(maxTokensOverride ?? 384, MAX_POSITIONS - promptIds.length);
  if (maxSteps <= 0) return;

  const past = {};
  for (let i = 0; i < NUM_LAYERS; i++) {
    past[`past_key_values.${i}.key`] = T('float32', new Float32Array(0), [1, 1, 0, HEAD_DIM]);
    past[`past_key_values.${i}.value`] = T('float32', new Float32Array(0), [1, 1, 0, HEAD_DIM]);
  }

  const seen = new Set(promptIds);
  let inputIds = promptIds;
  let pastLen = 0;

  // Sliding hidden-state window: windowBase is the global index of window[0].
  let window = [];
  let windowBase = 0;
  let emitted = 0; // number of 2048-sample intervals already emitted
  let prevHidden = null;
  let repeatRun = 0;
  let fresh = true;

  const emitIntervalRange = async (targetInterval, isFinal = false) => {
    const total = windowBase + window.length;
    if (total < 2 || targetInterval <= emitted) return true;
    const winStart = Math.max(windowBase, emitted - RECEPTIVE_FIELD);
    const slice = window.slice(winStart - windowBase);
    const audio = await decodeWindow(slice, run);
    if (!audio) return false;
    const startSample = (emitted - winStart) * TOKEN_SIZE;
    const endSample = Math.min(audio.length, (targetInterval - winStart) * TOKEN_SIZE);
    if (endSample > startSample) {
      const chunk = new Float32Array(audio.subarray(startSample, endSample));
      if (fresh) {
        // Gentle 5 ms fade-in avoids a click on the first buffer.
        const fade = Math.min(chunk.length, SAMPLE_RATE / 200);
        for (let k = 0; k < fade; k++) chunk[k] *= k / fade;
        fresh = false;
      }
      if (!streamChunks && isFinal) {
        // Gentle 5 ms fade-out ensures a clean tail at sentence/blob boundaries on HTML5 <audio>.
        const fade = Math.min(chunk.length, SAMPLE_RATE / 200);
        for (let k = 0; k < fade; k++) chunk[chunk.length - 1 - k] *= k / fade;
      }
      onChunk(chunk, isFinal || !streamChunks);
    }
    emitted = targetInterval;
    // Discard hidden states outside the left receptive field to bound memory to O(1).
    const keepFrom = Math.max(windowBase, emitted - RECEPTIVE_FIELD);
    if (keepFrom > windowBase) {
      window = window.slice(keepFrom - windowBase);
      windowBase = keepFrom;
    }
    return true;
  };

  try {
    for (let step = 0; step <= maxSteps; step++) {
      const seqLen = inputIds.length;
      const totalLen = pastLen + seqLen;
      const posIds = new BigInt64Array(seqLen);
      for (let i = 0; i < seqLen; i++) posIds[i] = BigInt(pastLen + i);

      const out = await run(backbone, {
        input_ids: T('int64', BigInt64Array.from(inputIds, BigInt), [1, seqLen]),
        attention_mask: T('int64', new BigInt64Array(totalLen).fill(1n), [1, totalLen]),
        position_ids: T('int64', posIds, [1, seqLen]),
        ...past,
      });
      if (!out) return;

      for (let i = 0; i < NUM_LAYERS; i++) {
        free(past[`past_key_values.${i}.key`]);
        free(past[`past_key_values.${i}.value`]);
        past[`past_key_values.${i}.key`] = out[`present.${i}.key`];
        past[`past_key_values.${i}.value`] = out[`present.${i}.value`];
      }
      pastLen = totalLen;

      const lastLogits = out.logits.data.subarray((seqLen - 1) * VOCAB_SIZE, seqLen * VOCAB_SIZE);
      const nextTok = pickGreedy(lastLogits, seen);

      if (step > 0) {
        const h = new Float32Array(out.last_hidden_state.data.subarray((seqLen - 1) * HIDDEN_SIZE, seqLen * HIDDEN_SIZE));
        window.push(h);
        if (prevHidden) {
          if (l1Diff(prevHidden, h) < HALLUCINATION_DIFF_THRESHOLD) repeatRun++;
          else if (repeatRun > 0) repeatRun--;
          if (repeatRun > HALLUCINATION_MAX_RUN) break;
        }
        prevHidden = h;

        // Stream chunks once enough right-context tokens have accumulated.
        // In sentence mode (HTML5 <audio> on iOS), decode each sentence in one pass so playback
        // never hits a mid-sentence <audio> track-switch gap (only splitting >4 s run-ons).
        const total = windowBase + window.length;
        const needed = streamChunks
          ? (emitted === 0 ? FIRST_CHUNK_TOKENS : STREAM_CHUNK_TOKENS)
          : SENTENCE_MAX_CHUNK_TOKENS;
        const readyTarget = total - RECEPTIVE_FIELD;
        if (readyTarget - emitted >= needed) {
          if (!(await emitIntervalRange(readyTarget, false))) return;
        }
      }

      if (nextTok === STOP_ID || step === maxSteps) break;
      seen.add(nextTok);
      inputIds = [nextTok];
    }

    // Flush the remaining tail of the sentence.
    const finalTarget = windowBase + window.length - 1;
    await emitIntervalRange(finalTarget, true);
  } finally {
    Object.values(past).forEach(free);
  }
}

async function say(item) {
  const t0 = performance.now();
  const cancelled = () => item.cancelled;
  let chunks = 0;
  let firstMs = null;

  for (const sentence of prepareSentences(item.text)) {
    await synthSentence(sentence, cancelled, (audio, flush) => {
      chunks++;
      firstMs ??= Math.round(performance.now() - t0);
      postMessage({ type: 'chunk', id: item.id, audio, sampleRate: SAMPLE_RATE, flush }, [audio.buffer]);
    });
    if (item.cancelled) return;
  }

  postMessage({ type: 'done', id: item.id, stats: { chunks, firstMs, totalMs: Math.round(performance.now() - t0) } });
}

async function pump() {
  if (busy) return;
  busy = true;
  while ((current = queue.shift())) {
    try {
      await say(current);
      failures = 0;
    } catch (e) {
      // OOM/WASM abort or two failures in a row means the runtime itself is gone: ask to be rebuilt.
      const msg = message(e);
      postMessage({ type: 'error', id: current.id, fatal: isFatalError(msg) || ++failures > 1, message: msg });
    }
  }
  busy = false;
}

let loading;
onmessage = ({ data: m }) => {
  if (m.type === 'load') {
    loading = load(m);
    loading.catch((e) => postMessage({ type: 'error', fatal: true, message: message(e) }));
  } else if (m.type === 'say') {
    queue.push({ id: m.id, text: String(m.text) });
    loading.then(pump, () => {});
  } else if (m.type === 'cancel') {
    queue = queue.filter((q) => q.id !== m.id);
    if (current?.id === m.id) current.cancelled = true;
  } else if (m.type === 'cancelAll') {
    queue = [];
    if (current) current.cancelled = true;
  }
};
