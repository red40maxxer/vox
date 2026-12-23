// Pocket TTS (Kyutai) on ONNX Runtime Web, in a module worker. The generation loop is a port of
// export/generate_onnx.py from Vincweb/pocket-tts-english-onnx.
//
// in:  {type:'load', base, voice, device, ortBase} | {type:'say', id, text, after} | {type:'cancel', id} | {type:'cancelAll'}
// out: {type:'progress', fraction} | {type:'loaded', backend, note} | {type:'chunk', id, audio, sampleRate}
//      | {type:'done', id, stats} | {type:'error', id, fatal, message}
import { cachedFetch } from './fetch-cache.js';

let ort, man, main, flow, dec, table, pieces, maxPiece, unkScore, voice, backend;
let queue = [], current = null, busy = false, failures = 0;

const message = (e) => String(e?.message ?? e);

// onnxruntime-web on one thread runs synchronously, so awaiting run() never lets a cancel message in.
// A MessageChannel round trip does, without the 4 ms clamp of setTimeout.
const channel = new MessageChannel();
let wake;
channel.port1.onmessage = () => wake();
const breathe = () => new Promise((r) => { wake = r; channel.port2.postMessage(0); });

// float16 bits -> float32
function f16(u16) {
  const out = new Float32Array(u16.length);
  for (let i = 0; i < u16.length; i++) {
    const h = u16[i], s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, m = h & 0x3ff;
    out[i] = e === 0 ? s * 2 ** -14 * (m / 1024) : e === 31 ? (m ? NaN : s * Infinity) : s * 2 ** (e - 15) * (1 + m / 1024);
  }
  return out;
}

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

async function load({ base, voice: name, device = 'auto', ortBase, threads }) {
  let gpu = device === 'webgpu' || (device === 'auto' && await hasAdapter());
  let note = '';
  const manifestBytes = await cachedFetch(base + 'manifest.json');
  man = JSON.parse(new TextDecoder().decode(manifestBytes));
  name ??= man.default_voice;
  const v = man.voices[name];
  if (!v) throw new Error('unknown voice: ' + name);

  // [file, approximate size]; manifest.sizes (file -> bytes) is used when present.
  // manifest.models is the set for WebGPU (q4), manifest.models_wasm the faster one for WASM (int8)
  const setFor = (gpu) => (gpu ? man.models : man.models_wasm ?? man.models);
  const modelEntries = (models) => [
    [models.flow_lm_main, 70e6],
    [models.flow_lm_flow, 10e6],
    [models.mimi_decoder, 22e6],
  ];
  const makeFetcher = (entries) => {
    const files = entries.map(([file, guess]) => ({ file, size: man.sizes?.[file] ?? guess, part: 0 }));
    const total = files.reduce((a, f) => a + f.size, 0);
    let shown = 0;
    const report = () => {
      const fraction = files.reduce((a, f) => a + f.part * f.size, 0) / total;
      if (fraction - shown >= 0.005 || (fraction === 1 && shown < 1)) postMessage({ type: 'progress', fraction: shown = fraction });
    };
    return async (i) => {
      const f = files[i];
      const bytes = await cachedFetch(base + f.file, (n) => { f.part = Math.max(f.part, Math.min(n / f.size, 0.99)); report(); });
      f.part = 1;
      report();
      return bytes;
    };
  };

  const fetchInitial = makeFetcher([
    ...modelEntries(setFor(gpu)),
    [man.text_embeddings.file ?? 'text_embeddings.f16', 8.2e6],
    [man.tokenizer, 0.25e6],
    [v.file, 3.1e6],
  ]);

  // Parse the small shared assets first so their raw byte buffers can be GC'd before loading the ONNX graphs.
  {
    const tableBytes = await fetchInitial(3);
    table = new Uint16Array(tableBytes.buffer, tableBytes.byteOffset, tableBytes.byteLength / 2);
  }
  {
    const tok = JSON.parse(new TextDecoder().decode(await fetchInitial(4)));
    pieces = new Map(); maxPiece = 0; let min = 0;
    tok.model.vocab.forEach(([p, s], i) => { pieces.set(p, [i, s]); maxPiece = Math.max(maxPiece, [...p].length); min = Math.min(min, s); });
    unkScore = min - 10;
  }
  {
    const voiceBytes = await fetchInitial(5);
    const all = f16(new Uint16Array(voiceBytes.buffer, voiceBytes.byteOffset, voiceBytes.byteLength / 2));
    let at = 0;
    voice = man.flow_layers.map((l, i) => {
      const n = v.offsets[i], length = 2 * n * l.heads * l.head_dim;
      const layer = { cache: all.subarray(at, at + length), n, l };
      at += length;
      return layer;
    });
  }

  // Load and instantiate one ONNX model at a time so raw model buffers are released before the next session allocates.
  const create = async (provider, fetchModel) => {
    // keep the attention cache on the GPU: copying it out and back every step costs more than the model
    const cache = provider === 'webgpu' ? { preferredOutputLocation: Object.fromEntries(man.flow_layers.map((_, i) => [`out_cache_${i}`, 'gpu-buffer'])) } : {};
    const wasmOpts = provider === 'wasm' ? { enableCpuMemArena: false } : {};
    const made = [];
    try {
      for (let i = 0; i < 3; i++) {
        const bytes = await fetchModel(i);
        made.push(await ort.InferenceSession.create(bytes, {
          executionProviders: [provider],
          logSeverityLevel: 3,
          logVerbosityLevel: 0,
          ...wasmOpts,
          ...(i === 0 ? cache : {}),
        }));
      }
    } catch (e) {
      await Promise.allSettled(made.map((s) => s.release()));
      throw e;
    }
    [main, flow, dec] = made;
  };

  if (gpu) {
    try {
      ort = await importOrt(true, ortBase, threads);
      await create('webgpu', fetchInitial);
      // shader and kernel errors only show up on the first run, so try one frame now
      const heard = [];
      await synth(encode('Hello.'), 1, 1, () => false, (audio) => heard.push(...audio));
      if (!heard.length || !heard.every(Number.isFinite)) throw new Error('WebGPU produced no usable audio');
      backend = 'webgpu';
      (await ort.env.webgpu.device)?.lost.then((i) => postMessage({ type: 'error', fatal: true, message: 'GPU device lost: ' + i.message }));
    } catch (e) {
      note = 'webgpu failed: ' + message(e);
      console.warn('Pocket TTS, ' + note);
      await Promise.allSettled([main, flow, dec].map((s) => s?.release()));
      main = flow = dec = null;
      gpu = false;
    }
  }
  if (!gpu) {
    // fell back from WebGPU: fetch the WASM set (cached after the first time)
    const fetchWasm = note ? makeFetcher(modelEntries(setFor(false))) : fetchInitial;
    ort = await importOrt(false, ortBase, threads);
    await create('wasm', fetchWasm);
    backend = 'wasm';
  }
  postMessage({ type: 'loaded', backend, note });
}

// Unigram (SentencePiece) with Metaspace + byte fallback, as tokenizer.json describes
function encode(text) {
  const ids = [];
  for (const w of ('▁' + text.replace(/ /g, '▁')).split(/(?=▁)/)) {
    const ch = [...w], n = ch.length, best = new Float64Array(n + 1).fill(-Infinity), back = new Array(n + 1);
    best[0] = 0;
    for (let e = 1; e <= n; e++) for (let s = Math.max(0, e - maxPiece); s < e; s++) {
      const p = pieces.get(ch.slice(s, e).join(''));
      const sc = p ? p[1] : e - s === 1 ? unkScore : null;
      if (sc !== null && best[s] + sc > best[e]) { best[e] = best[s] + sc; back[e] = [s, p ? p[0] : null]; }
    }
    const out = [];
    for (let e = n; e > 0;) {
      const [s, id] = back[e];
      if (id !== null) out.unshift(id);
      else out.unshift(...[...new TextEncoder().encode(ch[s])].map((b) => pieces.get(`<0x${b.toString(16).toUpperCase().padStart(2, '0')}>`)[0]));
      e = s;
    }
    ids.push(...out);
  }
  return ids;
}

const OPENERS = `"'\u201c\u2018(\\[\u00ab`, CLOSERS = `"'\u201d\u2019)\\]\u00bb`;
function prepare(text) {
  // Pocket's SentencePiece vocab only has ASCII apostrophes/quotes and "..." (not iOS smart
  // punctuation); byte-falling back on curly ’ breaks contractions, and Ok/ok splits into "O"+"k".
  text = text
    .replace(/[\u2018\u2019\u02bc]/g, "'")
    .replace(/[\u201c\u201d]/g, '"')
    .replace(/\u2026/g, '...')
    .replace(/[\s\u00a0\u2000-\u200b\u202f]+/g, ' ')
    .trim()
    .replace(/\b(?:o\.k\.(?![\p{L}\p{N}])|ok\b)/giu, 'okay');
  const guess = text.split(/\s+/).length <= 4 ? 3 : 1;
  const st = text.length - text.replace(new RegExp(`^[${OPENERS}]+`), '').length;
  if (st < text.length) text = text.slice(0, st) + text[st].toUpperCase() + text.slice(st + 1);
  const core = text.replace(new RegExp(`[${CLOSERS} ]+$`), ''), closers = text.slice(core.length).trim();
  if (core && !'.!?\u2026'.includes(core.at(-1))) text = /[,;:\-\u2013\u2014]$/.test(core) ? core.replace(/[,;:\-\u2013\u2014 ]+$/, '') + '.' + closers : text + '.';
  return [text, guess];
}

// Long input is generated a few sentences at a time (manifest.max_tokens_per_chunk), each from the voice state.
function split(text) {
  const max = man.max_tokens_per_chunk ?? 50, fits = (s) => encode(prepare(s)[0]).length <= max;
  text = text.trim();
  if (!text) return [];
  if (fits(text)) return [text];
  const units = text.split(/(?<=[.!?\u2026])\s+/).flatMap((s) => (fits(s) ? [s] : s.split(/\s+/)));
  const parts = [];
  for (const u of units) {
    const joined = parts.length ? parts.at(-1) + ' ' + u : u;
    if (parts.length && fits(joined)) parts[parts.length - 1] = joined;
    else parts.push(u);
  }
  return parts;
}

const T = (type, data, dims) => new ort.Tensor(type, data, dims);
const gauss = () => Math.sqrt(-2 * Math.log(1 - Math.random())) * Math.cos(2 * Math.PI * Math.random());
const free = (t) => { if (t?.location === 'gpu-buffer') t.dispose(); };
const carry = (feeds, result, names) => names.forEach((n) => { if (n.startsWith('out_')) { free(feeds[n.slice(4)]); feeds[n.slice(4)] = result[n]; } });

// Runs one chunk of tokens, handing each 80 ms frame to onFrame. cancelled() is checked before every run.
async function synth(ids, after, maxSteps, cancelled, onFrame) {
  const run = async (session, feeds) => {
    await breathe();
    return cancelled() ? null : session.run(feeds);
  };
  const feeds = {};
  try {
    await generate(feeds, ids, after, maxSteps, run, onFrame);
  } finally { // the attention cache lives in GPU buffers, which are not garbage collected
    Object.values(feeds).forEach(free);
  }
}

async function generate(feeds, ids, after, maxSteps, run, onFrame) {
  voice.forEach(({ cache, n, l }, i) => { feeds[`cache_${i}`] = T('float32', cache, [2, 1, n, l.heads, l.head_dim]); feeds[`offset_${i}`] = T('int64', BigInt64Array.of(BigInt(n)), [1]); });
  const emb = new Float32Array(ids.length * 1024);
  ids.forEach((t, j) => emb.set(f16(table.subarray(t * 1024, t * 1024 + 1024)), j * 1024));
  let r = await run(main, { sequence: T('float32', new Float32Array(0), [1, 0, 32]), text_embeddings: T('float32', emb, [1, ids.length, 1024]), ...feeds });
  if (!r) return;
  carry(feeds, r, main.outputNames);
  const mimi = {};
  man.mimi_states.forEach((e, i) => {
    const n = e.shape.reduce((a, b) => a * b, 1);
    mimi[`mimi_${i}`] = e.dtype === 'bool' ? T('bool', new Uint8Array(n).fill(e.key === 'first' ? 1 : 0), e.shape)
      : e.dtype === 'int64' ? T('int64', new BigInt64Array(n), e.shape) : T('float32', new Float32Array(n), e.shape);
  });
  const empty = T('float32', new Float32Array(0), [1, 0, man.conditioning_dim]);
  let latent = T('float32', new Float32Array(32).fill(NaN), [1, 1, 32]);
  const std = Math.sqrt(man.temperature);
  let eos = null;
  for (let step = 0; step < maxSteps; step++) {
    r = await run(main, { sequence: latent, text_embeddings: empty, ...feeds });
    if (!r) return;
    carry(feeds, r, main.outputNames);
    if (r.eos_logit.data[0] > man.eos_threshold && eos === null && step >= man.min_frames_before_eos) eos = step;
    if (eos !== null && step >= eos + after) break;
    const x = Float32Array.from({ length: 32 }, () => gauss() * std);
    const f = await run(flow, { c: r.conditioning, s: T('float32', Float32Array.of(0), [1, 1]), t: T('float32', Float32Array.of(1), [1, 1]), x: T('float32', x, [1, 32]) });
    if (!f) return;
    const d = f.flow_dir.data;
    for (let k = 0; k < 32; k++) x[k] += d[k];
    latent = T('float32', x, [1, 1, 32]);
    // stream: decode each frame as soon as it exists (the decoder keeps its own state)
    const o = await run(dec, { latent, ...mimi });
    if (!o) return;
    carry(mimi, o, dec.outputNames);
    onFrame(new Float32Array(o.audio.data));
  }
}

async function say(item) {
  const t0 = performance.now();
  const cancelled = () => item.cancelled;
  let frames = 0, firstMs = null;
  for (const part of split(item.text)) {
    const [prepared, guess] = prepare(part);
    const ids = encode(prepared);
    const after = item.after ?? man.frames_after_eos ?? guess + 2;
    const maxSteps = Math.ceil((ids.length / man.tokens_per_second + man.gen_seconds_padding) * man.frame_rate);
    let fresh = true;
    await synth(ids, after, maxSteps, cancelled, (audio) => {
      if (fresh) { // fade in, or the first frame clicks
        const fade = Math.min(audio.length, man.sample_rate / 200);
        for (let k = 0; k < fade; k++) audio[k] *= k / fade;
        fresh = false;
      }
      frames++;
      firstMs ??= Math.round(performance.now() - t0);
      postMessage({ type: 'chunk', id: item.id, audio, sampleRate: man.sample_rate }, [audio.buffer]);
    });
    if (item.cancelled) return;
    postMessage({ type: 'flush', id: item.id });
  }
  postMessage({ type: 'done', id: item.id, stats: { frames, firstMs, totalMs: Math.round(performance.now() - t0) } });
}

const isFatalError = (msg) => /out of memory|\boom\b|bad_alloc|allocation failed|memory access out of bounds|out of bounds memory|aborted\(/i.test(msg);

async function pump() {
  if (busy) return;
  busy = true;
  while ((current = queue.shift())) {
    try {
      await say(current);
      failures = 0;
    } catch (e) {
      // OOM/WASM abort or two failures in a row means the runtime itself is gone: ask to be rebuilt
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
    queue.push({ id: m.id, text: String(m.text), after: m.after });
    loading.then(pump, () => {});
  } else if (m.type === 'cancel') {
    queue = queue.filter((q) => q.id !== m.id);
    if (current?.id === m.id) current.cancelled = true;
  } else if (m.type === 'cancelAll') {
    queue = [];
    if (current) current.cancelled = true;
  }
};
