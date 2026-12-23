// Loads a bundle with onnxruntime-web's wasm backend (in Node) and runs one step of each graph.
// usage: node smoke.mjs BUNDLE_DIR ORT_WEB_PACKAGE_DIR   (e.g. node_modules/onnxruntime-web, version 1.31.1)
import { readFileSync } from 'node:fs';
import { join, resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

const [bundle, pkg] = process.argv.slice(2);
const ort = await import(pathToFileURL(resolve(pkg, 'dist/ort.wasm.min.mjs')));
ort.env.wasm.numThreads = 1;
const man = JSON.parse(readFileSync(join(bundle, 'manifest.json'), 'utf8'));
const T = (type, data, dims) => new ort.Tensor(type, data, dims);
const zeros = (type, dims, fill = 0) => {
  const n = dims.reduce((a, b) => a * b, 1);
  if (type === 'int64') return T(type, new BigInt64Array(n), dims);
  if (type === 'bool') return T(type, new Uint8Array(n).fill(fill), dims);
  return T(type, new Float32Array(n).fill(fill), dims);
};
const load = (k) => ort.InferenceSession.create(readFileSync(join(bundle, man.models[k])), { executionProviders: ['wasm'] });

const main = await load('flow_lm_main');
const feeds = { sequence: zeros('float32', [1, 1, 32], NaN), text_embeddings: zeros('float32', [1, 3, man.conditioning_dim], 0.01) };
man.flow_layers.forEach((l, i) => {
  feeds[`cache_${i}`] = zeros('float32', [2, 1, 0, l.heads, l.head_dim]);
  feeds[`offset_${i}`] = zeros('int64', [1]);
});
let t = performance.now();
const r = await main.run(feeds);
console.log('flow_lm_main ok', r.conditioning.dims, 'eos', r.eos_logit.data[0].toFixed(2), `${Math.round(performance.now() - t)} ms`);

const flow = await load('flow_lm_flow');
const f = await flow.run({ c: r.conditioning, s: zeros('float32', [1, 1]), t: zeros('float32', [1, 1], 1), x: zeros('float32', [1, 32], 0.1) });
console.log('flow_lm_flow ok', f.flow_dir.dims);

const dec = await load('mimi_decoder');
const state = { latent: zeros('float32', [1, 1, 32], 0.1) };
man.mimi_states.forEach((e, i) => { state[`mimi_${i}`] = zeros(e.dtype, e.shape, e.key === 'first' ? 1 : 0); });
t = performance.now();
const a = await dec.run(state);
console.log('mimi_decoder ok', a.audio.dims, `${Math.round(performance.now() - t)} ms`);
if (![r.conditioning, f.flow_dir, a.audio].every((x) => Array.from(x.data).every(Number.isFinite))) throw new Error('non-finite output');
