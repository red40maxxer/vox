// End-to-end test in headless Chrome (phone viewport).
// Usage: npm i --no-save puppeteer-core && node test/e2e.mjs
// Set CHROME to your Chrome/Edge executable if it is not found.
// Set BASE=https://your-site to test a deployment instead of a local server.
// The Pocket model comes from spike/pocket/model locally and from Hugging Face with BASE; POCKET_BASE overrides.
// POCKET_DEVICE=webgpu tests the WebGPU path (default: wasm).
import puppeteer from 'puppeteer-core';
import { mkdtempSync, rmSync, existsSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { serve } from './serve.mjs';

const chrome = process.env.CHROME || [
  'C:/Program Files/Google/Chrome/Application/chrome.exe',
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome',
].find(existsSync);
const base = process.env.BASE || 'http://localhost:8799/';
const server = process.env.BASE ? null : serve(8799);
const pocketBase = process.env.POCKET_BASE || (process.env.BASE ? '' : '/spike/pocket/model/');
const sopranoBase = process.env.SOPRANO_BASE || '';
// match on origin + path only: the page's own URL carries pocketBase/sopranoBase in its query
const isModel = (url) => { const u = url.split('?')[0]; return /huggingface\.co|\.hf\.co|\.onnx$|\.f16$|tokenizer\.json$|manifest\.json$/.test(u) || (pocketBase !== '' && u.includes(pocketBase)) || (sopranoBase !== '' && u.includes(sopranoBase)); };
const profile = mkdtempSync(join(tmpdir(), 'vox-e2e-'));
const browser = await puppeteer.launch({ executablePath: chrome, headless: 'new', userDataDir: profile, protocolTimeout: 900000 });
const page = await browser.newPage();
await page.emulate({ viewport: { width: 390, height: 844, isMobile: true, hasTouch: true }, userAgent: 'Mozilla/5.0 (Linux; Android 14) Mobile' });
const errors = [], requests = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
page.on('request', (r) => requests.push(r.url()));
await page.evaluateOnNewDocument(() => {
  // Record what would be heard: neural audio buffers, HTML5 <audio> blobs, and system-voice utterances.
  window.played = []; window.starts = []; window.sys = []; window.ctxs = []; window.workers = [];
  window.htmlPlayed = []; window.htmlUnlocks = 0; window.revokedBlobs = [];
  const AC = window.AudioContext;
  window.AudioContext = class extends AC { constructor(...a) { super(...a); window.ctxs.push(this); } };
  // said: texts sent to the Pocket worker; done: how many it finished generating
  window.said = []; window.done = 0;
  const W = window.Worker;
  window.Worker = class extends W {
    constructor(u, o) { super(u, o); window.workers.push(this); this.addEventListener('message', (e) => e.data?.type === 'done' && window.done++); }
    postMessage(m, ...a) { if (m?.type === 'say') window.said.push(m.text); super.postMessage(m, ...a); }
  };
  const start = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (...a) { if (this.buffer?.length > 1) { window.played.push(this.context.state); window.starts.push(a[0] ?? 0); } return start.apply(this, a); }; // skip the 1-sample iOS unlock sound
  const htmlPlay = HTMLAudioElement.prototype.play;
  HTMLAudioElement.prototype.play = function (...a) {
    if (this.src.startsWith('blob:')) window.htmlPlayed.push(this.src);
    else if (this.src.startsWith('data:audio/wav')) window.htmlUnlocks++;
    return htmlPlay.apply(this, a);
  };
  const revoke = URL.revokeObjectURL.bind(URL);
  URL.revokeObjectURL = (u) => { if (String(u).startsWith('blob:')) window.revokedBlobs.push(u); return revoke(u); };
  speechSynthesis.speak = (u) => window.sys.push(u.text);
});

let failed = 0;
const check = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) failed++; };
const $ = (sel) => page.$eval(sel, (e) => e.value ?? e.textContent);
const ready = (timeout = 300000) => page.waitForFunction(() => /READY/.test(document.getElementById('mode').textContent) || /FAILED/.test(document.getElementById('status').textContent), { timeout });
async function speakAndHear(text) {
  const n = await page.evaluate(() => window.played.length);
  await page.type('#text', text);
  const t = Date.now();
  await page.click('#speak');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 60000 }, n);
  return { ms: Date.now() - t, state: await page.evaluate(() => window.played.at(-1)) };
}

async function speakWord(word) {
  const n = await page.evaluate(() => window.played.length);
  const t = Date.now();
  await page.type('#text', word);
  await page.waitForFunction((k) => window.played.length > k, { timeout: 30000 }, n);
  speakWord.ms = Date.now() - t;
  return { state: await page.evaluate(() => window.played.at(-1)) };
}

try {
  await page.goto(base + '?debug' + (pocketBase && '&pocketBase=' + encodeURIComponent(pocketBase)) + (process.env.POCKET_DEVICE ? '&pocketDevice=' + process.env.POCKET_DEVICE : '') + (sopranoBase && '&sopranoBase=' + encodeURIComponent(sopranoBase)) + (process.env.SOPRANO_DEVICE ? '&sopranoDevice=' + process.env.SOPRANO_DEVICE : ''));
  check(await page.evaluate(() => crossOriginIsolated), 'page is cross-origin isolated');
  check((await $('#voice')) === 'en_US-joe-medium', 'the default voice is still Joe');
  check(await page.$eval('#voice option', (o) => o.value === 'pocket:alba'), 'Pocket is listed first');
  check((await page.$$('#voice optgroup[label*="nano"] option')).length === 2, 'Kitten nano is slimmed down to 2 voices');
  await page.type('#text', 'Hello');
  await page.keyboard.press('Enter');
  check((await page.evaluate(() => window.sys))[0] === 'Hello', 'Enter speaks with system voice before a neural voice is loaded');
  check((await $('#text')) === '', 'text clears after speaking');

  check(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), 'button row fits a phone screen');
  await page.click('#words');
  await page.type('#text', 'hi there, fri');
  check((await page.evaluate(() => window.sys)).slice(1).join('|') === 'hi|there,', 'word mode speaks each finished word with the system voice');
  await page.keyboard.press('Enter');
  check((await page.evaluate(() => window.sys)).at(-1) === 'fri', 'Enter in word mode speaks the unfinished word');
  check((await page.$eval('#history button', (b) => b.textContent)) === 'hi there, fri', 'word mode saves the whole sentence to history');
  await page.click('#words');

  let t = Date.now();
  await page.click('#load');
  await ready();
  check(/READY/.test(await $('#mode')), `neural voice ready (first load ${Date.now() - t} ms)`);
  const r = await speakAndHear('I need some water, please.');
  check(r.state === 'running', `neural speech plays (${r.ms} ms to first audio)`);

  check((await page.$$('#history button')).length === 3, 'history keeps every phrase');
  const n = await page.evaluate(() => window.played.length);
  await page.click('#history button');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 10000 }, n);
  check(true, 'tapping history speaks again');

  await page.type('#text', 'One long sentence goes here for a while. Another sentence follows it. And a third one.');
  await page.click('#speak');
  await new Promise((res) => setTimeout(res, 1000));
  await page.click('#stop');
  const m = await page.evaluate(() => window.played.length);
  await new Promise((res) => setTimeout(res, 3000));
  check(await page.evaluate((k) => window.played.length === k, m), 'stop cancels the rest');
  check(!/ERROR/.test(await $('#status')), 'stop shows no error: ' + await $('#status'));

  await page.type('#text', 'draft');
  await page.click('#clear');
  check((await $('#text')) === '', 'clear empties the box');

  requests.length = 0;
  t = Date.now();
  await page.reload();
  await ready();
  check(/READY/.test(await $('#mode')), `reload auto-loads saved voice (${Date.now() - t} ms)`);
  check(!requests.some((u) => /download\.moonshine\.ai|\/voices\//.test(u)), 'reload re-downloads no model files');

  await page.select('#voice', 'en_GB-jenny_dioco-medium');
  await page.click('#load');
  await ready();
  check(/JENNY/i.test(await $('#mode')), 'switching to a British voice works');
  check((await speakAndHear('Could I have a cup of tea?')).state === 'running', 'British voice speaks');
  await page.click('#words');
  check((await speakWord('Tea ')).state === 'running', `Piper speaks a word at the space (${speakWord.ms} ms)`);
  await page.type('#text', 'one two three four five six seven eight ');
  await page.click('#stop');
  let p0 = await page.evaluate(() => window.played.length);
  await new Promise((res) => setTimeout(res, 3000));
  check(await page.evaluate((k) => window.played.length === k, p0), 'stop drops Piper words still being synthesized');
  await page.type('#text', 'ni');
  await page.click('#stop');
  p0 = await page.evaluate(() => window.played.length);
  await page.type('#text', 'ce ');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 30000 }, p0);
  await new Promise((res) => setTimeout(res, 1500));
  check(await page.evaluate((k) => window.played.length === k + 1, p0), 'a Piper word finished after stop is spoken whole, once');
  // Replacing a stuck AudioContext in Piper word mode must reset playbackTail (not schedule at the old clock).
  await page.evaluate(() => { const c = window.ctxs.at(-1); c.suspend(); c.resume = () => new Promise(() => {}); });
  await new Promise((res) => setTimeout(res, 300));
  const pTail = await page.evaluate(() => window.played.length);
  await page.type('#text', 'now ');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 30000 }, pTail);
  check(await page.evaluate(() => window.played.at(-1) === 'running' && window.starts.at(-1) < 2), 'Piper word mode resets playbackTail on a new AudioContext');
  await page.click('#clear');
  await page.click('#words');
  // If the OS kills Moonshine's worker it hangs silently: fall back after a while and rebuild the engine.
  const s0 = await page.evaluate(() => window.sys.length);
  await page.evaluate(() => window.workers.forEach((w) => w.terminate()));
  await page.type('#text', 'Engine is gone.');
  await page.click('#speak');
  await page.waitForFunction((k) => window.sys.length > k, { timeout: 20000 }, s0).catch(() => {});
  check(await page.evaluate((k) => window.sys.length > k, s0), 'a dead Piper engine falls back to the built-in voice');
  await page.waitForFunction(() => /JENNY/i.test(document.getElementById('mode').textContent), { timeout: 120000 }).catch(() => {});
  check((await speakAndHear('Back again.')).state === 'running', 'the Piper engine is rebuilt and speaks again');

  await page.select('#voice', 'kitten:pico:Otis');
  t = Date.now();
  await page.click('#load');
  await ready();
  check(/OTIS READY/i.test(await $('#mode')), `Kitten pico voice loads (${Date.now() - t} ms) ` + await $('#status'));
  const k = await speakAndHear('Could you open the window, please?');
  check(k.state === 'running', `Kitten pico voice speaks (${k.ms} ms to first audio)`);
  for (let i = 0; i < 3; i++) check((await speakAndHear('Again ' + i + '.')).state === 'running', 'repeat utterance ' + (i + 1) + ' plays');

  await page.click('#words');
  check(/WORDS/.test(await $('#mode')), 'word mode shows in the header');
  check(await page.$eval('#words', (b) => b.getAttribute('aria-pressed')) === 'true', 'word button shows pressed');
  check((await speakWord('Water ')).state === 'running', `Kitten pico speaks a word at the space (${speakWord.ms} ms)`);
  let w = await page.evaluate(() => window.played.length);
  await page.type('#text', 'please now');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 30000 }, w);
  await new Promise((res) => setTimeout(res, 2000));
  check(await page.evaluate((k) => window.played.length === k + 1, w), 'an unfinished word waits');
  await page.keyboard.press('Enter');
  await page.waitForFunction((k) => window.played.length > k + 1, { timeout: 30000 }, w);
  check((await $('#text')) === '', 'Enter in word mode speaks the last word and clears the box');
  await page.type('#text', 'one two three four five six seven eight ');
  await page.click('#stop');
  w = await page.evaluate(() => window.played.length);
  await new Promise((res) => setTimeout(res, 3000));
  check(await page.evaluate((k) => window.played.length === k, w), 'stop cancels queued words');
  await page.type('#text', 'ni');
  await page.click('#stop');
  w = await page.evaluate(() => window.played.length);
  await page.type('#text', 'ce ');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 30000 }, w);
  await new Promise((res) => setTimeout(res, 1500));
  check(await page.evaluate((k) => window.played.length === k + 1, w), 'a word finished after stop is spoken whole, once');
  await page.click('#clear');
  await page.click('#words');
  w = await page.evaluate(() => window.played.length);
  await page.type('#text', 'hello there ');
  await new Promise((res) => setTimeout(res, 2000));
  check(await page.evaluate((k) => window.played.length === k, w), 'normal mode waits for Enter');
  await page.click('#clear');

  // After an iOS screen lock the audio context can be left suspended with a resume() that never settles.
  await page.evaluate(() => { const c = window.ctxs.at(-1); c.suspend(); c.resume = () => new Promise(() => {}); });
  check((await speakAndHear('After the lock.')).state === 'running', 'speaks after the audio was suspended by a screen lock');
  // On Firefox iOS (WKWebView), switching apps can drop the hardware route while AudioContext still reports "running".
  const beforeBg = await page.evaluate(() => {
    const prev = window.ctxs.length;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
    document.dispatchEvent(new Event('visibilitychange'));
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });
    document.dispatchEvent(new Event('visibilitychange'));
    return prev;
  });
  check((await speakAndHear('After switching apps.')).state === 'running' && (await page.evaluate(() => window.ctxs.length)) > beforeBg, 'recreates AudioContext after backgrounding even when state stayed running');
  // A crashed Kitten worker: fall back to the built-in voice and rebuild the engine.
  let s = await page.evaluate(() => window.sys.length);
  await page.evaluate(() => window.workers.at(-1).dispatchEvent(new ErrorEvent('error', { message: 'crashed' })));
  await page.type('#text', 'Engine crashed.');
  await page.click('#speak');
  await page.waitForFunction((k) => window.sys.length > k, { timeout: 20000 }, s).catch(() => {});
  check(await page.evaluate((k) => window.sys.length > k, s), 'a crashed Kitten engine falls back to the built-in voice');
  await page.waitForFunction(() => /OTIS READY/i.test(document.getElementById('mode').textContent), { timeout: 120000 }).catch(() => {});
  check((await speakAndHear('Back again.')).state === 'running', 'the Kitten engine is rebuilt and speaks again');

  await page.select('#voice', 'kitten:nano:Grace');
  await page.click('#load');
  await ready();
  check(/GRACE READY/i.test(await $('#mode')), 'Kitten nano voice loads ' + await $('#status'));
  check((await speakAndHear('Thank you, that helps.')).state === 'running', 'Kitten nano voice speaks');
  await page.click('#words');
  check((await speakWord('Water ')).state === 'running', `Kitten nano speaks a word at the space (${speakWord.ms} ms)`);
  await page.click('#clear');
  await page.click('#words');

  // Soprano: 32 kHz neural voice downloaded from Hugging Face (cached on reload).
  const counts = () => page.evaluate(() => ({ said: window.said.length, done: window.done, played: window.played.length }));
  const finished = (k) => page.waitForFunction((d) => window.done > d, { timeout: 60000 }, k.done);
  const saidSince = (k) => page.evaluate((i) => window.said.slice(i).join('|'), k.said);

  requests.length = 0;
  await page.select('#voice', 'soprano:default');
  t = Date.now();
  await page.click('#load');
  await ready(900000);
  check(/SOPRANO READY/i.test(await $('#mode')), `Soprano voice loads (${Date.now() - t} ms) ` + await $('#status'));
  console.log('     ' + ((await $('#log')).match(/voice ready: soprano:.*/)?.[0] ?? 'no backend logged'));
  check(requests.some(isModel), 'the first Soprano load is seen fetching model files');
  const sp = await speakAndHear('Could you open the window, please?');
  check(sp.state === 'running', `Soprano voice speaks (${sp.ms} ms to first audio)`);
  for (let i = 0; i < 3; i++) check((await speakAndHear('Again ' + i + '.')).state === 'running', 'Soprano repeat utterance ' + (i + 1) + ' plays');

  await page.click('#stop');
  await page.click('#words');
  check((await speakWord('Water ')).state === 'running', `Soprano speaks a word at the space (${speakWord.ms} ms)`);
  await new Promise((res) => setTimeout(res, 2000));
  let c = await counts();
  await page.type('#text', 'please now');
  await finished(c);
  await new Promise((res) => setTimeout(res, 2000));
  check((await saidSince(c)) === 'please', 'Soprano: an unfinished word waits: ' + await saidSince(c));
  await page.keyboard.press('Enter');
  await page.waitForFunction((d) => window.done > d + 1, { timeout: 60000 }, c.done);
  check((await saidSince(c)) === 'please|now' && (await $('#text')) === '', 'Soprano: Enter speaks the last word and clears the box');
  await page.type('#text', 'one two three four five six seven eight ');
  await page.click('#stop');
  c = await counts();
  await new Promise((res) => setTimeout(res, 3000));
  check(await page.evaluate((k) => window.played.length === k, c.played), 'Soprano: stop cancels queued words');
  await page.type('#text', 'ni');
  await page.click('#stop');
  c = await counts();
  await page.type('#text', 'ce ');
  await finished(c);
  await new Promise((res) => setTimeout(res, 2000));
  let after = await counts();
  check((await saidSince(c)) === 'nice' && after.done === c.done + 1 && after.played > c.played, 'Soprano: a word finished after stop is spoken whole, once');
  await page.click('#clear');
  await page.click('#words');

  await page.evaluate(() => { const c = window.ctxs.at(-1); c.suspend(); c.resume = () => new Promise(() => {}); });
  check((await speakAndHear('After the lock.')).state === 'running', 'Soprano speaks after the audio was suspended by a screen lock');
  s = await page.evaluate(() => window.sys.length);
  await page.evaluate(() => window.workers.at(-1).dispatchEvent(new ErrorEvent('error', { message: 'crashed' })));
  await page.type('#text', 'Engine crashed.');
  await page.click('#speak');
  await page.waitForFunction((k) => window.sys.length > k, { timeout: 20000 }, s).catch(() => {});
  check(await page.evaluate((k) => window.sys.length > k, s), 'a crashed Soprano engine falls back to the built-in voice');
  await page.waitForFunction(() => /SOPRANO READY/i.test(document.getElementById('mode').textContent), { timeout: 300000 }).catch(() => {});
  check((await speakAndHear('Back again.')).state === 'running', 'the Soprano engine is rebuilt and speaks again');

  requests.length = 0;
  t = Date.now();
  await page.reload();
  await ready();
  check(/SOPRANO READY/i.test(await $('#mode')), `reload auto-loads Soprano (${Date.now() - t} ms) ` + await $('#status'));
  check((await speakAndHear('From the cache.')).state === 'running', 'Soprano speaks after a reload');
  const sopranoFetched = requests.filter(isModel);
  check(sopranoFetched.length === 0, 'reload fetches no Soprano model files ' + sopranoFetched.join(' '));

  // Pocket: the big one, last, so the other sections run without its download behind them.
  requests.length = 0;
  await page.select('#voice', 'pocket:alba');
  t = Date.now();
  await page.click('#load');
  await ready(900000);
  check(/ALBA READY/i.test(await $('#mode')), `Pocket voice loads (${Date.now() - t} ms) ` + await $('#status'));
  console.log('     ' + ((await $('#log')).match(/voice ready: pocket:.*/)?.[0] ?? 'no backend logged'));
  check(requests.some(isModel), 'the first Pocket load is seen fetching model files');
  const q = await speakAndHear('Could you open the window, please?');
  check(q.state === 'running', `Pocket voice speaks (${q.ms} ms to first audio)`);
  for (let i = 0; i < 3; i++) check((await speakAndHear('Again ' + i + '.')).state === 'running', 'Pocket repeat utterance ' + (i + 1) + ' plays');

  await page.click('#stop');
  await page.click('#words');
  check((await speakWord('Water ')).state === 'running', `Pocket speaks a word at the space (${speakWord.ms} ms)`);
  // Pocket streams many buffers per word, so count the words sent and finished instead
  await new Promise((res) => setTimeout(res, 3000));
  c = await counts();
  await page.type('#text', 'please now');
  await finished(c);
  await new Promise((res) => setTimeout(res, 2000));
  check((await saidSince(c)) === 'please', 'Pocket: an unfinished word waits: ' + await saidSince(c));
  await page.keyboard.press('Enter');
  await page.waitForFunction((d) => window.done > d + 1, { timeout: 60000 }, c.done);
  check((await saidSince(c)) === 'please|now' && (await $('#text')) === '', 'Pocket: Enter speaks the last word and clears the box');
  await page.type('#text', 'one two three four five six seven eight ');
  await page.click('#stop');
  c = await counts();
  await new Promise((res) => setTimeout(res, 3000));
  check(await page.evaluate((k) => window.played.length === k, c.played), 'Pocket: stop cancels queued words');
  await page.type('#text', 'ni');
  await page.click('#stop');
  c = await counts();
  await page.type('#text', 'ce ');
  await finished(c);
  await new Promise((res) => setTimeout(res, 3000));
  after = await counts();
  check((await saidSince(c)) === 'nice' && after.done === c.done + 1 && after.played > c.played, 'Pocket: a word finished after stop is spoken whole, once');
  await page.click('#clear');
  await page.click('#words');

  await page.evaluate(() => { const c = window.ctxs.at(-1); c.suspend(); c.resume = () => new Promise(() => {}); });
  check((await speakAndHear('After the lock.')).state === 'running', 'Pocket speaks after the audio was suspended by a screen lock');
  s = await page.evaluate(() => window.sys.length);
  await page.evaluate(() => window.workers.at(-1).dispatchEvent(new ErrorEvent('error', { message: 'crashed' })));
  await page.type('#text', 'Engine crashed.');
  await page.click('#speak');
  await page.waitForFunction((k) => window.sys.length > k, { timeout: 20000 }, s).catch(() => {});
  check(await page.evaluate((k) => window.sys.length > k, s), 'a crashed Pocket engine falls back to the built-in voice');
  await page.waitForFunction(() => /ALBA READY/i.test(document.getElementById('mode').textContent), { timeout: 300000 }).catch(() => {});
  check((await speakAndHear('Back again.')).state === 'running', 'the Pocket engine is rebuilt and speaks again');

  requests.length = 0;
  t = Date.now();
  await page.reload();
  await ready();
  check(/ALBA READY/i.test(await $('#mode')), `reload auto-loads Pocket (${Date.now() - t} ms) ` + await $('#status'));
  check((await speakAndHear('From the cache.')).state === 'running', 'Pocket speaks after a reload');
  const fetched = requests.filter(isModel);
  check(fetched.length === 0, 'reload fetches no Pocket model files ' + fetched.join(' '));

  await page.click('#forget');
  check((await page.$$('#history button')).length === 0, 'clear history empties the list');
  // A removed voice in localStorage must fall back cleanly to the default voice without failing.
  await page.evaluate(() => { localStorage.voice = 'kitten:nano:Serena'; });
  await page.reload();
  check((await $('#voice')) === 'en_US-joe-medium' && (await $('#mode')) === 'SYSTEM VOICE' && (await $('#status')) === '', 'a removed saved voice falls back cleanly to Joe');

  // HTML5 <audio> backend (?audio=html — default on iOS): zero AudioContext usage, WAV blobs on <audio>.
  async function speakHtml(txt) {
    const n = await page.evaluate(() => window.htmlPlayed.length);
    await page.type('#text', txt);
    const t0 = Date.now();
    await page.click('#speak');
    await page.waitForFunction((k) => window.htmlPlayed.length > k, { timeout: 60000 }, n);
    return { ms: Date.now() - t0, url: await page.evaluate(() => window.htmlPlayed.at(-1)) };
  }
  await page.goto(base + '?debug&audio=html' + (pocketBase && '&pocketBase=' + encodeURIComponent(pocketBase)) + (process.env.POCKET_DEVICE ? '&pocketDevice=' + process.env.POCKET_DEVICE : '') + (sopranoBase && '&sopranoBase=' + encodeURIComponent(sopranoBase)) + (process.env.SOPRANO_DEVICE ? '&sopranoDevice=' + process.env.SOPRANO_DEVICE : ''));
  check(/audio backend: html/.test(await $('#log')), 'HTML5 audio backend activates via ?audio=html');

  // Soprano sentence-level WAV blob (no mid-sentence <audio> cuts).
  await page.select('#voice', 'soprano:default');
  await page.click('#load');
  await ready();
  const hs = await speakHtml('Could you open the window, please?');
  check(hs.url.startsWith('blob:') && (await page.evaluate(() => window.htmlUnlocks >= 1)), `HTML5 audio: Soprano unlocks and plays WAV blob (${hs.ms} ms)`);
  check(/play html \([^)]*32000Hz, peak=0\.[1-9]|peak=1\.00/.test(await $('#log')), 'HTML5 audio: Soprano logs non-zero PCM peak at 32 kHz');
  await page.waitForFunction((u) => window.revokedBlobs.includes(u), { timeout: 15000 }, hs.url);
  check(await page.evaluate((u) => window.revokedBlobs.includes(u), hs.url), 'HTML5 audio: blob URL is revoked when playback finishes');
  check((await page.evaluate(() => window.htmlPlayed.length)) === 1, 'HTML5 audio: Soprano plays a full sentence as one seamless WAV blob');

  // Pocket sentence-level WAV blob (consistent with Soprano/Kitten/Piper on HTML5 <audio>).
  await page.select('#voice', 'pocket:alba');
  await page.click('#load');
  await ready();
  const beforePocketHtml = await page.evaluate(() => window.htmlPlayed.length);
  const hpk = await speakHtml('Could you open the window, please?');
  check(hpk.url.startsWith('blob:'), `HTML5 audio: Pocket speaks (${hpk.ms} ms)`);
  await page.waitForFunction((u) => window.revokedBlobs.includes(u), { timeout: 15000 }, hpk.url);
  check((await page.evaluate((k) => window.htmlPlayed.length - k, beforePocketHtml)) === 1, 'HTML5 audio: Pocket plays a full sentence as one seamless WAV blob');

  // Kitten pico normal + word mode on HTML5 <audio>.
  await page.select('#voice', 'kitten:pico:Otis');
  await page.click('#load');
  await ready();
  const hk = await speakHtml('Hello there.');
  check(hk.url.startsWith('blob:'), `HTML5 audio: Kitten speaks (${hk.ms} ms)`);
  await page.waitForFunction((u) => window.revokedBlobs.includes(u), { timeout: 15000 }, hk.url);
  await page.click('#words');
  let hw = await page.evaluate(() => window.htmlPlayed.length);
  await page.type('#text', 'Water ');
  await page.waitForFunction((k) => window.htmlPlayed.length > k, { timeout: 30000 }, hw);
  check(true, 'HTML5 audio: Kitten word mode speaks a word at the space');
  await page.waitForFunction(() => window.revokedBlobs.includes(window.htmlPlayed.at(-1)), { timeout: 15000 });
  hw = await page.evaluate(() => window.htmlPlayed.length);
  await page.type('#text', 'please now');
  await page.waitForFunction((k) => window.htmlPlayed.length > k, { timeout: 30000 }, hw);
  await page.waitForFunction(() => window.revokedBlobs.includes(window.htmlPlayed.at(-1)), { timeout: 15000 });
  await page.keyboard.press('Enter');
  await page.waitForFunction((k) => window.htmlPlayed.length > k + 1, { timeout: 30000 }, hw);
  check((await $('#text')) === '', 'HTML5 audio: word mode Enter speaks last word and clears box');
  await page.click('#words');

  // Piper on HTML5 <audio>: stop() cancels remaining sentences & revokes blob; backgrounding re-unlocks.
  await page.select('#voice', 'en_US-joe-medium');
  await page.click('#load');
  await ready();
  const hp = await speakHtml('One long sentence goes here for a while. Another sentence follows it. And a third one.');
  await page.click('#stop');
  const afterStopCount = await page.evaluate(() => window.htmlPlayed.length);
  check(await page.evaluate((u) => window.revokedBlobs.includes(u), hp.url), 'HTML5 audio: stop() immediately revokes active blob URL');
  await new Promise((res) => setTimeout(res, 2500));
  check(await page.evaluate((k) => window.htmlPlayed.length === k, afterStopCount), 'HTML5 audio: stop() cancels remaining Piper sentences');
  const u0 = await page.evaluate(() => {
    const prev = window.htmlUnlocks;
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => true });
    document.dispatchEvent(new Event('visibilitychange'));
    Object.defineProperty(document, 'hidden', { configurable: true, get: () => false });
    document.dispatchEvent(new Event('visibilitychange'));
    return prev;
  });
  const hbg = await speakHtml('After switching apps.');
  check(hbg.url.startsWith('blob:') && (await page.evaluate((k) => window.htmlUnlocks > k, u0)), 'HTML5 audio: re-unlocks and plays after backgrounding');
  check((await page.evaluate(() => window.ctxs.length)) === 0, 'HTML5 audio: zero AudioContexts created across all engines');

  check(errors.length === 0, 'no console errors ' + errors.join(' | '));
} finally {
  await browser.close();
  server?.close();
  rmSync(profile, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
