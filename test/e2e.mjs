// End-to-end test in headless Chrome (phone viewport).
// Usage: npm i --no-save puppeteer-core && node test/e2e.mjs
// Set CHROME to your Chrome/Edge executable if it is not found.
// Set BASE=https://your-site to test a deployment instead of a local server.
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
const profile = mkdtempSync(join(tmpdir(), 'vox-e2e-'));
const browser = await puppeteer.launch({ executablePath: chrome, headless: 'new', userDataDir: profile });
const page = await browser.newPage();
await page.emulate({ viewport: { width: 390, height: 844, isMobile: true, hasTouch: true }, userAgent: 'Mozilla/5.0 (Linux; Android 14) Mobile' });
const errors = [], requests = [];
page.on('pageerror', (e) => errors.push(e.message));
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()));
page.on('request', (r) => requests.push(r.url()));
await page.evaluateOnNewDocument(() => {
  // Record what would be heard: neural audio buffers and system-voice utterances.
  window.played = []; window.sys = []; window.ctxs = []; window.workers = [];
  const AC = window.AudioContext;
  window.AudioContext = class extends AC { constructor(...a) { super(...a); window.ctxs.push(this); } };
  const W = window.Worker;
  window.Worker = class extends W { constructor(u, o) { super(u, o); window.workers.push(this); } };
  const start = AudioBufferSourceNode.prototype.start;
  AudioBufferSourceNode.prototype.start = function (...a) { if (this.buffer?.length > 1) window.played.push(this.context.state); return start.apply(this, a); }; // skip the 1-sample iOS unlock sound
  speechSynthesis.speak = (u) => window.sys.push(u.text);
});

let failed = 0;
const check = (cond, msg) => { console.log((cond ? 'PASS ' : 'FAIL ') + msg); if (!cond) failed++; };
const $ = (sel) => page.$eval(sel, (e) => e.value ?? e.textContent);
const ready = () => page.waitForFunction(() => /READY/.test(document.getElementById('mode').textContent) || /FAILED/.test(document.getElementById('status').textContent), { timeout: 300000 });
async function speakAndHear(text) {
  const n = await page.evaluate(() => window.played.length);
  await page.type('#text', text);
  const t = Date.now();
  await page.click('#speak');
  await page.waitForFunction((k) => window.played.length > k, { timeout: 30000 }, n);
  return { ms: Date.now() - t, state: await page.evaluate(() => window.played.at(-1)) };
}

try {
  await page.goto(base);
  check(await page.evaluate(() => crossOriginIsolated), 'page is cross-origin isolated');
  await page.type('#text', 'Hello');
  await page.keyboard.press('Enter');
  check((await page.evaluate(() => window.sys))[0] === 'Hello', 'Enter speaks with system voice before a neural voice is loaded');
  check((await $('#text')) === '', 'text clears after speaking');

  let t = Date.now();
  await page.click('#load');
  await ready();
  check(/READY/.test(await $('#mode')), `neural voice ready (first load ${Date.now() - t} ms)`);
  const r = await speakAndHear('I need some water, please.');
  check(r.state === 'running', `neural speech plays (${r.ms} ms to first audio)`);

  check((await page.$$('#history button')).length === 2, 'history keeps both phrases');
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
  // If the OS kills Moonshine's worker it hangs silently: fall back after a while and rebuild the engine.
  const s0 = await page.evaluate(() => window.sys.length);
  await page.evaluate(() => window.workers.forEach((w) => w.terminate()));
  await page.type('#text', 'Engine is gone.');
  await page.click('#speak');
  await page.waitForFunction((k) => window.sys.length > k, { timeout: 20000 }, s0).catch(() => {});
  check(await page.evaluate((k) => window.sys.length > k, s0), 'a dead Piper engine falls back to the built-in voice');
  await page.waitForFunction(() => /JENNY/.test(document.getElementById('mode').textContent), { timeout: 120000 }).catch(() => {});
  check((await speakAndHear('Back again.')).state === 'running', 'the Piper engine is rebuilt and speaks again');

  await page.select('#voice', 'kitten:pico:Otis');
  t = Date.now();
  await page.click('#load');
  await ready();
  check(/OTIS READY/i.test(await $('#mode')), `Kitten pico voice loads (${Date.now() - t} ms) ` + await $('#status'));
  const k = await speakAndHear('Could you open the window, please?');
  check(k.state === 'running', `Kitten pico voice speaks (${k.ms} ms to first audio)`);
  for (let i = 0; i < 3; i++) check((await speakAndHear('Again ' + i + '.')).state === 'running', 'repeat utterance ' + (i + 1) + ' plays');

  // After an iOS screen lock the audio context can be left suspended with a resume() that never settles.
  await page.evaluate(() => { const c = window.ctxs.at(-1); c.suspend(); c.resume = () => new Promise(() => {}); });
  check((await speakAndHear('After the lock.')).state === 'running', 'speaks after the audio was suspended by a screen lock');
  // A crashed Kitten worker: fall back to the built-in voice and rebuild the engine.
  let s = await page.evaluate(() => window.sys.length);
  await page.evaluate(() => window.workers.at(-1).dispatchEvent(new ErrorEvent('error', { message: 'crashed' })));
  await page.type('#text', 'Engine crashed.');
  await page.click('#speak');
  await page.waitForFunction((k) => window.sys.length > k, { timeout: 20000 }, s).catch(() => {});
  check(await page.evaluate((k) => window.sys.length > k, s), 'a crashed Kitten engine falls back to the built-in voice');
  await page.waitForFunction(() => /OTIS READY/.test(document.getElementById('mode').textContent), { timeout: 120000 }).catch(() => {});
  check((await speakAndHear('Back again.')).state === 'running', 'the Kitten engine is rebuilt and speaks again');

  await page.select('#voice', 'kitten:nano:Grace');
  await page.click('#load');
  await ready();
  check(/GRACE READY/i.test(await $('#mode')), 'Kitten nano voice loads ' + await $('#status'));
  check((await speakAndHear('Thank you, that helps.')).state === 'running', 'Kitten nano voice speaks');

  await page.click('#forget');
  check((await page.$$('#history button')).length === 0, 'clear history empties the list');
  check(errors.length === 0, 'no console errors ' + errors.join(' | '));
} finally {
  await browser.close();
  server?.close();
  rmSync(profile, { recursive: true, force: true });
}
process.exit(failed ? 1 : 0);
