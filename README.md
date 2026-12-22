# VOX: type to speak

A one-page site for people who temporarily can't speak. Type, press Enter (or SPEAK), and the phone reads it out loud with a neural voice that runs on the device, in the browser.

- **Voices**: Piper voices (US male and female, UK female, Northern English male, Scottish female) run by [Moonshine Voice](https://github.com/moonshine-ai/moonshine) (WebAssembly).
- **First load**: about 43 MB (5.6 MB engine, 25 MB pronunciation model from Moonshine's CDN, 12 MB voice). It's cached on the device after that, and a reload is ready in about 1 s. Each extra voice costs about 12 MB.
- **Fallback**: the phone's built-in voice is used until the neural voice is ready, or if it fails to load.
- **Speed**: about 0.2–0.5 s from tap to first sound (measured in Chrome with a 4× CPU slowdown).
- **History**: the last 10 phrases, kept on the device in localStorage. Tap one to say it again.

## Deploy

It's a static site with no build step. Import the repo in Vercel (Framework: Other), or run `npx vercel`.
`vercel.json` sets the `Cross-Origin-Opener-Policy` and `Cross-Origin-Embedder-Policy` headers. The engine needs them for threads, so they must stay.

## Run locally and test

```
node test/serve.mjs            # http://localhost:8787 (same headers as vercel.json)
npm i --no-save puppeteer-core
node test/e2e.mjs              # headless Chrome, phone viewport (set CHROME=path if it isn't found)
```

## Add a voice

```
pip install onnxruntime==1.23.2
python scripts/add-voice.py en_US-kristin-medium
```

Then add an `<option>` to `index.html`. Moonshine 0.1.6 can only load a Piper voice from memory as one `.ort` file, but its CDN ships voices split in two. The script converts and gzips the voice so it can be served from `voices/`. Check the voice's license on its [model card](https://huggingface.co/rhasspy/piper-voices) first.

## Licenses

- Engine: `vendor/moonshine-0.1.6` (MIT).
- Voice datasets: Joe CC0. HFC CC BY-NC-SA 4.0 (non-commercial only). Jenny must be credited as "Jenny (Dioco)". Northern English Male CC BY-SA 4.0. Alba CC BY 4.0.
