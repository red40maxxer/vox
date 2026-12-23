# VOX

Type, press Enter, and your phone speaks it. Neural voices run in the browser via [Moonshine Voice](https://github.com/moonshine-ai/moonshine). Personal, non-commercial use.

## Deploy

Static site, no build step: `npx vercel`. Keep the COOP/COEP headers in `vercel.json`; the engine needs them.

## Test

```
npm i --no-save puppeteer-core
node test/e2e.mjs          # BASE=https://your-site to test a deployment
```

## Add a Piper voice

```
pip install onnxruntime==1.23.2
python scripts/add-voice.py en_US-kristin-medium
```

Then add an `<option>` to `index.html`.
