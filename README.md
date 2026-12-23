# VOX

Type, press Enter, and your phone speaks it, or turn on Words to speak each word as you finish it. Neural voices run in the browser: Piper voices via [Moonshine Voice](https://github.com/moonshine-ai/moonshine), KittenML's Kitten TTS 2 via [kitten-tts-web](https://github.com/red40maxxer/kitten-tts-web), and Kyutai's [Pocket TTS](https://huggingface.co/kyutai/pocket-tts-without-voice-cloning) (CC BY 4.0) with the [Alba McKenna voice](https://huggingface.co/kyutai/tts-voices) (CC BY 4.0), the best and slowest option. Pocket's model loads from Hugging Face on first use and is cached in the browser. Personal, non-commercial use.

## Deploy

Static site, no build step: `npx vercel`. Keep the COOP/COEP headers in `vercel.json`; the engine needs them.

## Test

```
npm i --no-save puppeteer-core
node test/e2e.mjs          # BASE=https://your-site to test a deployment
```

## Pocket model

`?pocketBase=<folder URL ending in />` loads the model from somewhere else. To re-export or re-quantize it, see [scripts/pocket/README.md](scripts/pocket/README.md).

## Add a Piper voice

```
pip install onnxruntime==1.23.2
python scripts/add-voice.py en_US-kristin-medium
```

Then add an `<option>` to `index.html`.

## Update Kitten

```
sh scripts/update-kitten.sh <kitten-tts-web commit>   # needs Python with numpy
```

Vendors that commit of the port into `vendor/` and writes a voice pack for each Kitten `<option>` to `voices/`.
