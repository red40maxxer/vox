# VOX

Type, press Enter, and your phone speaks it, or turn on Words to speak each word as you finish it. KittenML's Kitten TTS 2 runs in the browser via [kitten-tts-web](https://github.com/red40maxxer/kitten-tts-web). Personal, non-commercial use.

## Deploy

Static site, no build step: `npx vercel`. Keep the COOP/COEP headers in `vercel.json`; the engine needs them.

## Test

```
npm i --no-save puppeteer-core
node test/e2e.mjs          # BASE=https://your-site to test a deployment
```

## Update Kitten

```
sh scripts/update-kitten.sh <kitten-tts-web commit>   # needs Python with numpy
```

Vendors that commit of the port into `vendor/` and writes a voice pack for each Kitten `<option>` to `voices/`.
