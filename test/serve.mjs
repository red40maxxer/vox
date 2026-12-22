// Local static server that applies the same headers as vercel.json.
// Usage: node test/serve.mjs [port]
import { createServer } from 'node:http';
import { readFile } from 'node:fs/promises';
import { join, extname } from 'node:path';
import { fileURLToPath } from 'node:url';

const root = fileURLToPath(new URL('..', import.meta.url));
const rules = JSON.parse(await readFile(join(root, 'vercel.json'), 'utf8')).headers;
const types = { '.html': 'text/html; charset=utf-8', '.json': 'application/json', '.mjs': 'text/javascript', '.js': 'text/javascript', '.wasm': 'application/wasm' };

export function serve(port = 8787) {
  return createServer(async (req, res) => {
    const path = decodeURIComponent(new URL(req.url, 'http://x').pathname);
    const headers = {};
    for (const r of rules) if (new RegExp('^' + r.source + '$').test(path)) for (const h of r.headers) headers[h.key] = h.value;
    try {
      const file = join(root, path === '/' ? 'index.html' : path);
      const body = await readFile(file);
      res.writeHead(200, { ...headers, 'Content-Type': types[extname(file)] || 'application/octet-stream' }).end(body);
    } catch {
      res.writeHead(404, headers).end();
    }
  }).listen(port);
}

if (process.argv[1]?.endsWith('serve.mjs')) {
  const port = +process.argv[2] || 8787;
  serve(port);
  console.log('http://localhost:' + port);
}
