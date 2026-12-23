// Download with progress, kept in the Cache API. Only pass immutable URLs: hits are never revalidated.
const CACHE_NAME = 'soprano-tts-v1';

export async function cachedFetch(url, onBytes) {
  let cache;
  try {
    cache = await caches.open(CACHE_NAME);
    const hit = await cache.match(url);
    if (hit) {
      const bytes = new Uint8Array(await hit.arrayBuffer());
      onBytes?.(bytes.length);
      return bytes;
    }
  } catch {
    // No Cache API (some private modes) or an unreadable entry: use the network.
  }

  const { bytes, type } = await download(url, onBytes).catch(() => download(url, onBytes));

  try {
    // A fresh Response, because redirected ones can fail to store.
    await cache?.put(url, new Response(bytes, { headers: { 'content-type': type } }));
  } catch {
    // Quota exceeded or similar: caching is optional.
  }
  return bytes;
}

async function download(url, onBytes) {
  const res = await fetch(url, { mode: 'cors', credentials: 'omit' });
  if (!res.ok) throw new Error(`Fetch failed: HTTP ${res.status} for ${url}`);

  // Content-Length is only a size hint: it can be missing, or count compressed bytes.
  let buf = new Uint8Array(Number(res.headers.get('content-length')) || 1 << 16);
  let loaded = 0;
  const reader = res.body.getReader();
  for (;;) {
    const { done, value } = await reader.read();
    if (done) break;
    if (loaded + value.length > buf.length) {
      const bigger = new Uint8Array(Math.max(buf.length * 2, loaded + value.length));
      bigger.set(buf.subarray(0, loaded));
      buf = bigger;
    }
    buf.set(value, loaded);
    loaded += value.length;
    onBytes?.(loaded);
  }
  // A connection that drops cleanly ends the stream early without an error; never cache a short file.
  const expected = Number(res.headers.get('content-length'));
  if (expected && !res.headers.get('content-encoding') && loaded !== expected) {
    throw new Error(`Fetch failed: got ${loaded} of ${expected} bytes for ${url}`);
  }
  return {
    bytes: loaded === buf.length ? buf : buf.slice(0, loaded),
    type: res.headers.get('content-type') || 'application/octet-stream',
  };
}
