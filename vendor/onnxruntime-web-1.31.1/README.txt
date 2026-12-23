onnxruntime-web 1.31.1 (MIT, Microsoft), from npm. Files are unmodified copies from dist/.
Self-hosted so the page loads no third-party code.

WASM build (Kitten, Pocket on WASM):
  ort.wasm.min.mjs                        54 KB
  ort-wasm-simd-threaded.mjs              25 KB
  ort-wasm-simd-threaded.wasm           14.8 MB  (single-threaded capable)

WebGPU build (Pocket on WebGPU only; fetched only when used):
  ort.webgpu.min.mjs                      71 KB
  ort-wasm-simd-threaded.asyncify.mjs     53 KB
  ort-wasm-simd-threaded.asyncify.wasm  28.7 MB  (about 7.1 MB gzipped)
