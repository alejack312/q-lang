/**
 * Browser WebAssembly runtime client for the q-lang documentation site and playground.
 *
 * Loads `q_lang.wasm` once with zero backend server and exposes framed command dispatch
 * matching `src/wasm.rs` (`qlang_alloc`, `qlang_dealloc`, `qlang_dispatch`,
 * `qlang_result_ptr`, `qlang_result_len`, `qlang_version_ptr`, `qlang_version_len`).
 *
 * @author Ramiro Labs / q-lang contributors
 */

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8");

let wasmExports = null;
let wasmPromise = null;

/**
 * Encodes UTF-8 command arguments into the `[u32_le argc][u32_le len_i][utf8_i]...` wire frame.
 *
 * @param {readonly string[]} args Command arguments.
 * @returns {Uint8Array} Framed binary payload.
 */
export function encodeFramedArgs(args) {
  const encoded = args.map((s) => TEXT_ENCODER.encode(s));
  const total = 4 + encoded.reduce((acc, chunk) => acc + 4 + chunk.byteLength, 0);
  const buf = new Uint8Array(total);
  const view = new DataView(buf.buffer);
  view.setUint32(0, encoded.length, true);
  let offset = 4;
  for (const chunk of encoded) {
    view.setUint32(offset, chunk.byteLength, true);
    offset += 4;
    buf.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return buf;
}

/**
 * Fetches `q_lang.wasm` from GitHub Pages (`./wasm/q_lang.wasm`) or local repo paths.
 *
 * @returns {Promise<{ bytes: ArrayBuffer, path: string }>}
 */
async function fetchWasmBytes() {
  const candidates = ["./wasm/q_lang.wasm", "../packages/sdk/wasm/q_lang.wasm"];
  let lastError = "unavailable";
  for (const path of candidates) {
    try {
      const resp = await fetch(path);
      if (resp.ok) {
        return { bytes: await resp.arrayBuffer(), path };
      }
      lastError = `${path} (HTTP ${resp.status})`;
    } catch (err) {
      lastError = `${path} (${err instanceof Error ? err.message : String(err)})`;
    }
  }
  throw new Error(`Could not load q_lang.wasm — tried ${lastError}`);
}

/**
 * Initializes the singleton WebAssembly instance and returns metadata.
 *
 * @returns {Promise<{ version: string, sizeKb: number }>}
 */
export function initWasm() {
  if (!wasmPromise) {
    wasmPromise = (async () => {
      const { bytes } = await fetchWasmBytes();
      const { instance } = await WebAssembly.instantiate(bytes, {});
      wasmExports = instance.exports;
      const version = TEXT_DECODER.decode(
        new Uint8Array(
          wasmExports.memory.buffer,
          wasmExports.qlang_version_ptr(),
          wasmExports.qlang_version_len(),
        ),
      );
      return {
        version,
        sizeKb: Math.round(bytes.byteLength / 1024),
      };
    })();
  }
  return wasmPromise;
}

/**
 * Dispatches a `qlang` CLI-equivalent command inside WebAssembly and returns `{ output, elapsedMs }`.
 *
 * @param {readonly string[]} args Command arguments (e.g. `["eval", "--code", "..."]`).
 * @returns {Promise<{ output: string, elapsedMs: number }>}
 */
export async function runWasmCommand(args) {
  if (!wasmExports) {
    await initWasm();
  }
  const t0 = performance.now();
  const frame = encodeFramedArgs(args);
  const ptr = wasmExports.qlang_alloc(frame.byteLength);
  try {
    new Uint8Array(wasmExports.memory.buffer, ptr, frame.byteLength).set(frame);
    const status = wasmExports.qlang_dispatch(ptr, frame.byteLength);
    const out = new Uint8Array(
      wasmExports.memory.buffer,
      wasmExports.qlang_result_ptr(),
      wasmExports.qlang_result_len(),
    ).slice();
    const text = TEXT_DECODER.decode(out);
    if (status !== 0) {
      throw new Error(text);
    }
    return {
      output: text,
      elapsedMs: performance.now() - t0,
    };
  } finally {
    wasmExports.qlang_dealloc(ptr, frame.byteLength);
  }
}
