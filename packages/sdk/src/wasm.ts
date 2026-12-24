/**
 * Pure Web Standards WebAssembly (`wasm32-unknown-unknown`) loader and linear-memory
 * bridge for `q-lang`.
 *
 * Contains ZERO Node.js built-in imports so `@q-lang/sdk` bundles and executes
 * natively in browsers (Chrome, Firefox, Safari, Edge), Web Workers, Deno, Bun,
 * Cloudflare Workers, and Node.js without spawning native CLI processes.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends WebAssembly, TextEncoder, TextDecoder, URL, Uint8Array, DataView
 */

/**
 * Typed view of the exported C-ABI functions and linear memory of `q_lang.wasm`.
 */
export interface QlangWasmExports {
  readonly memory: WebAssembly.Memory;
  readonly qlang_alloc: (size: number) => number;
  readonly qlang_dealloc: (ptr: number, size: number) => void;
  readonly qlang_dispatch: (ptr: number, len: number) => number;
  readonly qlang_result_ptr: () => number;
  readonly qlang_result_len: () => number;
  readonly qlang_version_ptr: () => number;
  readonly qlang_version_len: () => number;
}

/**
 * Accepted WebAssembly module sources for `QlangWasmRuntime.load` / `initWasm`.
 */
export type WasmSource =
  | BufferSource
  | WebAssembly.Module
  | Response
  | Promise<Response>
  | URL
  | string;

const TEXT_ENCODER = new TextEncoder();
const TEXT_DECODER = new TextDecoder("utf-8");

/**
 * Encodes an array of UTF-8 command arguments into the `q_lang.wasm` length-prefixed wire format:
 * `[u32_le argc][u32_le len_0][utf8_0]...[u32_le len_{k-1}][utf8_{k-1}]`.
 *
 * @param args Command and flag strings to encode.
 * @return Framed `Uint8Array` ready to copy into WebAssembly linear memory.
 */
export function encodeFramedArgs(args: readonly string[]): Uint8Array {
  const encoded: Uint8Array[] = args.map((arg) => TEXT_ENCODER.encode(arg));
  let totalBytes = 4;
  for (const chunk of encoded) {
    totalBytes += 4 + chunk.byteLength;
  }
  const buffer = new Uint8Array(totalBytes);
  const view = new DataView(buffer.buffer);
  view.setUint32(0, encoded.length, true);
  let offset = 4;
  for (const chunk of encoded) {
    view.setUint32(offset, chunk.byteLength, true);
    offset += 4;
    buffer.set(chunk, offset);
    offset += chunk.byteLength;
  }
  return buffer;
}

/**
 * In-process WebAssembly runtime executing compiled `q-lang` commands directly in linear memory.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class QlangWasmRuntime {
  public readonly kind = "wasm" as const;
  private readonly exports: QlangWasmExports;

  /**
   * Wraps validated WebAssembly exports.
   *
   * @param exports Exported memory and ABI entry points from `q_lang.wasm`.
   */
  private constructor(exports: QlangWasmExports) {
    this.exports = exports;
  }

  /**
   * Creates a `QlangWasmRuntime` from an instantiated `WebAssembly.Instance`.
   *
   * @param instance Instantiated `q_lang.wasm` instance.
   * @return Validated `QlangWasmRuntime`.
   * @throws Error if required ABI exports are missing.
   */
  public static fromInstance(instance: WebAssembly.Instance): QlangWasmRuntime {
    const raw = instance.exports as Record<string, unknown>;
    const required = [
      "memory",
      "qlang_alloc",
      "qlang_dealloc",
      "qlang_dispatch",
      "qlang_result_ptr",
      "qlang_result_len",
      "qlang_version_ptr",
      "qlang_version_len",
    ];
    for (const symbol of required) {
      if (!(symbol in raw)) {
        throw new Error(`Invalid q_lang.wasm module: missing export '${symbol}'`);
      }
    }
    return new QlangWasmRuntime(raw as unknown as QlangWasmExports);
  }

  /**
   * Synchronously compiles (if needed) and instantiates `q_lang.wasm` from bytes or a `WebAssembly.Module`.
   *
   * @param source Pre-loaded WASM bytes (`Uint8Array`/`ArrayBuffer`) or compiled `WebAssembly.Module`.
   * @return Ready-to-use `QlangWasmRuntime`.
   */
  public static fromBytesSync(source: BufferSource | WebAssembly.Module): QlangWasmRuntime {
    const module =
      source instanceof WebAssembly.Module ? source : new WebAssembly.Module(source);
    const instance = new WebAssembly.Instance(module, {});
    return QlangWasmRuntime.fromInstance(instance);
  }

  /**
   * Asynchronously loads and instantiates `q_lang.wasm` from a URL, `Response`, bytes, or `WebAssembly.Module`.
   *
   * When `source` is omitted, resolves `../wasm/q_lang.wasm` relative to this module via `import.meta.url`.
   *
   * @param source Optional WASM bytes, module, fetch `Response`, or URL string.
   * @return Promise resolving to a ready `QlangWasmRuntime`.
   */
  public static async load(source?: WasmSource): Promise<QlangWasmRuntime> {
    const resolved: WasmSource = source ?? new URL("../wasm/q_lang.wasm", import.meta.url);

    if (resolved instanceof WebAssembly.Module) {
      const instance = await WebAssembly.instantiate(resolved, {});
      return QlangWasmRuntime.fromInstance(instance);
    }

    if (resolved instanceof ArrayBuffer || ArrayBuffer.isView(resolved)) {
      const result = await WebAssembly.instantiate(resolved, {});
      return QlangWasmRuntime.fromInstance(result.instance);
    }

    if (typeof resolved === "string" || resolved instanceof URL) {
      const url = resolved instanceof URL ? resolved : new URL(resolved, import.meta.url);
      // Support local file:// URLs seamlessly when running in Node.js.
      if (url.protocol === "file:") {
        const bytes = readLocalFileUrl(url);
        if (bytes !== null) {
          const result = await WebAssembly.instantiate(bytes, {});
          return QlangWasmRuntime.fromInstance(result.instance);
        }
      }
      const response = await fetch(url);
      return QlangWasmRuntime.instantiateResponse(response);
    }

    const awaitedResponse = await resolved;
    return QlangWasmRuntime.instantiateResponse(awaitedResponse);
  }

  /**
   * Instantiates a `Response` using `WebAssembly.instantiateStreaming` with an automatic
   * `arrayBuffer()` fallback for servers that omit the `application/wasm` MIME type.
   *
   * @param response Fetch `Response` containing `q_lang.wasm`.
   * @return Ready `QlangWasmRuntime`.
   */
  private static async instantiateResponse(response: Response): Promise<QlangWasmRuntime> {
    if (!response.ok) {
      throw new Error(
        `Failed to fetch q_lang.wasm: HTTP ${response.status} ${response.statusText}`,
      );
    }
    if (typeof WebAssembly.instantiateStreaming === "function") {
      try {
        const streamed = await WebAssembly.instantiateStreaming(response.clone(), {});
        return QlangWasmRuntime.fromInstance(streamed.instance);
      } catch {
        // Fallback when static dev server serves .wasm without application/wasm header.
      }
    }
    const bytes = await response.arrayBuffer();
    const instantiated = await WebAssembly.instantiate(bytes, {});
    return QlangWasmRuntime.fromInstance(instantiated.instance);
  }

  /**
   * Returns the embedded semantic version of the compiled `q_lang.wasm` core.
   *
   * @return Version string (e.g., `"0.1.0"`).
   */
  public getVersion(): string {
    const ptr = this.exports.qlang_version_ptr();
    const len = this.exports.qlang_version_len();
    const view = new Uint8Array(this.exports.memory.buffer, ptr, len);
    return TEXT_DECODER.decode(view);
  }

  /**
   * Executes a `q-lang` command directly inside WebAssembly linear memory without spawning a process.
   *
   * @param args Command and flag strings (identical to `qlang` CLI flags).
   * @return UTF-8 output payload (JSON or text).
   * @throws Error containing compiler or simulator diagnostics if execution fails.
   */
  public dispatch(args: readonly string[]): string {
    const frame = encodeFramedArgs(args);
    const inputPtr = this.exports.qlang_alloc(frame.byteLength);
    if (inputPtr === 0) {
      throw new Error("WebAssembly memory allocation failed in qlang_alloc");
    }
    try {
      new Uint8Array(this.exports.memory.buffer, inputPtr, frame.byteLength).set(frame);
      const status = this.exports.qlang_dispatch(inputPtr, frame.byteLength);
      const resPtr = this.exports.qlang_result_ptr();
      const resLen = this.exports.qlang_result_len();
      const resBytes = new Uint8Array(this.exports.memory.buffer, resPtr, resLen).slice();
      const text = TEXT_DECODER.decode(resBytes);
      if (status !== 0) {
        throw new Error(text);
      }
      return text;
    } finally {
      this.exports.qlang_dealloc(inputPtr, frame.byteLength);
    }
  }
}

/**
 * Dynamically reads a local `file://` URL when executing inside Node.js without importing `node:fs` statically.
 *
 * @param url `file://` URL pointing to a `.wasm` file.
 * @return `Uint8Array` of file bytes in Node.js, or `null` in browser environments.
 */
function readLocalFileUrl(url: URL): Uint8Array | null {
  const proc = (
    globalThis as {
      process?: { getBuiltinModule?: (id: string) => unknown };
    }
  ).process;
  if (!proc || typeof proc.getBuiltinModule !== "function") {
    return null;
  }
  const fsMod = proc.getBuiltinModule("node:fs") as
    | { readFileSync: (path: URL) => Uint8Array }
    | undefined;
  if (!fsMod) {
    return null;
  }
  const buf = fsMod.readFileSync(url);
  return new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
}
