/**
 * Universal execution runtime bridge for `@q-lang/sdk` supporting browsers (WebAssembly)
 * and Node.js (in-process WebAssembly by default with optional native CLI fallback).
 *
 * Contains ZERO static `node:*` imports so browser bundlers and `<script type="module">`
 * load `@q-lang/sdk` with no Node.js polyfills.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends ./wasm.ts
 */

import { QlangWasmRuntime, type WasmSource } from "./wasm.ts";

/**
 * Execution backend selection mode for `@q-lang/sdk`.
 */
export type QlangBackend = "auto" | "wasm" | "native";

/**
 * Currently active runtime kind reported by `getActiveBackend()`.
 */
export type ActiveBackendKind = "wasm" | "native" | "uninitialized";

/** Minimal subset of `node:fs` resolved dynamically only in Node.js. */
interface NodeFsLike {
  existsSync(path: string): boolean;
  readFileSync(path: string): Uint8Array;
}

/** Minimal subset of `node:child_process` resolved dynamically only in Node.js. */
interface NodeChildProcessLike {
  execFileSync(file: string, args: readonly string[], options: { encoding: "utf8" }): string;
}

/** Minimal subset of `node:path` resolved dynamically only in Node.js. */
interface NodePathLike {
  dirname(path: string): string;
  resolve(...paths: string[]): string;
}

/** Minimal subset of `node:url` resolved dynamically only in Node.js. */
interface NodeUrlLike {
  fileURLToPath(url: string | URL): string;
}

/** Minimal subset of Node's `process` inspected dynamically at runtime. */
interface NodeProcessLike {
  readonly env: Readonly<Record<string, string | undefined>>;
  readonly platform: string;
  getBuiltinModule?(id: string): unknown;
}

let wasmRuntime: QlangWasmRuntime | null = null;
let preferredBackend: QlangBackend = "auto";

/**
 * Asynchronously initializes the in-process WebAssembly (`q_lang.wasm`) runtime and
 * sets it as the active execution backend for all `@q-lang/sdk` operations.
 *
 * Required once before calling SDK APIs in a browser environment; optional in Node.js
 * where the compiled `q_lang.wasm` artifact is auto-loaded on first use.
 *
 * @param source Optional `BufferSource`, `WebAssembly.Module`, `Response`, or URL to `q_lang.wasm`.
 * @return Promise resolving to the initialized `QlangWasmRuntime`.
 */
export async function initWasm(source?: WasmSource): Promise<QlangWasmRuntime> {
  const runtime = await QlangWasmRuntime.load(source);
  wasmRuntime = runtime;
  return runtime;
}

/**
 * Synchronously initializes the in-process WebAssembly runtime from pre-loaded bytes or a module.
 *
 * @param source `Uint8Array`, `ArrayBuffer`, or compiled `WebAssembly.Module`.
 * @return Initialized `QlangWasmRuntime`.
 */
export function initWasmSync(source: BufferSource | WebAssembly.Module): QlangWasmRuntime {
  const runtime = QlangWasmRuntime.fromBytesSync(source);
  wasmRuntime = runtime;
  return runtime;
}

/**
 * Configures whether `@q-lang/sdk` prefers WebAssembly (`"wasm"`), the native CLI (`"native"`),
 * or automatic selection (`"auto"`, which prefers in-process WASM and falls back to native CLI in Node.js).
 *
 * @param mode Backend preference mode.
 */
export function setBackend(mode: QlangBackend): void {
  preferredBackend = mode;
}

/**
 * Reports which execution backend is currently configured or active.
 *
 * @return `"wasm"`, `"native"`, or `"uninitialized"` (in browsers before `initWasm()`).
 */
export function getActiveBackend(): ActiveBackendKind {
  if (preferredBackend === "native") {
    return "native";
  }
  if (wasmRuntime !== null) {
    return "wasm";
  }
  if (preferredBackend === "wasm") {
    return "uninitialized";
  }
  return getNodeProcess() !== null ? "native" : "uninitialized";
}

/**
 * Returns the active `QlangWasmRuntime` instance if initialized, else `null`.
 *
 * @return Active `QlangWasmRuntime` or `null`.
 */
export function getWasmRuntime(): QlangWasmRuntime | null {
  return wasmRuntime;
}

/**
 * Executes a `q-lang` command using the active WebAssembly runtime or native CLI fallback.
 *
 * @param args Command and flag strings (e.g., `["eval", "--code", "...", "--json"]`).
 * @param binaryPath Optional explicit native `qlang` executable path (forces native CLI when set).
 * @return Raw UTF-8 output payload.
 * @throws Error if no runtime is initialized in a browser or if compilation/simulation fails.
 */
export function invokeQlang(args: readonly string[], binaryPath?: string): string {
  if (binaryPath) {
    return invokeNativeCli(args, binaryPath);
  }
  if (preferredBackend === "native") {
    return invokeNativeCli(args);
  }

  if (wasmRuntime === null) {
    wasmRuntime = tryAutoLoadNodeWasm();
  }
  if (wasmRuntime !== null) {
    return wasmRuntime.dispatch(args);
  }

  if (preferredBackend === "wasm") {
    throw new Error(
      "WebAssembly runtime is not initialized. Call `await initWasm()` before invoking @q-lang/sdk.",
    );
  }

  if (getNodeProcess() !== null) {
    return invokeNativeCli(args);
  }

  throw new Error(
    "WebAssembly runtime is not initialized in this browser context. Call `await initWasm()` first.",
  );
}

/**
 * Executes a `q-lang` command and parses its UTF-8 JSON output as type `T`.
 *
 * @param args Command and flag strings.
 * @param binaryPath Optional explicit native `qlang` executable path override.
 * @return Parsed JSON payload of type `T`.
 */
export function invokeQlangJson<T>(args: readonly string[], binaryPath?: string): T {
  const stdout = invokeQlang(args, binaryPath);
  return JSON.parse(stdout) as T;
}

/**
 * Attempts to locate and synchronously instantiate `q_lang.wasm` when executing in Node.js.
 *
 * @return Initialized `QlangWasmRuntime` if a built `.wasm` artifact is found on disk, else `null`.
 */
function tryAutoLoadNodeWasm(): QlangWasmRuntime | null {
  const proc = getNodeProcess();
  if (!proc) {
    return null;
  }
  const fsMod = getNodeBuiltin<NodeFsLike>(proc, "node:fs");
  const pathMod = getNodeBuiltin<NodePathLike>(proc, "node:path");
  const urlMod = getNodeBuiltin<NodeUrlLike>(proc, "node:url");
  if (!fsMod || !pathMod || !urlMod) {
    return null;
  }

  const envWasm = proc.env.QLANG_WASM;
  const candidates: string[] = [];
  if (envWasm) {
    candidates.push(envWasm);
  }
  const here = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
  candidates.push(
    pathMod.resolve(here, "..", "wasm", "q_lang.wasm"),
    pathMod.resolve(here, "..", "..", "..", "target", "wasm32-unknown-unknown", "release", "q_lang.wasm"),
    pathMod.resolve(here, "..", "..", "..", "target", "wasm32-unknown-unknown", "debug", "q_lang.wasm"),
  );

  for (const candidate of candidates) {
    if (fsMod.existsSync(candidate)) {
      const buf = fsMod.readFileSync(candidate);
      const bytes = new Uint8Array(buf.buffer, buf.byteOffset, buf.byteLength);
      return QlangWasmRuntime.fromBytesSync(bytes);
    }
  }
  return null;
}

/**
 * Executes the native Rust `qlang` CLI binary in Node.js (used for explicit `binaryPath` or `"native"` mode).
 *
 * @param args Command arguments.
 * @param explicitPath Optional executable override path.
 * @return UTF-8 stdout string.
 * @throws Error if called outside Node.js or if the binary cannot be found.
 */
function invokeNativeCli(args: readonly string[], explicitPath?: string): string {
  const proc = getNodeProcess();
  if (!proc) {
    throw new Error("Native CLI execution is unavailable in browser environments; use initWasm().");
  }
  const cpMod = getNodeBuiltin<NodeChildProcessLike>(proc, "node:child_process");
  if (!cpMod) {
    throw new Error("Unable to access node:child_process for native CLI execution.");
  }
  const binary = resolveNativeBinary(proc, explicitPath);
  return cpMod.execFileSync(binary, [...args], { encoding: "utf8" });
}

/**
 * Locates the compiled native `qlang` executable across explicit overrides, `QLANG_BIN`, and Cargo targets.
 *
 * @param proc Node.js process handle.
 * @param explicitPath Optional caller-provided executable path.
 * @return Resolved executable path.
 * @throws Error if no native binary exists.
 */
function resolveNativeBinary(proc: NodeProcessLike, explicitPath?: string): string {
  if (explicitPath) {
    return explicitPath;
  }
  const fsMod = getNodeBuiltin<NodeFsLike>(proc, "node:fs");
  const pathMod = getNodeBuiltin<NodePathLike>(proc, "node:path");
  const urlMod = getNodeBuiltin<NodeUrlLike>(proc, "node:url");
  if (!fsMod || !pathMod || !urlMod) {
    throw new Error("Unable to access Node.js path/fs modules to locate native qlang binary.");
  }

  const envPath = proc.env.QLANG_BIN;
  if (envPath && fsMod.existsSync(envPath)) {
    return envPath;
  }
  const here = pathMod.dirname(urlMod.fileURLToPath(import.meta.url));
  const repoRoot = pathMod.resolve(here, "..", "..", "..");
  const exeName = proc.platform === "win32" ? "qlang.exe" : "qlang";
  for (const candidate of [
    pathMod.resolve(repoRoot, "target", "release", exeName),
    pathMod.resolve(repoRoot, "target", "debug", exeName),
  ]) {
    if (fsMod.existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `Could not locate '${exeName}'. Run 'cargo build --release' or build q_lang.wasm first.`,
  );
}

/**
 * Returns the Node.js `process` object when running on Node.js 22+, or `null` in browsers.
 *
 * @return `NodeProcessLike` handle or `null`.
 */
function getNodeProcess(): NodeProcessLike | null {
  const candidate = (globalThis as { process?: NodeProcessLike }).process;
  if (candidate && typeof candidate.getBuiltinModule === "function") {
    return candidate;
  }
  return null;
}

/**
 * Loads a Node.js built-in module via `process.getBuiltinModule` without static `node:*` imports.
 *
 * @param proc Node.js process handle.
 * @param moduleId Built-in module identifier (e.g., `"node:fs"`).
 * @return Typed module namespace or `null`.
 */
function getNodeBuiltin<T>(proc: NodeProcessLike, moduleId: string): T | null {
  if (typeof proc.getBuiltinModule !== "function") {
    return null;
  }
  return (proc.getBuiltinModule(moduleId) as T | undefined) ?? null;
}
