/**
 * High-level TypeScript dot-operator API for Adiabatic QC / MaxCut,
 * Bernstein–Vazirani, and Shor's Order-Finding & Factoring.
 *
 * Backed by the native Rust `qlang alg` engine.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Options for Adiabatic Quantum Computation MaxCut on a `Graph`.
 */
export interface AdiabaticMaxCutOptions {
  readonly time?: number;
  readonly steps?: number;
  readonly binaryPath?: string;
}

/**
 * Outcome returned by `Graph.maxCutAdiabatic`.
 */
export interface MaxCutOutcome {
  readonly bestPartition: number;
  readonly bestCutValue: number;
  readonly optimalCutValue: number;
  readonly bestPartitionProbability: number;
  readonly optimalSubspaceProbability: number;
  readonly numQubits: number;
  readonly gateCount: number;
  readonly minimumSpectralGap: number | null;
}

/**
 * Options for 2D Adiabatic Grover search.
 */
export interface AdiabaticGroverOptions {
  readonly searchSpaceSize: number;
  readonly time: number;
  readonly steps?: number;
  readonly localSchedule?: boolean;
  readonly binaryPath?: string;
}

/**
 * Outcome returned by `runAdiabaticGrover`.
 */
export interface AdiabaticGroverOutcome {
  readonly searchSpaceSize: number;
  readonly analyticalMinGap: number;
  readonly totalTime: number;
  readonly usedLocalSchedule: boolean;
  readonly markedProbability: number;
}

/**
 * Options for single-query Bernstein–Vazirani on a `QuantumRegister`.
 */
export interface BernsteinVaziraniOptions {
  readonly secret: number;
  readonly mode?: "phase" | "bit";
  readonly binaryPath?: string;
}

/**
 * Outcome returned by `QuantumRegister.bernsteinVazirani`.
 */
export interface BernsteinVaziraniOutcome {
  readonly numQubits: number;
  readonly secret: number;
  readonly recovered: number;
  readonly probability: number;
  readonly mode: "phase" | "bit";
  readonly gateCount: number;
  readonly openQasm3: string;
}

/**
 * Options for Shor's quantum order-finding and factoring algorithm.
 */
export interface ShorOptions {
  readonly n: number;
  readonly base: number;
  readonly countingQubits?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Outcome returned by `runShorFactor`.
 */
export interface ShorOutcome {
  readonly targetN: number;
  readonly baseA: number;
  readonly countingQubits: number;
  readonly workQubits: number;
  readonly circuitQubits: number;
  readonly foundOrder: number;
  readonly factors: readonly [number, number] | null;
  readonly measuredPeak: number;
  readonly peakProbability: number;
}

/**
 * Executes Adiabatic MaxCut for an explicit graph topology.
 *
 * @param numVertices Vertex count $|V|$.
 * @param edges Undirected `[u, v]` edge list.
 * @param options Optional evolution time `time` and Trotter step count `steps`.
 * @return `MaxCutOutcome` with cut values, optimal-subspace probability, and spectral gap.
 */
export function runMaxCutAdiabaticFromEdges(
  numVertices: number,
  edges: readonly (readonly [number, number])[],
  options?: AdiabaticMaxCutOptions,
): MaxCutOutcome {
  const edgeSpec = edges.map(([u, v]) => `${u}-${v}`).join(",");
  return runAlgJson<MaxCutOutcome>(
    [
      "alg",
      "maxcut",
      "--kind",
      "edges",
      "--n",
      String(numVertices),
      "--edges",
      edgeSpec,
      "--time",
      String(options?.time ?? 8.0),
      "--steps",
      String(options?.steps ?? 48),
    ],
    options?.binaryPath,
  );
}

/**
 * Executes 2D Adiabatic Grover search (linear or Roland–Cerf local schedule).
 *
 * @param options Search space size $N$, evolution time $T$, discretization steps, and schedule mode.
 * @return `AdiabaticGroverOutcome` with analytical gap $1/\sqrt{N}$ and final marked probability.
 */
export function runAdiabaticGrover(options: AdiabaticGroverOptions): AdiabaticGroverOutcome {
  const args = [
    "alg",
    "adiabatic-grover",
    "--n",
    String(options.searchSpaceSize),
    "--time",
    String(options.time),
    "--steps",
    String(options.steps ?? 400),
  ];
  if (options.localSchedule) {
    args.push("--local");
  }
  return runAlgJson<AdiabaticGroverOutcome>(args, options.binaryPath);
}

/**
 * Executes single-query Bernstein–Vazirani on an `numQubits` register.
 *
 * @param numQubits Register width $n$.
 * @param options Hidden integer `secret` and oracle realization `mode` (`"phase"` or `"bit"`).
 * @return `BernsteinVaziraniOutcome` with exact recovered string and OpenQASM 3.0.
 */
export function runBernsteinVazirani(
  numQubits: number,
  options: BernsteinVaziraniOptions,
): BernsteinVaziraniOutcome {
  return runAlgJson<BernsteinVaziraniOutcome>(
    [
      "alg",
      "bv",
      "--qubits",
      String(numQubits),
      "--secret",
      String(options.secret),
      "--mode",
      options.mode ?? "phase",
    ],
    options.binaryPath,
  );
}

/**
 * Executes Shor's quantum period-finding and continued-fractions factoring algorithm.
 *
 * @param options Composite modulus `n` (in `3..31`), coprime `base`, optional counting width & seed.
 * @return `ShorOutcome` containing recovered order $r$, non-trivial factors, and measured Fourier peak.
 */
export function runShorFactor(options: ShorOptions): ShorOutcome {
  const args = [
    "alg",
    "shor",
    "--n",
    String(options.n),
    "--base",
    String(options.base),
    "--counting",
    String(options.countingQubits ?? 8),
  ];
  if (options.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
  return runAlgJson<ShorOutcome>(args, options.binaryPath);
}

/**
 * Invokes `qlang alg` and parses its JSON payload.
 *
 * @param args CLI arguments.
 * @param explicitPath Optional executable override path.
 * @return Parsed JSON payload of type `T`.
 */
function runAlgJson<T>(args: readonly string[], explicitPath?: string): T {
  const binary = resolveAlgBinary(explicitPath);
  const stdout = execFileSync(binary, [...args], { encoding: "utf8" });
  return JSON.parse(stdout) as T;
}

/**
 * Resolves the native `qlang` binary path.
 *
 * @param explicitPath Optional caller override path.
 * @return Resolved binary path string.
 */
function resolveAlgBinary(explicitPath?: string): string {
  if (explicitPath) {
    return explicitPath;
  }
  const envPath = process.env.QLANG_BIN;
  if (envPath && existsSync(envPath)) {
    return envPath;
  }
  const here = dirname(fileURLToPath(import.meta.url));
  const repoRoot = resolve(here, "..", "..", "..");
  const exeName = process.platform === "win32" ? "qlang.exe" : "qlang";
  for (const candidate of [
    resolve(repoRoot, "target", "release", exeName),
    resolve(repoRoot, "target", "debug", exeName),
  ]) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `Could not locate '${exeName}'. Run 'cargo build --release' in the q-lang repository root first.`,
  );
}
