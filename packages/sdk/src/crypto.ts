/**
 * High-level TypeScript API for Quantum Cryptography: Teleportation,
 * Superdense Coding, BB84 QKD, Devetak–Winter Key Rates, and CQ-State Secrecy.
 *
 * Backed by the native Rust `qlang crypto` engine.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Single Bell-measurement branch outcome in quantum teleportation.
 */
export interface TeleportBranchOutcome {
  readonly aliceBits: readonly [number, number];
  readonly probability: number;
  readonly fidelity: number;
}

/**
 * Options for Quantum Teleportation of Bloch-sphere state $|\psi(\theta, \phi)\rangle$.
 */
export interface TeleportationOptions {
  readonly theta: number;
  readonly phi: number;
  readonly binaryPath?: string;
}

/**
 * Full 4-branch verification outcome for Quantum Teleportation.
 */
export interface TeleportationOutcome {
  readonly theta: number;
  readonly phi: number;
  readonly minFidelity: number;
  readonly branches: readonly TeleportBranchOutcome[];
  readonly openQasm3: string;
}

/**
 * Options for Superdense Coding of a 2-bit classical message `(b0, b1)`.
 */
export interface SuperdenseOptions {
  readonly b0: 0 | 1;
  readonly b1: 0 | 1;
  readonly binaryPath?: string;
}

/**
 * Outcome returned by `runSuperdenseCoding`.
 */
export interface SuperdenseOutcome {
  readonly sentBits: readonly [number, number];
  readonly decodedBits: readonly [number, number];
  readonly successProbability: number;
  readonly gateCount: number;
  readonly openQasm3: string;
}

/**
 * Configuration options for BB84 QKD simulation.
 */
export interface Bb84Options {
  readonly numSignals?: number;
  readonly eavesdropRate?: number;
  readonly channelNoise?: number;
  readonly sampleFraction?: number;
  readonly epsilonSec?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Complete BB84 telemetry including QBER, Devetak–Winter rate, and extracted secret key.
 */
export interface Bb84Outcome {
  readonly numSignals: number;
  readonly siftedLength: number;
  readonly testSampleSize: number;
  readonly rawKeyLength: number;
  readonly observedQber: number;
  readonly expectedQber: number;
  readonly devetakWinterRate: number;
  readonly interceptResendRate: number;
  readonly finiteKeyLength: number;
  readonly aborted: boolean;
  readonly keysMatch: boolean;
  readonly extractedKeyHex: string;
}

/**
 * Analytical BB84 secret key rates for a given QBER and intercept-resend fraction.
 */
export interface KeyRateOutcome {
  readonly qber: number;
  readonly binaryEntropy: number;
  readonly devetakWinterRate: number;
  readonly interceptResendRate: number;
}

/**
 * Holevo information and trace-distance secrecy metrics for a cq state $\rho_{XE}$.
 */
export interface CqSecrecyOutcome {
  readonly mode: "perfect" | "leaked" | "partial";
  readonly holevoChi: number;
  readonly secrecyTraceDistance: number;
}

/**
 * Simulates Quantum Teleportation across all 4 Bell-basis branches and returns OpenQASM 3.0.
 *
 * @param options Polar angle `theta` and azimuthal angle `phi` in radians.
 * @return `TeleportationOutcome` with branch probabilities ($0.25$) and unit fidelities ($1.0$).
 */
export function runTeleportation(options: TeleportationOptions): TeleportationOutcome {
  return runCryptoJson<TeleportationOutcome>(
    [
      "crypto",
      "teleport",
      "--theta",
      String(options.theta),
      "--phi",
      String(options.phi),
    ],
    options.binaryPath,
  );
}

/**
 * Simulates Superdense Coding transmitting 2 classical bits `(b0, b1)` over 1 entangled qubit.
 *
 * @param options Classical bits `b0` and `b1`.
 * @return `SuperdenseOutcome` with decoded bits, probability 1.0, and OpenQASM 3.0.
 */
export function runSuperdenseCoding(options: SuperdenseOptions): SuperdenseOutcome {
  return runCryptoJson<SuperdenseOutcome>(
    ["crypto", "superdense", "--b0", String(options.b0), "--b1", String(options.b1)],
    options.binaryPath,
  );
}

/**
 * Simulates the full prepare-and-measure BB84 protocol with QBER estimation,
 * Devetak–Winter rates, finite-size bounds, and 2-universal Toeplitz privacy amplification.
 *
 * @param options Signal count, eavesdropper fraction, noise, security epsilon, and seed.
 * @return `Bb84Outcome` reporting QBER, rates, abort decision, and extracted key.
 */
export function runBb84(options?: Bb84Options): Bb84Outcome {
  const args = [
    "crypto",
    "bb84",
    "--signals",
    String(options?.numSignals ?? 2000),
    "--eavesdrop",
    String(options?.eavesdropRate ?? 0.0),
    "--noise",
    String(options?.channelNoise ?? 0.0),
    "--sample",
    String(options?.sampleFraction ?? 0.25),
    "--epsilon",
    String(options?.epsilonSec ?? 1e-6),
  ];
  if (options?.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
  return runCryptoJson<Bb84Outcome>(args, options?.binaryPath);
}

/**
 * Evaluates analytical Devetak–Winter ($1 - 2 h_2(Q)$) and intercept-resend ($1 - h_2(r/4) - r/2$) rates.
 *
 * @param qber Quantum bit error rate $Q \in [0, 0.5]$.
 * @param eavesdropRate Optional intercept-resend fraction $r \in [0, 1]$.
 * @param binaryPath Optional executable override path.
 * @return `KeyRateOutcome` containing binary entropy and both rates.
 */
export function bb84KeyRates(
  qber: number,
  eavesdropRate?: number,
  binaryPath?: string,
): KeyRateOutcome {
  const args = ["crypto", "key-rate", "--qber", String(qber)];
  if (eavesdropRate !== undefined) {
    args.push("--eavesdrop", String(eavesdropRate));
  }
  return runCryptoJson<KeyRateOutcome>(args, binaryPath);
}

/**
 * Evaluates Holevo $\chi$ and trace-distance secrecy $D(\rho_{XE}, \omega_X \otimes \rho_E)$
 * for canonical classical–quantum ensembles (`"perfect"`, `"leaked"`, or `"partial"`).
 *
 * @param mode Ensemble scenario to inspect.
 * @param binaryPath Optional executable override path.
 * @return `CqSecrecyOutcome` with Holevo information and trace-distance secrecy.
 */
export function analyzeCqSecrecy(
  mode: "perfect" | "leaked" | "partial",
  binaryPath?: string,
): CqSecrecyOutcome {
  return runCryptoJson<CqSecrecyOutcome>(
    ["crypto", "cq-secrecy", "--mode", mode],
    binaryPath,
  );
}

/**
 * Invokes `qlang crypto` and parses its JSON output.
 *
 * @param args CLI arguments.
 * @param explicitPath Optional executable override path.
 * @return Parsed JSON payload of type `T`.
 */
function runCryptoJson<T>(args: readonly string[], explicitPath?: string): T {
  const binary = resolveCryptoBinary(explicitPath);
  const stdout = execFileSync(binary, [...args], { encoding: "utf8" });
  return JSON.parse(stdout) as T;
}

/**
 * Resolves the native `qlang` binary path.
 *
 * @param explicitPath Optional caller override path.
 * @return Resolved executable path string.
 */
function resolveCryptoBinary(explicitPath?: string): string {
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
