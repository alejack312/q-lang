/**
 * High-level TypeScript API for Quantum Metrology: Quantum Fisher Information (QFI),
 * Quantum Cramér–Rao Bound (QCRB), SQL vs. Heisenberg Scaling, Multi-Parameter QFIM,
 * and Frequentist MLE / Bayesian Phase Estimation.
 *
 * Backed by the native Rust `qlang metrology` engine.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Options for SQL vs. Heisenberg QFI scaling comparison.
 */
export interface MetrologyScalingOptions {
  readonly numQubits: number;
  readonly dephasingLambda?: number;
  readonly binaryPath?: string;
}

/**
 * Result comparing separable SQL ($F_Q = n$) vs. GHZ Heisenberg ($F_Q = n^2$) under optional dephasing.
 */
export interface MetrologyScalingOutcome {
  readonly numQubits: number;
  readonly dephasingLambda: number;
  readonly sqlQfi: number;
  readonly ghzQfi: number;
  readonly sqlQcrbStd: number;
  readonly ghzQcrbStd: number;
  readonly quantumAdvantageRatio: number;
}

/**
 * Options for Frequentist MLE and Bayesian phase estimation from $\mu$ parity measurements.
 */
export interface PhaseInferenceOptions {
  readonly truePhase: number;
  readonly numQubits?: number;
  readonly repetitions?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Result of Frequentist MLE and Bayesian posterior phase inference with QCRB benchmark.
 */
export interface PhaseInferenceOutcome {
  readonly truePhase: number;
  readonly numQubits: number;
  readonly repetitions: number;
  readonly plusCounts: number;
  readonly mleEstimate: number;
  readonly bayesianMean: number;
  readonly bayesianStd: number;
  readonly classicalFisherInfo: number;
  readonly quantumFisherInfo: number;
  readonly qcrbStd: number;
}

/**
 * Options for 2-parameter Bloch-sphere QFIM evaluation.
 */
export interface BlochQfimOptions {
  readonly theta?: number;
  readonly noise?: number;
  readonly binaryPath?: string;
}

/**
 * Result of 2-parameter Bloch QFIM evaluation.
 */
export interface BlochQfimOutcome {
  readonly theta: number;
  readonly noise: number;
  readonly qfim: readonly [readonly [number, number], readonly [number, number]];
  readonly determinant: number;
  readonly isSymmetric: boolean;
}

/**
 * Compares Standard Quantum Limit (separable $|+\rangle^{\otimes n}$) vs. Heisenberg Limit (GHZ)
 * QFI and QCRB under optional local phase damping $\lambda \in [0, 1]$.
 *
 * @param options Qubit count `numQubits` and optional `dephasingLambda`.
 * @return `MetrologyScalingOutcome` with exact QFI values and enhancement ratio.
 */
export function compareSqlVsHeisenberg(
  options: MetrologyScalingOptions,
): MetrologyScalingOutcome {
  return runMetrologyJson<MetrologyScalingOutcome>(
    [
      "metrology",
      "scaling",
      "--qubits",
      String(options.numQubits),
      "--dephasing",
      String(options.dephasingLambda ?? 0.0),
    ],
    options.binaryPath,
  );
}

/**
 * Simulates $\mu$ independent $X^{\otimes n}$ parity measurements on $P(\phi)^{\otimes n}|\text{GHZ}_n\rangle$
 * and computes Frequentist MLE, Bayesian posterior mean/std, CFI, QFI, and QCRB.
 *
 * @param options True phase in $(0, \pi/n)$, probe size `numQubits`, repetitions, and seed.
 * @return `PhaseInferenceOutcome`.
 */
export function runPhaseInference(options: PhaseInferenceOptions): PhaseInferenceOutcome {
  const args = [
    "metrology",
    "infer",
    "--phase",
    String(options.truePhase),
    "--qubits",
    String(options.numQubits ?? 1),
    "--reps",
    String(options.repetitions ?? 1000),
  ];
  if (options.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
  return runMetrologyJson<PhaseInferenceOutcome>(args, options.binaryPath);
}

/**
 * Evaluates the $2 \times 2$ multi-parameter QFIM for Bloch coordinates $(\theta, \phi)$
 * under optional depolarizing noise $p$.
 *
 * @param options Polar angle `theta` and optional depolarizing noise `noise`.
 * @return `BlochQfimOutcome` with exact $2 \times 2$ QFIM matrix and determinant.
 */
export function evaluateBlochQfim(options?: BlochQfimOptions): BlochQfimOutcome {
  return runMetrologyJson<BlochQfimOutcome>(
    [
      "metrology",
      "qfim",
      "--theta",
      String(options?.theta ?? Math.PI / 2),
      "--noise",
      String(options?.noise ?? 0.0),
    ],
    options?.binaryPath,
  );
}

/**
 * Invokes `qlang metrology` and parses its JSON output.
 *
 * @param args CLI arguments.
 * @param explicitPath Optional executable override path.
 * @return Parsed JSON payload of type `T`.
 */
function runMetrologyJson<T>(args: readonly string[], explicitPath?: string): T {
  const binary = resolveMetrologyBinary(explicitPath);
  const stdout = execFileSync(binary, [...args], { encoding: "utf8" });
  return JSON.parse(stdout) as T;
}

/**
 * Resolves the native `qlang` binary path.
 *
 * @param explicitPath Optional caller override path.
 * @return Resolved executable path string.
 */
function resolveMetrologyBinary(explicitPath?: string): string {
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
