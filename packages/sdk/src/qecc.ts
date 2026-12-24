/**
 * High-level TypeScript dot-operator API for Quantum Error Correction Codes (QECC).
 *
 * Exposes `StabilizerCode` for all five canonical codes (`bitFlip3`, `phaseFlip3`,
 * `perfect5`, `steane7`, `shor9`) with Knill–Laflamme verification, discrete Pauli
 * syndrome recovery, continuous-rotation error discretization, and noisy channel
 * break-even simulations backed by the native Rust `qlang qecc` engine.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Supported stabilizer code family identifiers.
 */
export type CodeFamilyName =
  | "bit_flip_3"
  | "phase_flip_3"
  | "perfect_5"
  | "steane_7"
  | "shor_9";

/**
 * Supported physical noise channel models.
 */
export type NoiseChannelName = "bit_flip" | "phase_flip" | "depolarizing";

/**
 * Full stabilizer specification and Knill–Laflamme verification summary.
 */
export interface CodeInspection {
  readonly code: CodeFamilyName;
  readonly numPhysical: number;
  readonly distance: number;
  readonly logicalX: string;
  readonly logicalZ: string;
  readonly knillLaflammeVerified: boolean;
  readonly knillLaflammePairsChecked: number;
  readonly generators: readonly string[];
  readonly encodingOpenQasm3: string;
}

/**
 * Result of discrete Pauli error injection and syndrome recovery.
 */
export interface ErrorRecoveryOutcome {
  readonly code: CodeFamilyName;
  readonly error: string;
  readonly syndromeBits: number;
  readonly recovery: string;
  readonly recoveredFidelity: number;
}

/**
 * Result of discretizing and recovering a continuous single-qubit rotation error.
 */
export interface ContinuousDiscretizationOutcome {
  readonly code: CodeFamilyName;
  readonly qubit: number;
  readonly branchesObserved: number;
  readonly totalProbability: number;
  readonly minBranchFidelity: number;
}

/**
 * Options for simulating i.i.d. noisy channels over an encoded QECC block.
 */
export interface NoisyChannelOptions {
  readonly noise: NoiseChannelName;
  readonly physicalErrorRate: number;
  readonly trials?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Logical vs. physical error rate comparison under i.i.d. noise.
 */
export interface NoisyChannelOutcome {
  readonly code: CodeFamilyName;
  readonly noise: NoiseChannelName;
  readonly physicalErrorRate: number;
  readonly numTrials: number;
  readonly logicalSuccessRate: number;
  readonly logicalErrorRate: number;
  readonly unencodedFidelity: number;
  readonly hasQeccAdvantage: boolean;
}

/**
 * Immutable handle for a `[[n, 1, d]]` stabilizer quantum error-correcting code.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class StabilizerCode {
  private readonly family: CodeFamilyName;

  /**
   * Private constructor enforcing creation via named code factories.
   *
   * @param family Canonical stabilizer code identifier.
   */
  private constructor(family: CodeFamilyName) {
    this.family = family;
  }

  /**
   * Returns the 3-qubit bit-flip repetition code `[[3, 1, 1]]`.
   *
   * @return `StabilizerCode` for `bit_flip_3`.
   */
  public static bitFlip3(): StabilizerCode {
    return new StabilizerCode("bit_flip_3");
  }

  /**
   * Returns the 3-qubit phase-flip repetition code `[[3, 1, 1]]`.
   *
   * @return `StabilizerCode` for `phase_flip_3`.
   */
  public static phaseFlip3(): StabilizerCode {
    return new StabilizerCode("phase_flip_3");
  }

  /**
   * Returns the 5-qubit perfect code `[[5, 1, 3]]`.
   *
   * @return `StabilizerCode` for `perfect_5`.
   */
  public static perfect5(): StabilizerCode {
    return new StabilizerCode("perfect_5");
  }

  /**
   * Returns the 7-qubit Steane CSS code `[[7, 1, 3]]`.
   *
   * @return `StabilizerCode` for `steane_7`.
   */
  public static steane7(): StabilizerCode {
    return new StabilizerCode("steane_7");
  }

  /**
   * Returns the 9-qubit concatenated Shor code `[[9, 1, 3]]`.
   *
   * @return `StabilizerCode` for `shor_9`.
   */
  public static shor9(): StabilizerCode {
    return new StabilizerCode("shor_9");
  }

  /**
   * Verifies the Knill–Laflamme conditions and returns generators, logical operators, and OpenQASM 3.0.
   *
   * @param binaryPath Optional executable override path.
   * @return `CodeInspection` summary.
   */
  public inspect(binaryPath?: string): CodeInspection {
    return runQeccJson<CodeInspection>(["qecc", "inspect", "--code", this.family], binaryPath);
  }

  /**
   * Injects a single-qubit Pauli error (`I`, `X`, `Y`, or `Z`) on `qubit` and performs syndrome recovery.
   *
   * @param qubit Physical qubit index `0..n`.
   * @param error Pauli error operator.
   * @param binaryPath Optional executable override path.
   * @return `ErrorRecoveryOutcome` with syndrome bitmask and recovered fidelity.
   */
  public recoverPauli(
    qubit: number,
    error: "I" | "X" | "Y" | "Z",
    binaryPath?: string,
  ): ErrorRecoveryOutcome {
    return runQeccJson<ErrorRecoveryOutcome>(
      ["qecc", "recover", "--code", this.family, "--qubit", String(qubit), "--error", error],
      binaryPath,
    );
  }

  /**
   * Demonstrates error discretization by applying $R_x(\text{rx}) R_z(\text{rz})$ on `qubit`,
   * projecting onto stabilizer syndrome subspaces, and recovering every branch.
   *
   * @param qubit Physical qubit index.
   * @param rx Continuous X-rotation angle in radians.
   * @param rz Continuous Z-rotation angle in radians.
   * @param binaryPath Optional executable override path.
   * @return `ContinuousDiscretizationOutcome` with worst-case branch fidelity.
   */
  public correctContinuousRotation(
    qubit: number,
    rx: number,
    rz: number,
    binaryPath?: string,
  ): ContinuousDiscretizationOutcome {
    return runQeccJson<ContinuousDiscretizationOutcome>(
      [
        "qecc",
        "discretize",
        "--code",
        this.family,
        "--qubit",
        String(qubit),
        "--rx",
        String(rx),
        "--rz",
        String(rz),
      ],
      binaryPath,
    );
  }

  /**
   * Simulates i.i.d. single-qubit noise across the encoded block and evaluates logical error rate vs. $p$.
   *
   * @param options Noise model, physical error rate `p`, trial count, and optional RNG seed.
   * @return `NoisyChannelOutcome` reporting logical error rate and break-even advantage.
   */
  public simulateNoise(options: NoisyChannelOptions): NoisyChannelOutcome {
    const args = [
      "qecc",
      "noise",
      "--code",
      this.family,
      "--noise",
      options.noise,
      "--p",
      String(options.physicalErrorRate),
      "--trials",
      String(options.trials ?? 5000),
    ];
    if (options.seed !== undefined) {
      args.push("--seed", String(options.seed));
    }
    return runQeccJson<NoisyChannelOutcome>(args, options.binaryPath);
  }
}

/**
 * Invokes `qlang qecc` and parses its JSON output.
 *
 * @param args CLI arguments.
 * @param explicitPath Optional executable override path.
 * @return Parsed JSON payload of type `T`.
 */
function runQeccJson<T>(args: readonly string[], explicitPath?: string): T {
  const binary = resolveQeccBinary(explicitPath);
  const stdout = execFileSync(binary, [...args], { encoding: "utf8" });
  return JSON.parse(stdout) as T;
}

/**
 * Resolves the native `qlang` binary path.
 *
 * @param explicitPath Optional caller override path.
 * @return Resolved executable path string.
 */
function resolveQeccBinary(explicitPath?: string): string {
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
