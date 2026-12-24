/**
 * High-level TypeScript dot-operator API for MBQC, Graph States, UBQC, and VUBQC.
 *
 * Exposes `GraphStateOutcome`, `MbqcPattern` (with NEMC standardization, causal
 * flow, and branch-complete strong determinism verification), `runUbqcProtocol1`,
 * and `runVubqcVerification` backed by the native Rust `qlang mbqc` engine.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Single verified stabilizer generator $K_u = X_u \bigotimes_{v \in N(u)} Z_v$ for a graph state.
 */
export interface StabilizerCheck {
  readonly generator: string;
  readonly expectation: number;
}

/**
 * Outcome returned by `Graph.toGraphState()` including verified stabilizers and OpenQASM 3.0.
 */
export interface GraphStateOutcome {
  readonly numVertices: number;
  readonly numEdges: number;
  readonly allStabilizersVerified: boolean;
  readonly stabilizers: readonly StabilizerCheck[];
  readonly openQasm3: string;
}

/**
 * Result of standardizing and branch-verifying an MBQC Measurement Calculus pattern.
 */
export interface PatternAnalysis {
  readonly gate: string;
  readonly numQubits: number;
  readonly isStandardized: boolean;
  readonly hasCausalFlow: boolean;
  readonly totalBranches: number;
  readonly totalProbability: number;
  readonly minBranchFidelity: number;
  readonly isStronglyDeterministic: boolean;
  readonly calculus: string;
}

/**
 * Result of executing Universal Blind Quantum Computation (UBQC Protocol 1).
 */
export interface UbqcOutcome {
  readonly gate: string;
  readonly correctnessFidelity: number;
  readonly blindnessTraceDistance: number;
  readonly announcedAngles: Readonly<Record<string, number>>;
}

/**
 * Options for Verifiable Blind Quantum Computation (VUBQC) trap rounds on a brickwork state.
 */
export interface VubqcOptions {
  readonly rows?: number;
  readonly cols?: number;
  readonly trapVertex?: number;
  readonly rounds?: number;
  readonly cheatProbability?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Result of running VUBQC trap-and-dummy verification rounds against an honest or cheating server.
 */
export interface VubqcOutcome {
  readonly rows: number;
  readonly cols: number;
  readonly trapVertex: number;
  readonly numRounds: number;
  readonly trapsPassed: number;
  readonly trapsFailed: number;
  readonly accepted: boolean;
  readonly cheatProbability: number;
}

/**
 * High-level Measurement Calculus pattern handle supporting standardization, flow, and UBQC execution.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class MbqcPattern {
  private readonly gate: string;
  private readonly alpha: number;
  private readonly beta: number;

  /**
   * Private constructor enforcing creation via validated universal gadget factories.
   *
   * @param gate Canonical gate name understood by `qlang mbqc`.
   * @param alpha Primary rotation angle in radians.
   * @param beta Secondary rotation angle in radians.
   */
  private constructor(gate: string, alpha = 0, beta = 0) {
    this.gate = gate;
    this.alpha = alpha;
    this.beta = beta;
  }

  /**
   * Creates the 2-qubit MBQC Hadamard pattern $H = X_1^{s_0} M_0^0 E_{01} N_1$.
   *
   * @return Immutable `MbqcPattern`.
   */
  public static hadamard(): MbqcPattern {
    return new MbqcPattern("hadamard");
  }

  /**
   * Creates the universal one-qubit MBQC pattern $J(\alpha) = X_1^{s_0} M_0^{-\alpha} E_{01} N_1$.
   *
   * @param alpha Angle $\alpha$ in radians.
   * @return Immutable `MbqcPattern`.
   */
  public static jGate(alpha: number): MbqcPattern {
    return new MbqcPattern("j", alpha);
  }

  /**
   * Creates the standardized 3-qubit MBQC phase gate pattern $P(\alpha) = J(0) \circ J(\alpha)$.
   *
   * @param alpha Phase angle in radians.
   * @return Immutable `MbqcPattern`.
   */
  public static phaseGate(alpha: number): MbqcPattern {
    return new MbqcPattern("phase", alpha);
  }

  /**
   * Creates the standardized 4-qubit MBQC CNOT pattern.
   *
   * @return Immutable `MbqcPattern`.
   */
  public static cnot(): MbqcPattern {
    return new MbqcPattern("cnot");
  }

  /**
   * Creates the standardized 4-qubit composition $J(\alpha) \circ J(0) \circ J(\beta) = J(\alpha + \beta)$.
   *
   * @param alpha Outer angle $\alpha$ in radians.
   * @param beta Inner angle $\beta$ in radians.
   * @return Immutable `MbqcPattern`.
   */
  public static composeJ(alpha: number, beta: number): MbqcPattern {
    return new MbqcPattern("j-compose", alpha, beta);
  }

  /**
   * Standardizes the pattern into NEMC form, checks causal flow, and verifies strong determinism across all $2^m$ branches.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `PatternAnalysis` report.
   */
  public verify(binaryPath?: string): PatternAnalysis {
    return runMbqcJson<PatternAnalysis>(
      [
        "mbqc",
        "pattern",
        "--gate",
        this.gate,
        "--alpha",
        String(this.alpha),
        "--beta",
        String(this.beta),
      ],
      binaryPath,
    );
  }

  /**
   * Executes this pattern blindly via UBQC Protocol 1, returning correctness fidelity and blindness trace distance.
   *
   * @param seed Optional deterministic PRNG seed.
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `UbqcOutcome` report.
   */
  public runBlind(seed?: number | bigint, binaryPath?: string): UbqcOutcome {
    const args = [
      "mbqc",
      "ubqc",
      "--gate",
      this.gate,
      "--alpha",
      String(this.alpha),
      "--beta",
      String(this.beta),
    ];
    if (seed !== undefined) {
      args.push("--seed", String(seed));
    }
    return runMbqcJson<UbqcOutcome>(args, binaryPath);
  }
}

/**
 * Runs Verifiable Universal Blind Quantum Computation (VUBQC) trap rounds on a brickwork graph.
 *
 * @param options Brickwork dimensions, trap vertex, round count, and Bob's cheating probability.
 * @return `VubqcOutcome` reporting passed/failed traps and acceptance decision.
 */
export function runVubqcVerification(options?: VubqcOptions): VubqcOutcome {
  const args = [
    "mbqc",
    "vubqc",
    "--rows",
    String(options?.rows ?? 2),
    "--cols",
    String(options?.cols ?? 5),
    "--trap",
    String(options?.trapVertex ?? 2),
    "--rounds",
    String(options?.rounds ?? 20),
    "--cheat",
    String(options?.cheatProbability ?? 0),
  ];
  if (options?.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
  return runMbqcJson<VubqcOutcome>(args, options?.binaryPath);
}

/**
 * Synthesizes and stabilizer-verifies the graph state $|G\rangle$ for an explicit vertex count and edge list.
 *
 * @param numVertices Vertex count $|V|$.
 * @param edges Undirected `[u, v]` edges.
 * @param binaryPath Optional override path to `qlang`.
 * @return `GraphStateOutcome` with verified stabilizer expectations and OpenQASM 3.0.
 */
export function synthesizeGraphStateFromEdges(
  numVertices: number,
  edges: readonly (readonly [number, number])[],
  binaryPath?: string,
): GraphStateOutcome {
  const edgeSpec = edges.map(([u, v]) => `${u}-${v}`).join(",");
  return runMbqcJson<GraphStateOutcome>(
    ["mbqc", "graph-state", "--kind", "edges", "--n", String(numVertices), "--edges", edgeSpec],
    binaryPath,
  );
}

/**
 * Executes a `qlang mbqc` command and parses its JSON output.
 *
 * @param args CLI arguments passed to `qlang`.
 * @param explicitPath Optional executable override path.
 * @return Parsed JSON payload of type `T`.
 */
function runMbqcJson<T>(args: readonly string[], explicitPath?: string): T {
  const binary = resolveMbqcBinary(explicitPath);
  const stdout = execFileSync(binary, [...args], { encoding: "utf8" });
  return JSON.parse(stdout) as T;
}

/**
 * Resolves the compiled native `qlang` binary path.
 *
 * @param explicitPath Optional caller override path.
 * @return Resolved path string.
 */
function resolveMbqcBinary(explicitPath?: string): string {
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
