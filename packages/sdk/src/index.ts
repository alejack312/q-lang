/**
 * High-level TypeScript SDK for `q-lang` exposing dot-operator quantum algorithms.
 *
 * Lets TypeScript web and Node.js applications construct immutable `Graph`,
 * `QuantumSpace`, and `QuantumRegister` objects and invoke compiled quantum
 * walks, Grover search, and phase estimation via ergonomic dot notation
 * (`graph.quantumWalk(...)`) backed by the native Rust `qlang` compiler and
 * contiguous statevector simulator.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import {
  runBernsteinVazirani,
  runMaxCutAdiabaticFromEdges,
  type AdiabaticMaxCutOptions,
  type BernsteinVaziraniOptions,
  type BernsteinVaziraniOutcome,
  type MaxCutOutcome,
} from "./algorithms.ts";
import { synthesizeGraphStateFromEdges, type GraphStateOutcome } from "./mbqc.ts";

/** Default shot count used when a caller omits `shots`. */
const DEFAULT_SHOTS = 1024;

/** Default deterministic RNG seed matching the Rust CLI default. */
const DEFAULT_SEED = 5860662381927318833n;

/**
 * Execution options shared across all simulator invocations.
 */
export interface RunOptions {
  readonly shots?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Options for discrete-time Grover-coined quantum walk search on a `Graph`.
 */
export interface DiscreteWalkOptions extends RunOptions {
  readonly marked: readonly number[];
  readonly steps: number;
}

/**
 * Options for Childs–Goldstone continuous-time quantum walk search on a `Graph`.
 */
export interface ContinuousWalkOptions extends RunOptions {
  readonly marked: readonly number[];
  readonly time: number;
  readonly gamma?: number;
}

/**
 * Options for Grover amplitude amplification on a `QuantumSpace`.
 */
export interface QuantumSearchOptions extends RunOptions {
  readonly marked: readonly number[];
  readonly iterations?: number;
}

/**
 * Options for Quantum Phase Estimation on a `QuantumRegister`.
 */
export interface PhaseEstimationOptions extends RunOptions {
  readonly phase: number;
}

/**
 * Raw JSON readout structure returned by the Rust `qlang` CLI.
 */
export interface ReadoutResult {
  readonly name: string;
  readonly kind: "bitstring" | "graph_walk" | "quantum_search" | "phase_estimation" | "povm";
  readonly numQubits: number;
  readonly mostLikelyState: number;
  readonly mostLikelyBitstring: string;
  readonly mostLikelyProbability: number;
  readonly markedSuccessProbability: number | null;
  readonly estimatedPhase: number | null;
  readonly probabilities: readonly number[];
  readonly counts: Readonly<Record<string, number>>;
}

/**
 * Full simulation summary returned by `executeSource`.
 */
export interface SimulationOutput {
  readonly numQubits: number;
  readonly gateCount: number;
  readonly depth: number;
  readonly shots: number;
  readonly seed: number;
  readonly normSquared: number;
  readonly isNoisy: boolean;
  readonly purity: number;
  readonly vonNeumannEntropy: number | null;
  readonly outcomes: readonly ReadoutResult[];
}

/**
 * Typed outcome returned by `Graph.quantumWalk` and `Graph.continuousQuantumWalk`.
 */
export interface WalkOutcome {
  readonly algorithm: "discrete" | "continuous";
  readonly mostLikelyVertex: number;
  readonly mostLikelyProbability: number;
  readonly markedSuccessProbability: number;
  readonly vertexProbabilities: readonly number[];
  readonly counts: Readonly<Record<string, number>>;
  readonly numQubits: number;
  readonly gateCount: number;
  readonly openQasm3: string;
}

/**
 * Typed outcome returned by `QuantumSpace.quantumSearch`.
 */
export interface SearchOutcome<T> {
  readonly mostLikelyIndex: number;
  readonly mostLikelyItem: T;
  readonly mostLikelyProbability: number;
  readonly markedSuccessProbability: number;
  readonly probabilities: readonly number[];
  readonly counts: Readonly<Record<string, number>>;
  readonly numQubits: number;
  readonly gateCount: number;
  readonly openQasm3: string;
}

/**
 * Typed outcome returned by `QuantumRegister.qpe`.
 */
export interface PhaseOutcome {
  readonly estimatedPhase: number;
  readonly mostLikelyBitstring: string;
  readonly confidence: number;
  readonly probabilities: readonly number[];
  readonly numQubits: number;
  readonly gateCount: number;
  readonly openQasm3: string;
}

/**
 * Typed outcome alias for raw bitstring measurements in generated TypeScript bindings.
 */
export type MeasurementOutcome = ReadoutResult;

/**
 * Immutable undirected graph supporting dot-operator quantum walk algorithms.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class Graph {
  private readonly numVertices: number;
  private readonly edges: readonly (readonly [number, number])[];
  private readonly qlConstructor: string;

  /**
   * Private constructor enforcing creation through validated static factories.
   *
   * @param numVertices Number of vertices in the graph.
   * @param edges Immutable list of undirected `(u, v)` edges.
   * @param qlConstructor Surface `.ql` expression reconstructing this graph.
   */
  private constructor(
    numVertices: number,
    edges: readonly (readonly [number, number])[],
    qlConstructor: string,
  ) {
    this.numVertices = numVertices;
    this.edges = edges.map(([u, v]) => Object.freeze([u, v] as const));
    this.qlConstructor = qlConstructor;
  }

  /**
   * Creates the complete graph $K_n$ where every distinct pair of vertices is connected.
   *
   * @param numVertices Number of vertices ($n \ge 2$).
   * @return Immutable `Graph`.
   * @throws Error if `numVertices` is not an integer $\ge 2$.
   */
  public static complete(numVertices: number): Graph {
    if (!Number.isInteger(numVertices) || numVertices < 2) {
      throw new Error(`Graph.complete requires an integer >= 2, got ${numVertices}`);
    }
    const edges: [number, number][] = [];
    for (let u = 0; u < numVertices; u += 1) {
      for (let v = u + 1; v < numVertices; v += 1) {
        edges.push([u, v]);
      }
    }
    return new Graph(numVertices, edges, `Graph.complete(${numVertices})`);
  }

  /**
   * Creates the cycle graph $C_n$ connecting each vertex `v` to `(v + 1) % n`.
   *
   * @param numVertices Number of vertices ($n \ge 3$).
   * @return Immutable `Graph`.
   * @throws Error if `numVertices` is not an integer $\ge 3$.
   */
  public static cycle(numVertices: number): Graph {
    if (!Number.isInteger(numVertices) || numVertices < 3) {
      throw new Error(`Graph.cycle requires an integer >= 3, got ${numVertices}`);
    }
    const edges: [number, number][] = [];
    for (let u = 0; u < numVertices; u += 1) {
      edges.push([u, (u + 1) % numVertices]);
    }
    return new Graph(numVertices, edges, `Graph.cycle(${numVertices})`);
  }

  /**
   * Creates the $d$-dimensional hypercube graph $Q_d$ with $2^d$ vertices.
   *
   * @param dimension Hypercube dimension ($1 \le d \le 10$).
   * @return Immutable `Graph`.
   * @throws Error if `dimension` is out of bounds.
   */
  public static hypercube(dimension: number): Graph {
    if (!Number.isInteger(dimension) || dimension < 1 || dimension > 10) {
      throw new Error(`Graph.hypercube requires an integer in 1..10, got ${dimension}`);
    }
    const numVertices = 1 << dimension;
    const edges: [number, number][] = [];
    for (let u = 0; u < numVertices; u += 1) {
      for (let bit = 0; bit < dimension; bit += 1) {
        const v = u ^ (1 << bit);
        if (u < v) {
          edges.push([u, v]);
        }
      }
    }
    return new Graph(numVertices, edges, `Graph.hypercube(${dimension})`);
  }

  /**
   * Creates the universal BFK brickwork graph $B(\text{rows}, \text{cols})$ for MBQC/UBQC.
   *
   * @param rows Number of logical qubit rows ($\ge 2$).
   * @param cols Number of brickwork columns ($\ge 5$).
   * @return Immutable `Graph`.
   * @throws Error if `rows < 2` or `cols < 5`.
   */
  public static brickwork(rows: number, cols: number): Graph {
    if (!Number.isInteger(rows) || rows < 2 || !Number.isInteger(cols) || cols < 5) {
      throw new Error(
        `Graph.brickwork requires integer rows >= 2 and cols >= 5, got (${rows}, ${cols})`,
      );
    }
    const edges: [number, number][] = [];
    for (let r = 0; r < rows; r += 1) {
      for (let c = 0; c < cols - 1; c += 1) {
        edges.push([r * cols + c, r * cols + c + 1]);
      }
    }
    for (let c = 0; c < cols - 1; c += 1) {
      const mod8 = c % 8;
      if (mod8 === 2) {
        for (let r = 0; r < rows - 1; r += 2) {
          edges.push([r * cols + c, (r + 1) * cols + c]);
          edges.push([r * cols + c + 1, (r + 1) * cols + c + 1]);
        }
      } else if (mod8 === 6) {
        for (let r = 1; r < rows - 1; r += 2) {
          edges.push([r * cols + c, (r + 1) * cols + c]);
          edges.push([r * cols + c + 1, (r + 1) * cols + c + 1]);
        }
      }
    }
    return new Graph(rows * cols, edges, `Graph.brickwork(${rows}, ${cols})`);
  }

  /**
   * Creates an arbitrary simple undirected graph from a vertex count and edge pairs.
   *
   * @param numVertices Number of vertices ($\ge 1$).
   * @param edges Undirected `[u, v]` vertex pairs.
   * @return Immutable `Graph`.
   * @throws Error if `numVertices < 1` or any endpoint is out of bounds.
   */
  public static fromEdges(
    numVertices: number,
    edges: readonly (readonly [number, number])[],
  ): Graph {
    if (!Number.isInteger(numVertices) || numVertices < 1) {
      throw new Error(`Graph.fromEdges requires numVertices >= 1, got ${numVertices}`);
    }
    for (const [u, v] of edges) {
      if (
        !Number.isInteger(u) ||
        !Number.isInteger(v) ||
        u < 0 ||
        u >= numVertices ||
        v < 0 ||
        v >= numVertices
      ) {
        throw new Error(`Edge [${u}, ${v}] is out of bounds for ${numVertices} vertices`);
      }
    }
    const edgeList = edges.map(([u, v]) => `[${u}, ${v}]`).join(", ");
    return new Graph(
      numVertices,
      edges,
      `Graph.fromEdges(${numVertices}, [${edgeList}])`,
    );
  }

  /**
   * Returns the number of vertices in this graph.
   *
   * @return Vertex count.
   */
  public getNumVertices(): number {
    return this.numVertices;
  }

  /**
   * Returns a defensive copy of the undirected edge list.
   *
   * @return New array of immutable `[u, v]` edge tuples.
   */
  public getEdges(): readonly (readonly [number, number])[] {
    return this.edges.map(([u, v]) => [u, v] as const);
  }

  /**
   * Synthesizes the canonical graph state $|G\rangle = \prod_{(u,v)\in E} CZ_{uv} |+\rangle^{\otimes |V|}$,
   * verifies all $|V|$ Pauli stabilizer generators $K_u = X_u \bigotimes_{v \in N(u)} Z_v$ ($\langle K_u \rangle = +1$),
   * and returns the compiled OpenQASM 3.0 circuit.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `GraphStateOutcome` containing verified stabilizers and OpenQASM 3.0.
   */
  public toGraphState(binaryPath?: string): GraphStateOutcome {
    return synthesizeGraphStateFromEdges(this.numVertices, this.edges, binaryPath);
  }

  /**
   * Solves MaxCut on this graph via Adiabatic Quantum Computation (2nd-order Suzuki–Trotter evolution).
   *
   * @param options Optional evolution time `time` and Trotter step count `steps`.
   * @return `MaxCutOutcome` reporting cut value, optimal-subspace probability, and spectral gap.
   */
  public maxCutAdiabatic(options?: AdiabaticMaxCutOptions): MaxCutOutcome {
    return runMaxCutAdiabaticFromEdges(this.numVertices, this.edges, options);
  }

  /**
   * Runs a discrete-time Grover-coined flip-flop quantum walk on this graph.
   *
   * @param options Marked vertices, step count, and optional simulation settings.
   * @return Typed `WalkOutcome` with exact vertex probabilities, counts, and OpenQASM 3.0.
   * @throws Error if compilation or simulation fails.
   */
  public quantumWalk(options: DiscreteWalkOptions): WalkOutcome {
    const markedLiteral = formatIntArray(options.marked);
    const source = [
      `let g: Graph = ${this.qlConstructor};`,
      `let walk: WalkResult = g.quantumWalk(marked: ${markedLiteral}, steps: ${options.steps});`,
    ].join("\n");
    const sim = executeSource(source, options);
    const qasm = compileToOpenQasm(source, options.binaryPath);
    const outcome = sim.outcomes[0];
    return {
      algorithm: "discrete",
      mostLikelyVertex: outcome.mostLikelyState,
      mostLikelyProbability: outcome.mostLikelyProbability,
      markedSuccessProbability: outcome.markedSuccessProbability ?? 0,
      vertexProbabilities: outcome.probabilities.slice(0, this.numVertices),
      counts: outcome.counts,
      numQubits: sim.numQubits,
      gateCount: sim.gateCount,
      openQasm3: qasm,
    };
  }

  /**
   * Runs a Childs–Goldstone continuous-time quantum walk on this graph.
   *
   * @param options Marked vertices, evolution time, optional hopping rate `gamma`, and run options.
   * @return Typed `WalkOutcome` with exact vertex probabilities, counts, and OpenQASM 3.0.
   * @throws Error if compilation or simulation fails.
   */
  public continuousQuantumWalk(options: ContinuousWalkOptions): WalkOutcome {
    const markedLiteral = formatIntArray(options.marked);
    const gammaPart = options.gamma !== undefined ? `, gamma: ${options.gamma}` : "";
    const source = [
      `let g: Graph = ${this.qlConstructor};`,
      `let walk: WalkResult = g.continuousQuantumWalk(marked: ${markedLiteral}, time: ${options.time}${gammaPart});`,
    ].join("\n");
    const sim = executeSource(source, options);
    const qasm = compileToOpenQasm(source, options.binaryPath);
    const outcome = sim.outcomes[0];
    return {
      algorithm: "continuous",
      mostLikelyVertex: outcome.mostLikelyState,
      mostLikelyProbability: outcome.mostLikelyProbability,
      markedSuccessProbability: outcome.markedSuccessProbability ?? 0,
      vertexProbabilities: outcome.probabilities.slice(0, this.numVertices),
      counts: outcome.counts,
      numQubits: sim.numQubits,
      gateCount: sim.gateCount,
      openQasm3: qasm,
    };
  }
}

/**
 * Immutable collection wrapper providing dot-operator Grover search over arbitrary items.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class QuantumSpace<T> {
  private readonly items: readonly T[];

  /**
   * Constructs a `QuantumSpace` from a defensive copy of `items`.
   *
   * @param items Non-empty array of searchable elements (at least 2 items).
   * @throws Error if `items.length < 2`.
   */
  public constructor(items: readonly T[]) {
    if (items.length < 2) {
      throw new Error(`QuantumSpace requires at least 2 items, got ${items.length}`);
    }
    this.items = [...items];
  }

  /**
   * Returns the number of elements in the search space.
   *
   * @return Element count.
   */
  public getLength(): number {
    return this.items.length;
  }

  /**
   * Runs Grover's quantum search algorithm to amplify the indices in `options.marked`.
   *
   * @param options Marked target indices and optional explicit Grover iteration count.
   * @return Typed `SearchOutcome<T>` identifying the amplified element and exact probabilities.
   * @throws Error if compilation or simulation fails.
   */
  public quantumSearch(options: QuantumSearchOptions): SearchOutcome<T> {
    const indexArray = formatIntArray(Array.from({ length: this.items.length }, (_, i) => i));
    const markedLiteral = formatIntArray(options.marked);
    const iterPart =
      options.iterations !== undefined ? `, iterations: ${options.iterations}` : "";
    const source = [
      `let space: Array<Int> = ${indexArray};`,
      `let found: SearchResult = space.quantumSearch(marked: ${markedLiteral}${iterPart});`,
    ].join("\n");
    const sim = executeSource(source, options);
    const qasm = compileToOpenQasm(source, options.binaryPath);
    const outcome = sim.outcomes[0];
    return {
      mostLikelyIndex: outcome.mostLikelyState,
      mostLikelyItem: this.items[outcome.mostLikelyState],
      mostLikelyProbability: outcome.mostLikelyProbability,
      markedSuccessProbability: outcome.markedSuccessProbability ?? 0,
      probabilities: outcome.probabilities.slice(0, this.items.length),
      counts: outcome.counts,
      numQubits: sim.numQubits,
      gateCount: sim.gateCount,
      openQasm3: qasm,
    };
  }
}

/**
 * High-level handle for running Quantum Phase Estimation on a precision register.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class QuantumRegister {
  private readonly numQubits: number;

  /**
   * Constructs a `QuantumRegister` of `numQubits` precision qubits.
   *
   * @param numQubits Positive integer register width.
   * @throws Error if `numQubits < 1`.
   */
  public constructor(numQubits: number) {
    if (!Number.isInteger(numQubits) || numQubits < 1) {
      throw new Error(`QuantumRegister requires a positive integer width, got ${numQubits}`);
    }
    this.numQubits = numQubits;
  }

  /**
   * Returns the register width in qubits.
   *
   * @return Qubit count.
   */
  public getNumQubits(): number {
    return this.numQubits;
  }

  /**
   * Runs Quantum Phase Estimation (QPE) to recover eigenphase $\phi \in [0, 1)$.
   *
   * @param options Target eigenphase and optional simulation settings.
   * @return Typed `PhaseOutcome` containing the estimated phase and confidence.
   * @throws Error if compilation or simulation fails.
   */
  public qpe(options: PhaseEstimationOptions): PhaseOutcome {
    const source = [
      `let reg: QRegister = QRegister(${this.numQubits});`,
      `let est: PhaseResult = reg.qpe(phase: ${options.phase});`,
    ].join("\n");
    const sim = executeSource(source, options);
    const qasm = compileToOpenQasm(source, options.binaryPath);
    const outcome = sim.outcomes[0];
    return {
      estimatedPhase: outcome.estimatedPhase ?? 0,
      mostLikelyBitstring: outcome.mostLikelyBitstring,
      confidence: outcome.mostLikelyProbability,
      probabilities: outcome.probabilities,
      numQubits: sim.numQubits,
      gateCount: sim.gateCount,
      openQasm3: qasm,
    };
  }

  /**
   * Runs single-query Bernstein–Vazirani on this register to recover `options.secret`.
   *
   * @param options Hidden integer `secret` and oracle mode (`"phase"` or `"bit"`).
   * @return `BernsteinVaziraniOutcome` with recovered value, probability 1.0, and OpenQASM 3.0.
   */
  public bernsteinVazirani(options: BernsteinVaziraniOptions): BernsteinVaziraniOutcome {
    return runBernsteinVazirani(this.numQubits, options);
  }
}

/**
 * Convenience factory wrapping any TypeScript array into a dot-operator `QuantumSpace`.
 *
 * @param items Searchable array with at least 2 elements.
 * @return Immutable `QuantumSpace<T>`.
 */
export function quantumSpace<T>(items: readonly T[]): QuantumSpace<T> {
  return new QuantumSpace(items);
}

/**
 * Compiles and executes raw `.ql` source code on the native Rust `qlang` simulator.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional shot count, RNG seed, and binary path override.
 * @return Parsed `SimulationOutput`.
 * @throws Error if the compiler rejects the source or the CLI binary cannot be located.
 */
export function executeSource(source: string, options?: RunOptions): SimulationOutput {
  const binary = resolveBinaryPath(options?.binaryPath);
  const shots = options?.shots ?? DEFAULT_SHOTS;
  const seed = options?.seed ?? DEFAULT_SEED;
  const raw = execFileSync(
    binary,
    ["eval", "--code", source, "--shots", String(shots), "--seed", String(seed), "--json"],
    { encoding: "utf8" },
  );
  return JSON.parse(raw) as SimulationOutput;
}

/**
 * Compiles `.ql` source code into optimized OpenQASM 3.0.
 *
 * @param source Valid `.ql` source text.
 * @param binaryPath Optional override path to the `qlang` executable.
 * @return OpenQASM 3.0 source string.
 * @throws Error if compilation fails.
 */
export function compileToOpenQasm(source: string, binaryPath?: string): string {
  const binary = resolveBinaryPath(binaryPath);
  return execFileSync(binary, ["qasm", "--code", source], { encoding: "utf8" });
}

/**
 * Runs static syntax, type, and no-cloning verification on `.ql` source code.
 *
 * @param source `.ql` source text to check.
 * @param binaryPath Optional override path to the `qlang` executable.
 * @throws Error with compiler diagnostics if the source violates type or no-cloning rules.
 */
export function checkSource(source: string, binaryPath?: string): void {
  const binary = resolveBinaryPath(binaryPath);
  execFileSync(binary, ["check", "--code", source], { encoding: "utf8" });
}

/**
 * Locates the compiled Rust `qlang` executable across explicit overrides, release, and debug paths.
 *
 * @param explicitPath Optional caller-provided executable path.
 * @return Resolved path to the `qlang` binary.
 * @throws Error if no built binary is found.
 */
function resolveBinaryPath(explicitPath?: string): string {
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
  const candidates = [
    resolve(repoRoot, "target", "release", exeName),
    resolve(repoRoot, "target", "debug", exeName),
  ];
  for (const candidate of candidates) {
    if (existsSync(candidate)) {
      return candidate;
    }
  }
  throw new Error(
    `Could not locate '${exeName}'. Run 'cargo build --release' in the q-lang repository root first.`,
  );
}

/**
 * Formats an integer array into `.ql` array literal syntax `[a, b, c]`.
 *
 * @param values Integer array to format.
 * @return `.ql` literal string.
 */
function formatIntArray(values: readonly number[]): string {
  return `[${values.map((v) => String(Math.trunc(v))).join(", ")}]`;
}

export {
  DensityMatrix,
  QuantumChannel,
  unambiguousStateDiscrimination,
  type ChannelApplication,
  type ChannelRepresentation,
  type ComplexMatrix,
  type StateAnalysis,
  type StateComparison,
  type UsdResult,
} from "./qit.ts";

export {
  MbqcPattern,
  runVubqcVerification,
  type GraphStateOutcome,
  type PatternAnalysis,
  type StabilizerCheck,
  type UbqcOutcome,
  type VubqcOptions,
  type VubqcOutcome,
} from "./mbqc.ts";

export {
  runAdiabaticGrover,
  runShorFactor,
  type AdiabaticGroverOptions,
  type AdiabaticGroverOutcome,
  type AdiabaticMaxCutOptions,
  type BernsteinVaziraniOptions,
  type BernsteinVaziraniOutcome,
  type MaxCutOutcome,
  type ShorOptions,
  type ShorOutcome,
} from "./algorithms.ts";

export {
  analyzeCqSecrecy,
  bb84KeyRates,
  runBb84,
  runSuperdenseCoding,
  runTeleportation,
  type Bb84Options,
  type Bb84Outcome,
  type CqSecrecyOutcome,
  type KeyRateOutcome,
  type SuperdenseOptions,
  type SuperdenseOutcome,
  type TeleportBranchOutcome,
  type TeleportationOptions,
  type TeleportationOutcome,
} from "./crypto.ts";

export {
  StabilizerCode,
  type CodeFamilyName,
  type CodeInspection,
  type ContinuousDiscretizationOutcome,
  type ErrorRecoveryOutcome,
  type NoiseChannelName,
  type NoisyChannelOptions,
  type NoisyChannelOutcome,
} from "./qecc.ts";

export {
  compareSqlVsHeisenberg,
  evaluateBlochQfim,
  runPhaseInference,
  type BlochQfimOptions,
  type BlochQfimOutcome,
  type MetrologyScalingOptions,
  type MetrologyScalingOutcome,
  type PhaseInferenceOptions,
  type PhaseInferenceOutcome,
} from "./metrology.ts";
