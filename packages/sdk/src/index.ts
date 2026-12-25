/**
 * High-level TypeScript SDK for `q-lang` exposing dot-operator quantum algorithms.
 *
 * Lets browser and Node.js applications construct immutable `Graph`,
 * `QuantumSpace`, and `QuantumRegister` objects and invoke compiled quantum
 * walks, Grover search, phase estimation, open quantum systems, MBQC, QCrypt,
 * QECC, and Quantum Metrology via ergonomic dot notation (`graph.quantumWalk(...)`)
 * backed directly by the in-process `q_lang.wasm` WebAssembly runtime (with
 * optional native CLI fallback in Node.js).
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends ./algorithms.ts, ./mbqc.ts, ./runtime.ts
 */

import {
  runBernsteinVazirani,
  runMaxCutAdiabaticFromEdges,
  type AdiabaticMaxCutOptions,
  type BernsteinVaziraniOptions,
  type BernsteinVaziraniOutcome,
  type MaxCutOutcome,
} from "./algorithms.ts";
import { synthesizeGraphStateFromEdges, type GraphStateOutcome } from "./mbqc.ts";
import { invokeQlang, invokeQlangJson } from "./runtime.ts";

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
   * Creates the edgeless $n$-vertex product-state baseline graph (weight-1 IQP generators).
   *
   * @param numVertices Number of vertices ($n \ge 1$).
   * @return Immutable `Graph`.
   */
  public static productState(numVertices: number): Graph {
    if (!Number.isInteger(numVertices) || numVertices < 1) {
      throw new Error(`Graph.productState requires an integer >= 1, got ${numVertices}`);
    }
    return new Graph(numVertices, [], `Graph.productState(${numVertices})`);
  }

  /**
   * Creates the strict open-boundary 2D $L \times L$ ZZ square lattice ($n = L^2 \ge 4$).
   *
   * @param numVertices Perfect-square vertex count $n = L^2$ (e.g., 4, 9, 16).
   * @return Immutable `Graph`.
   */
  public static lattice2d(numVertices: number): Graph {
    const side = Math.round(Math.sqrt(numVertices));
    if (!Number.isInteger(numVertices) || side < 2 || side * side !== numVertices) {
      throw new Error(
        `Graph.lattice2d requires a perfect square >= 4 (e.g., 4, 9, 16), got ${numVertices}`,
      );
    }
    const edges: [number, number][] = [];
    for (let r = 0; r < side; r += 1) {
      for (let c = 0; c < side; c += 1) {
        const q = r * side + c;
        if (c + 1 < side) {
          edges.push([q, q + 1]);
        }
        if (r + 1 < side) {
          edges.push([q, q + side]);
        }
      }
    }
    return new Graph(numVertices, edges, `Graph.lattice2d(${numVertices})`);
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
 * Differential optimization verification summary returned by `verifySource`.
 */
export interface VerificationOutcome {
  readonly name: string;
  readonly verified: boolean;
  readonly fidelity: number;
  readonly gatesBefore: number;
  readonly gatesAfter: number;
  readonly depthBefore: number;
  readonly depthAfter: number;
}

/** Supported physical coupling-map topology presets for `transpileSource` and `estimateSourceResources`. */
export type HardwareTargetName = "all-to-all" | "linear" | "grid" | "heavy-hex";

/** Supported native basis gate sets for hardware transpilation. */
export type NativeBasisName = "elementary" | "ibm-eagle" | "ibm-heron" | "ionq";

/** Honest hardware resource metrics and Abstraction Cliff warnings returned by `estimateSourceResources`. */
export interface ResourceMetrics {
  readonly logicalQubits: number;
  readonly totalGates: number;
  readonly singleQubitGates: number;
  readonly twoQubitGates: number;
  readonly tCount: number;
  readonly toffoliCount: number;
  readonly circuitDepth: number;
  readonly twoQubitDepth: number;
  readonly opaqueUnitaryCount: number;
  readonly maxOpaqueUnitaryQubits: number;
  readonly midCircuitMeasurements?: number;
  readonly resets?: number;
  readonly estimatedDurationNs?: number;
  readonly idleDecoherenceLoss?: number;
  readonly estimatedSuccessProbability: number;
  readonly warnings: readonly string[];
}

/** Wrapper returned by `estimateSourceResources`. */
export interface ResourceReport {
  readonly circuitName: string;
  readonly target: string;
  readonly basis: string;
  readonly resources: ResourceMetrics;
}

/** Options controlling hardware transpilation and resource estimation. */
export interface TranspileOptions {
  readonly target?: HardwareTargetName;
  readonly basis?: NativeBasisName;
  readonly dynamicalDecoupling?: boolean;
  readonly uncomputeStrategy?: string;
  readonly binaryPath?: string;
}

/** Full transpilation output returned by `transpileSource`. */
export interface TranspileReport {
  readonly target: string;
  readonly basis: string;
  readonly physicalQubits: number;
  readonly swapsInserted: number;
  readonly reconciliationSwaps?: number;
  readonly initialLayout: readonly number[];
  readonly finalLayout: readonly number[];
  readonly resources: ResourceMetrics;
  readonly openQasm3: string;
}

/** Analytic parameter-shift gradient report returned by `computeParamShift`. */
export interface ParamShiftReport {
  readonly circuitName: string;
  readonly paramIndex: number;
  readonly paramName: string;
  readonly paramValue: number;
  readonly shift: number;
  readonly numTerms: number;
  readonly shots: number;
  readonly seed: number;
  readonly expectationZ0: number;
  readonly plusExpectationZ0: number;
  readonly minusExpectationZ0: number;
  readonly gradientExpectationZ0: number;
  readonly probZero: number;
  readonly gradientProbZero: number;
  readonly probabilities: readonly number[];
  readonly plusProbabilities: readonly number[];
  readonly minusProbabilities: readonly number[];
  readonly gradientProbabilities: readonly number[];
}

/** Bennett pebble-game space-time schedule report returned by `planBennettPebbling`. */
export interface PebbleReport {
  readonly steps: number;
  readonly strategy: string;
  readonly budget: number | null;
  readonly minAncillas: number;
  readonly peakAncillas: number;
  readonly totalComputeSteps: number;
  readonly totalUncomputeSteps: number;
  readonly totalSteps: number;
  readonly gateOptimalAncillas: number;
  readonly gateOptimalSteps: number;
  readonly spaceOptimalAncillas: number;
  readonly spaceOptimalSteps: number;
  readonly ancillaSavings: number;
  readonly gateOverheadRatio: number;
  readonly actions: readonly string[];
}

/** Readout summary returned by `runStabilizer`. */
export interface StabilizerReadoutSummary {
  readonly name: string;
  readonly numQubits: number;
  readonly mostLikelyBitstring: string;
  readonly mostLikelyProbability: number;
  readonly counts: Readonly<Record<string, number>>;
}

/** High-scale Clifford simulation report returned by `runStabilizer` (1,000+ qubits). */
export interface StabilizerReport {
  readonly backend: "chp_stabilizer";
  readonly numQubits: number;
  readonly gateCount: number;
  readonly depth: number;
  readonly shots: number;
  readonly seed: number;
  readonly isDynamic: boolean;
  readonly readouts: readonly StabilizerReadoutSummary[];
}

/** Symbolic CHP / ZX-calculus equivalence verification report returned by `verifySymbolic`. */
export interface SymbolicVerificationReport {
  readonly name: string;
  readonly status: "proven_equivalent" | "proven_not_equivalent" | "inconclusive";
  readonly verified: boolean;
  readonly method: string;
  readonly numQubits: number;
  readonly initialSpiders: number;
  readonly finalSpiders: number;
  readonly rewritesApplied: number;
  readonly gatesBefore: number;
  readonly gatesAfter: number;
  readonly depthBefore: number;
  readonly depthAfter: number;
}

/**
 * Compiles and executes raw `.ql` source code on the active WebAssembly or native `qlang` runtime.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional shot count, RNG seed, parameter bindings, uncompute strategy, and CLI binary path.
 * @return Parsed `SimulationOutput`.
 * @throws Error if compilation fails or no runtime is initialized in a browser.
 */
export function executeSource(
  source: string,
  options?: RunOptions & { readonly bind?: readonly number[]; readonly uncomputeStrategy?: string },
): SimulationOutput {
  const shots = options?.shots ?? DEFAULT_SHOTS;
  const seed = options?.seed ?? DEFAULT_SEED;
  const args = ["eval", "--code", source, "--shots", String(shots), "--seed", String(seed), "--json"];
  if (options?.bind && options.bind.length > 0) {
    args.push("--bind", options.bind.map((v) => String(v)).join(","));
  }
  if (options?.uncomputeStrategy) {
    args.push("--uncompute-strategy", options.uncomputeStrategy);
  }
  return invokeQlangJson<SimulationOutput>(args, options?.binaryPath);
}

/**
 * Compiles `.ql` source code into optimized OpenQASM 3.0.
 *
 * @param source Valid `.ql` source text.
 * @param binaryPath Optional override path to the native `qlang` executable.
 * @return OpenQASM 3.0 source string.
 * @throws Error if compilation fails.
 */
export function compileToOpenQasm(source: string, binaryPath?: string): string {
  return invokeQlang(["qasm", "--code", source], binaryPath);
}

/**
 * Runs static syntax, type, and no-cloning verification on `.ql` source code.
 *
 * @param source `.ql` source text to check.
 * @param binaryPath Optional override path to the native `qlang` executable.
 * @throws Error with compiler diagnostics if the source violates type or no-cloning rules.
 */
export function checkSource(source: string, binaryPath?: string): void {
  invokeQlang(["check", "--code", source], binaryPath);
}

/**
 * Compiles `.ql` source code and differentially verifies unoptimized vs. optimized state fidelity.
 *
 * @param source Valid `.ql` source text (unitary or noisy open quantum system).
 * @param binaryPath Optional override path to the native `qlang` executable.
 * @return `VerificationOutcome` reporting fidelity and before/after gate/depth metrics.
 */
export function verifySource(source: string, binaryPath?: string): VerificationOutcome {
  return invokeQlangJson<VerificationOutcome>(
    ["verify", "--code", source, "--json"],
    binaryPath,
  );
}

/**
 * Synthesizes opaque unitaries/state-preps, routes via CFG-aware bidirectional SABRE onto a physical
 * coupling map (supporting both static unitary and dynamic mid-circuit feedback circuits), translates
 * to the target native basis, optionally inserts dynamical decoupling pulses (`--dd`), and returns
 * zero-stub OpenQASM 3.0 plus honest resource metrics.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional hardware target topology, native basis, dynamical decoupling, and CLI binary path.
 * @return Parsed `TranspileReport`.
 */
export function transpileSource(source: string, options?: TranspileOptions): TranspileReport {
  const args = ["transpile", "--code", source];
  if (options?.target) {
    args.push("--target", options.target);
  }
  if (options?.basis) {
    args.push("--basis", options.basis);
  }
  if (options?.dynamicalDecoupling) {
    args.push("--dd");
  }
  if (options?.uncomputeStrategy) {
    args.push("--uncompute-strategy", options.uncomputeStrategy);
  }
  return invokeQlangJson<TranspileReport>(args, options?.binaryPath);
}

/**
 * Computes honest hardware resource metrics (CNOT count, T-count, two-qubit depth, NISQ success
 * probability, idle-qubit latency, and Abstraction Cliff warnings) for compiled `.ql` source code.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional hardware target topology, native basis, and CLI binary path.
 * @return Parsed `ResourceReport`.
 */
export function estimateSourceResources(
  source: string,
  options?: TranspileOptions,
): ResourceReport {
  const args = ["resources", "--code", source];
  if (options?.target) {
    args.push("--target", options.target);
  }
  if (options?.basis) {
    args.push("--basis", options.basis);
  }
  if (options?.uncomputeStrategy) {
    args.push("--uncompute-strategy", options.uncomputeStrategy);
  }
  return invokeQlangJson<ResourceReport>(args, options?.binaryPath);
}

/**
 * Computes the exact analytic parameter-shift gradient of a symbolic parametric `.ql` circuit.
 *
 * @param source Valid parametric `.ql` source declaring `param ...`.
 * @param param Target parameter index or name (e.g., `0` or `"theta_0"`).
 * @param values Parameter vector $\vec{\theta}$ at which to evaluate the gradient.
 * @param options Optional shift (default $\pi/2$), shot count, seed, and CLI binary path.
 * @return Parsed `ParamShiftReport`.
 */
export function computeParamShift(
  source: string,
  param: number | string,
  values: readonly number[],
  options?: RunOptions & { readonly shift?: number },
): ParamShiftReport {
  const args = [
    "param-shift",
    "--code",
    source,
    "--param",
    String(param),
    "--values",
    values.map((v) => String(v)).join(","),
  ];
  if (options?.shift !== undefined) {
    args.push("--shift", String(options.shift));
  }
  if (options?.shots !== undefined) {
    args.push("--shots", String(options.shots));
  }
  if (options?.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
  return invokeQlangJson<ParamShiftReport>(args, options?.binaryPath);
}

/**
 * Solves Bennett's reversible pebble game for a `steps`-stage `qfree` computation chain.
 *
 * @param steps Number of reversible computation stages ($N \ge 1$).
 * @param options Optional ancilla `budget` or `strategy` (`"space"`, `"gate"`, `"balanced:K"`).
 * @return Parsed `PebbleReport` with peak ancillas, compute/uncompute steps, and schedule.
 */
export function planBennettPebbling(
  steps: number,
  options?: { readonly budget?: number; readonly strategy?: string; readonly binaryPath?: string },
): PebbleReport {
  const args = ["pebble", "--steps", String(steps)];
  if (options?.budget !== undefined) {
    args.push("--budget", String(options.budget));
  }
  if (options?.strategy) {
    args.push("--strategy", options.strategy);
  }
  return invokeQlangJson<PebbleReport>(args, options?.binaryPath);
}

/**
 * Executes a static or dynamic Clifford `.ql` circuit using the bit-packed Aaronson–Gottesman CHP
 * stabilizer tableau simulator, scaling cleanly to 1,000+ qubits.
 *
 * @param source Valid Clifford `.ql` source text.
 * @param options Optional shot count, seed, parameter bindings, and CLI binary path.
 * @return Parsed `StabilizerReport`.
 */
export function runStabilizer(
  source: string,
  options?: RunOptions & { readonly bind?: readonly number[] },
): StabilizerReport {
  const shots = options?.shots ?? DEFAULT_SHOTS;
  const seed = options?.seed ?? DEFAULT_SEED;
  const args = ["stabilizer", "--code", source, "--shots", String(shots), "--seed", String(seed)];
  if (options?.bind && options.bind.length > 0) {
    args.push("--bind", options.bind.map((v) => String(v)).join(","));
  }
  return invokeQlangJson<StabilizerReport>(args, options?.binaryPath);
}

/** Readout summary returned by `runMps`. */
export interface MpsReadoutSummary {
  readonly name: string;
  readonly numQubits: number;
  readonly mostLikelyBitstring: string;
  readonly mostLikelyProbability: number;
  readonly counts: Readonly<Record<string, number>>;
}

/** Options controlling Matrix Product State (MPS) tensor-network simulation. */
export interface MpsOptions extends RunOptions {
  readonly maxBond?: number;
  readonly cutoff?: number;
  readonly bind?: readonly number[];
}

/** Tensor-network simulation report returned by `runMps` (50-100+ non-Clifford qubits). */
export interface MpsReport {
  readonly backend: "mps_tensor_network";
  readonly numQubits: number;
  readonly maxBondConfig: number;
  readonly maxBondReached: number;
  readonly truncationCount: number;
  readonly fidelityLowerBound: number;
  readonly maxEntanglementEntropy: number;
  readonly zExpectations: readonly number[];
  readonly gateCount: number;
  readonly depth: number;
  readonly shots: number;
  readonly seed: number;
  readonly isDynamic: boolean;
  readonly readouts: readonly MpsReadoutSummary[];
  readonly warnings: readonly string[];
}

/**
 * Executes a non-Clifford (or dynamic) `.ql` circuit using the mixed-canonical Matrix Product State
 * (MPS) tensor-network simulator, scaling to 50-100+ low-entanglement qubits with a tracked SVD
 * fidelity lower bound and exact bipartite von Neumann entanglement entropy.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional `maxBond`, `cutoff`, `bind`, `shots`, `seed`, and CLI binary path.
 * @return Parsed `MpsReport`.
 */
export function runMps(source: string, options?: MpsOptions): MpsReport {
  const shots = options?.shots ?? DEFAULT_SHOTS;
  const seed = options?.seed ?? DEFAULT_SEED;
  const args = ["mps", "--code", source, "--shots", String(shots), "--seed", String(seed)];
  if (options?.maxBond !== undefined) {
    args.push("--max-bond", String(options.maxBond));
  }
  if (options?.cutoff !== undefined) {
    args.push("--cutoff", String(options.cutoff));
  }
  if (options?.bind && options.bind.length > 0) {
    args.push("--bind", options.bind.map((v) => String(v)).join(","));
  }
  return invokeQlangJson<MpsReport>(args, options?.binaryPath);
}

/**
 * Symbolically verifies optimizer equivalence using CHP stabilizer RREF (Clifford circuits) or
 * PyZX-style ZX-calculus miter reduction (non-Clifford circuits at 50–200+ qubits).
 *
 * @param source Valid `.ql` source text.
 * @param binaryPath Optional override path to the native `qlang` executable.
 * @return Parsed `SymbolicVerificationReport`.
 */
export function verifySymbolic(source: string, binaryPath?: string): SymbolicVerificationReport {
  return invokeQlangJson<SymbolicVerificationReport>(
    ["verify-symbolic", "--code", source],
    binaryPath,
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

export {
  Hypergraph,
  type HypergraphInspection,
  type IqpConnectivityFamily,
  type IqpExpectationOptions,
  type IqpExpectationOutcome,
  type IqpGradientVarianceOptions,
  type IqpGradientVarianceOutcome,
  type IqpInitName,
  type IqpMmdOptions,
  type IqpMmdOutcome,
} from "./iqp.ts";

export {
  getActiveBackend,
  getWasmRuntime,
  initWasm,
  initWasmSync,
  setBackend,
  type ActiveBackendKind,
  type QlangBackend,
} from "./runtime.ts";

export {
  encodeFramedArgs,
  QlangWasmRuntime,
  type QlangWasmExports,
  type WasmSource,
} from "./wasm.ts";

export {
  buildBraketTaskPayload,
  buildIbmRuntimePayload,
  buildIonqJobPayload,
  submitIonqJob,
  type BraketTaskOptions,
  type BraketTaskPayload,
  type IbmRuntimeOptions,
  type IbmRuntimePayload,
  type IonqFetchLike,
  type IonqFetchResponseLike,
  type IonqJobOptions,
  type IonqJobPayload,
  type IonqSubmitOptions,
} from "./providers.ts";

export {
  analyzeParentHamiltonian,
  analyzeSptPhase,
  inspectTiMps,
  runTwoSiteDmrg,
  type BlockRankEntry,
  type ComplexEigenvalue,
  type DistanceCorrelatorSample,
  type DmrgModelName,
  type DmrgOptions,
  type DmrgOutcome,
  type InjectivityOutcome,
  type ManyBodyInspectOutcome,
  type ParentHamiltonianOutcome,
  type SptPhaseOutcome,
  type TiMpsModelName,
  type TransferMatrixOutcome,
} from "./manybody.ts";
