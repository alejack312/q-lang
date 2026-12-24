/**
 * High-level browser-safe TypeScript dot-operator API for IQP circuits, graph/hypergraph
 * connectivity families (`productState`, `lattice2d`, `erdosRenyi`, `complete`, `boundedDegree`,
 * `dense`, `community`, `symmetric`), parameter initialization schemes (`I1`–`I3`),
 * classical den Nest Pauli-Z expectations, and locked Gaussian MMD² barren-plateau diagnostics.
 *
 * Runs directly in browsers via `q_lang.wasm` (and in Node.js) with zero `node:*` imports.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends ./runtime.ts
 */

import { invokeQlangJson } from "./runtime.ts";

/**
 * Supported IQP connectivity family identifiers.
 */
export type IqpConnectivityFamily =
  | "product_state"
  | "lattice2d"
  | "erdos_renyi"
  | "complete"
  | "bounded_degree"
  | "dense"
  | "community"
  | "symmetric";

/**
 * Supported parameter initialization scheme names.
 */
export type IqpInitName = "uniform" | "small_angle" | "zeros" | "constant";

/**
 * Structural inspection summary of an IQP generator hypergraph.
 */
export interface HypergraphInspection {
  readonly family: string;
  readonly numQubits: number;
  readonly numGenerators: number;
  readonly averageQubitDegree: number;
  readonly maxGeneratorWeight: number;
  readonly generators: readonly (readonly number[])[];
  readonly openQasm3: string | null;
}

/**
 * Options for classical den Nest Pauli-Z expectation $\langle Z_a \rangle_{q_\theta}$.
 */
export interface IqpExpectationOptions {
  readonly init?: IqpInitName;
  readonly std?: number;
  readonly constant?: number;
  readonly zWord?: readonly number[];
  readonly samples?: number;
  readonly exact?: boolean;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Result of classical den Nest (and optional exact) Pauli-Z expectation estimation.
 */
export interface IqpExpectationOutcome {
  readonly family: string;
  readonly initScheme: string;
  readonly numQubits: number;
  readonly numGenerators: number;
  readonly mcValue: number;
  readonly mcStdError: number;
  readonly activeGenerators: number;
  readonly exactValue: number | null;
}

/**
 * Options for locked Gaussian squared MMD estimation $\mathrm{MMD}^2_\sigma(p, q_\theta; G)$.
 */
export interface IqpMmdOptions {
  readonly init?: IqpInitName;
  readonly std?: number;
  readonly constant?: number;
  readonly sigma?: number;
  readonly aSamples?: number;
  readonly zSamples?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/**
 * Result of locked Gaussian squared MMD estimation.
 */
export interface IqpMmdOutcome {
  readonly family: string;
  readonly initScheme: string;
  readonly numQubits: number;
  readonly numGenerators: number;
  readonly sigma: number;
  readonly tau: number;
  readonly pSigma: number;
  readonly mmdSquared: number;
  readonly numASamples: number;
  readonly numZSamples: number;
}

/**
 * Options for barren-plateau gradient variance $\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]$.
 */
export interface IqpGradientVarianceOptions extends IqpMmdOptions {
  readonly paramIndex?: number;
  readonly trials?: number;
}

/**
 * Result of barren-plateau gradient variance diagnostics.
 */
export interface IqpGradientVarianceOutcome {
  readonly family: string;
  readonly initScheme: string;
  readonly numQubits: number;
  readonly numGenerators: number;
  readonly paramIndex: number;
  readonly sigma: number;
  readonly tau: number;
  readonly numTrials: number;
  readonly meanGradient: number;
  readonly gradientVariance: number;
  readonly gradientStd: number;
  readonly meanMmdSquared: number;
  readonly activeObservableFraction: number;
}

/**
 * Immutable IQP connectivity hypergraph handle exposing dot-operator inspection,
 * den Nest expectation, locked Gaussian MMD², and barren-plateau gradient variance queries.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class Hypergraph {
  private readonly family: IqpConnectivityFamily;
  private readonly numQubits: number;
  private readonly extraFlags: readonly string[];

  /**
   * Private constructor enforcing creation via validated connectivity factories.
   *
   * @param family Connectivity family identifier.
   * @param numQubits Total qubit count $n$.
   * @param extraFlags Additional serialized family flags.
   */
  private constructor(
    family: IqpConnectivityFamily,
    numQubits: number,
    extraFlags: readonly string[],
  ) {
    this.family = family;
    this.numQubits = numQubits;
    this.extraFlags = [...extraFlags];
  }

  /**
   * SMART Family 1: Product-state baseline ($G = I_n$, $m = n$ weight-1 generators).
   *
   * @param numQubits Qubit count $n \ge 1$.
   * @return Immutable `Hypergraph`.
   */
  public static productState(numQubits: number): Hypergraph {
    if (!Number.isInteger(numQubits) || numQubits < 1) {
      throw new Error(`Hypergraph.productState requires integer n >= 1, got ${numQubits}`);
    }
    return new Hypergraph("product_state", numQubits, []);
  }

  /**
   * SMART Family 2: Strict open-boundary 2D $L \times L$ ZZ square lattice ($n = L^2 \ge 4$).
   *
   * @param numQubits Perfect-square qubit count $n = L^2$ (e.g., 4, 9, 16, 25).
   * @return Immutable `Hypergraph`.
   */
  public static lattice2d(numQubits: number): Hypergraph {
    const side = Math.round(Math.sqrt(numQubits));
    if (!Number.isInteger(numQubits) || side < 2 || side * side !== numQubits) {
      throw new Error(
        `Hypergraph.lattice2d requires a perfect square n >= 4 (e.g., 4, 9, 16), got ${numQubits}`,
      );
    }
    return new Hypergraph("lattice2d", numQubits, []);
  }

  /**
   * SMART Family 3: Sparse Erdős–Rényi pairwise graph calibrated to bounded expected degree $c$.
   *
   * @param numQubits Qubit count $n \ge 2$.
   * @param avgDegree Target expected degree constant $c \ge 0$ ($p = \min(1, c/n)$).
   * @param seed Optional deterministic RNG seed.
   * @return Immutable `Hypergraph`.
   */
  public static erdosRenyi(
    numQubits: number,
    avgDegree: number,
    seed?: number | bigint,
  ): Hypergraph {
    if (!Number.isInteger(numQubits) || numQubits < 2) {
      throw new Error(`Hypergraph.erdosRenyi requires integer n >= 2, got ${numQubits}`);
    }
    if (!Number.isFinite(avgDegree) || avgDegree < 0) {
      throw new Error(`Hypergraph.erdosRenyi requires finite avgDegree >= 0, got ${avgDegree}`);
    }
    const flags = ["--avg-degree", String(avgDegree)];
    if (seed !== undefined) {
      flags.push("--seed", String(seed));
    }
    return new Hypergraph("erdos_renyi", numQubits, flags);
  }

  /**
   * SMART Family 4: All-to-all complete graph pairwise hypergraph ($m = \binom{n}{2}$).
   *
   * @param numQubits Qubit count $n \ge 2$.
   * @return Immutable `Hypergraph`.
   */
  public static complete(numQubits: number): Hypergraph {
    if (!Number.isInteger(numQubits) || numQubits < 2) {
      throw new Error(`Hypergraph.complete requires integer n >= 2, got ${numQubits}`);
    }
    return new Hypergraph("complete", numQubits, []);
  }

  /**
   * Legacy Family: Bounded-degree $k$-local hypergraph.
   *
   * @param numQubits Qubit count $n$.
   * @param numGenerators Target generator count $m$.
   * @param maxWeight Maximum Hamming weight per row.
   * @param maxDegree Maximum generators touching any qubit.
   * @param seed Optional RNG seed.
   * @return Immutable `Hypergraph`.
   */
  public static boundedDegree(
    numQubits: number,
    numGenerators: number,
    maxWeight: number,
    maxDegree: number,
    seed?: number | bigint,
  ): Hypergraph {
    const flags = [
      "--m",
      String(numGenerators),
      "--max-weight",
      String(maxWeight),
      "--max-degree",
      String(maxDegree),
    ];
    if (seed !== undefined) {
      flags.push("--seed", String(seed));
    }
    return new Hypergraph("bounded_degree", numQubits, flags);
  }

  /**
   * Legacy Family: Dense Bernoulli hypergraph with expected row weight.
   *
   * @param numQubits Qubit count $n$.
   * @param numGenerators Generator count $m$.
   * @param expectedWeight Expected Hamming weight per row.
   * @param seed Optional RNG seed.
   * @return Immutable `Hypergraph`.
   */
  public static dense(
    numQubits: number,
    numGenerators: number,
    expectedWeight: number,
    seed?: number | bigint,
  ): Hypergraph {
    const flags = ["--m", String(numGenerators), "--expected-weight", String(expectedWeight)];
    if (seed !== undefined) {
      flags.push("--seed", String(seed));
    }
    return new Hypergraph("dense", numQubits, flags);
  }

  /**
   * Legacy Family: Block-structured community hypergraph.
   *
   * @param numQubits Qubit count $n$.
   * @param numGenerators Generator count $m$.
   * @param numBlocks Number of blocks.
   * @param pIntra Intra-block inclusion probability in `[0, 1]`.
   * @param pInter Inter-block inclusion probability in `[0, 1]`.
   * @param seed Optional RNG seed.
   * @return Immutable `Hypergraph`.
   */
  public static community(
    numQubits: number,
    numGenerators: number,
    numBlocks: number,
    pIntra: number,
    pInter: number,
    seed?: number | bigint,
  ): Hypergraph {
    const flags = [
      "--m",
      String(numGenerators),
      "--blocks",
      String(numBlocks),
      "--p-intra",
      String(pIntra),
      "--p-inter",
      String(pInter),
    ];
    if (seed !== undefined) {
      flags.push("--seed", String(seed));
    }
    return new Hypergraph("community", numQubits, flags);
  }

  /**
   * Legacy Family: Global bitflip-symmetric hypergraph (`"even"` or `"odd"` row parity).
   *
   * @param numQubits Qubit count $n \ge 2$.
   * @param numGenerators Generator count $m$.
   * @param parity `"even"` or `"odd"`.
   * @param seed Optional RNG seed.
   * @return Immutable `Hypergraph`.
   */
  public static symmetric(
    numQubits: number,
    numGenerators: number,
    parity: "even" | "odd",
    seed?: number | bigint,
  ): Hypergraph {
    const flags = ["--m", String(numGenerators), "--parity", parity];
    if (seed !== undefined) {
      flags.push("--seed", String(seed));
    }
    return new Hypergraph("symmetric", numQubits, flags);
  }

  /**
   * Inspects the generator matrix, degree statistics, and optional elementary OpenQASM 3.0 circuit.
   *
   * @param options Optional `includeQasm` flag and native binary override.
   * @return `HypergraphInspection`.
   */
  public inspect(options?: {
    readonly includeQasm?: boolean;
    readonly binaryPath?: string;
  }): HypergraphInspection {
    const args = this.baseArgs("inspect");
    if (options?.includeQasm) {
      args.push("--qasm");
    }
    return invokeQlangJson<HypergraphInspection>(args, options?.binaryPath);
  }

  /**
   * Evaluates classical den Nest Pauli-Z expectation $\langle Z_a \rangle_{q_\theta}$ (works for arbitrary $n$).
   *
   * @param options Initialization scheme, Z-word indices, sample count, and optional exact check.
   * @return `IqpExpectationOutcome`.
   */
  public expectation(options?: IqpExpectationOptions): IqpExpectationOutcome {
    const args = this.baseArgs("expectation");
    appendInitFlags(args, options);
    if (options?.zWord !== undefined) {
      args.push("--z-word", options.zWord.join(","));
    }
    if (options?.samples !== undefined) {
      args.push("--samples", String(options.samples));
    }
    if (options?.exact) {
      args.push("--exact");
    }
    return invokeQlangJson<IqpExpectationOutcome>(args, options?.binaryPath);
  }

  /**
   * Estimates the locked Gaussian squared MMD loss $\mathrm{MMD}^2_\sigma(p, q_\theta; G)$.
   *
   * @param options Initialization scheme, Gaussian bandwidth `sigma`, and sample counts.
   * @return `IqpMmdOutcome`.
   */
  public mmdSquared(options?: IqpMmdOptions): IqpMmdOutcome {
    const args = this.baseArgs("mmd");
    appendInitFlags(args, options);
    if (options?.sigma !== undefined) {
      args.push("--sigma", String(options.sigma));
    }
    if (options?.aSamples !== undefined) {
      args.push("--a-samples", String(options.aSamples));
    }
    if (options?.zSamples !== undefined) {
      args.push("--z-samples", String(options.zSamples));
    }
    return invokeQlangJson<IqpMmdOutcome>(args, options?.binaryPath);
  }

  /**
   * Estimates barren-plateau gradient variance $\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]$
   * across `trials` independent draws from the chosen initialization scheme.
   *
   * @param options Initialization scheme, bandwidth `sigma`, `paramIndex`, `trials`, and sample counts.
   * @return `IqpGradientVarianceOutcome`.
   */
  public gradientVariance(options?: IqpGradientVarianceOptions): IqpGradientVarianceOutcome {
    const args = this.baseArgs("grad-variance");
    appendInitFlags(args, options);
    if (options?.sigma !== undefined) {
      args.push("--sigma", String(options.sigma));
    }
    if (options?.paramIndex !== undefined) {
      args.push("--param-index", String(options.paramIndex));
    }
    if (options?.trials !== undefined) {
      args.push("--trials", String(options.trials));
    }
    if (options?.aSamples !== undefined) {
      args.push("--a-samples", String(options.aSamples));
    }
    if (options?.zSamples !== undefined) {
      args.push("--z-samples", String(options.zSamples));
    }
    return invokeQlangJson<IqpGradientVarianceOutcome>(args, options?.binaryPath);
  }

  /**
   * Constructs the base `["iqp", subcommand, "--family", ..., "--n", ...]` argument vector.
   *
   * @param subcommand IQP subcommand name.
   * @return Mutable string array of flags.
   */
  private baseArgs(subcommand: string): string[] {
    return [
      "iqp",
      subcommand,
      "--family",
      this.family,
      "--n",
      String(this.numQubits),
      ...this.extraFlags,
    ];
  }
}

/**
 * Appends initialization and RNG seed flags onto an `iqp` command vector.
 *
 * @param args Target mutable CLI flag vector.
 * @param options Optional init/seed parameters.
 */
function appendInitFlags(
  args: string[],
  options?: {
    readonly init?: IqpInitName;
    readonly std?: number;
    readonly constant?: number;
    readonly seed?: number | bigint;
  },
): void {
  if (options?.init !== undefined) {
    args.push("--init", options.init);
  }
  if (options?.std !== undefined) {
    args.push("--std", String(options.std));
  }
  if (options?.constant !== undefined) {
    args.push("--const", String(options.constant));
  }
  if (options?.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
}
