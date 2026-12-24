/**
 * High-level TypeScript dot-operator API for General Quantum Information Theory.
 *
 * Exposes `DensityMatrix` and `QuantumChannel` objects backed by the native Rust
 * `qlang qit` linear-algebra core: Choi–Jamiołkowski operators, minimal
 * Stinespring dilations, complementary channels, CPTP/entanglement-breaking
 * verification, trace distance, Uhlmann–Jozsa fidelity, von Neumann entropy,
 * Peres–Horodecki PPT criterion, negativity, Wootters concurrence, CHSH Bell
 * nonlocality, and Unambiguous State Discrimination POVMs.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:child_process, node:fs, node:path, node:url
 */

import { execFileSync } from "node:child_process";
import { existsSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";

/**
 * Serialized complex matrix payload `[re, im]` in row-major order.
 */
export interface ComplexMatrix {
  readonly rows: number;
  readonly cols: number;
  readonly entries: readonly (readonly [number, number])[];
}

/**
 * Full structural characterization of a quantum channel via Choi and Stinespring theorems.
 */
export interface ChannelRepresentation {
  readonly kind: string;
  readonly inputDim: number;
  readonly outputDim: number;
  readonly krausRank: number;
  readonly envDim: number;
  readonly isCompletelyPositive: boolean;
  readonly isTracePreserving: boolean;
  readonly isCptp: boolean;
  readonly isEntanglementBreaking: boolean | null;
  readonly isValidIsometry: boolean;
  readonly choi: ComplexMatrix;
  readonly stinespringIsometry: ComplexMatrix;
  readonly krausOperators: readonly ComplexMatrix[];
}

/**
 * Result of evolving a `DensityMatrix` through a `QuantumChannel` and its Stinespring dilation.
 */
export interface ChannelApplication {
  readonly output: ComplexMatrix;
  readonly complementary: ComplexMatrix;
  readonly outputPurity: number;
  readonly outputEntropy: number;
  readonly stinespringMatchesKraus: boolean;
}

/**
 * Entanglement, entropy, and nonlocality metrics for a `DensityMatrix`.
 */
export interface StateAnalysis {
  readonly dim: number;
  readonly purity: number;
  readonly vonNeumannEntropy: number;
  readonly isPpt: boolean | null;
  readonly negativity: number | null;
  readonly concurrence: number | null;
  readonly mutualInformation: number | null;
  readonly coherentInformation: number | null;
  readonly chshWinProbability: number | null;
  readonly matrix: ComplexMatrix;
}

/**
 * Pairwise distinguishability and overlap metrics between two density matrices.
 */
export interface StateComparison {
  readonly traceDistance: number;
  readonly fidelity: number;
  readonly fidelitySquared: number;
}

/**
 * Unambiguous State Discrimination (USD) POVM outcome probabilities on |0> and |+>.
 */
export interface UsdResult {
  readonly onZero: readonly [number, number, number];
  readonly onPlus: readonly [number, number, number];
}

/**
 * Immutable handle for a canonical quantum state supporting dot-operator QIT queries.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class DensityMatrix {
  private readonly stateId: string;
  private readonly param?: number;

  /**
   * Private constructor enforcing creation via validated static factory methods.
   *
   * @param stateId Canonical state name understood by `qlang qit`.
   * @param param Optional scalar parameter (e.g., Werner visibility).
   */
  private constructor(stateId: string, param?: number) {
    this.stateId = stateId;
    this.param = param;
  }

  /**
   * Creates the computational zero state $|0\rangle\langle 0|$.
   *
   * @return Pure single-qubit `DensityMatrix`.
   */
  public static basis0(): DensityMatrix {
    return new DensityMatrix("basis0");
  }

  /**
   * Creates the excited computational state $|1\rangle\langle 1|$.
   *
   * @return Pure single-qubit `DensityMatrix`.
   */
  public static basis1(): DensityMatrix {
    return new DensityMatrix("basis1");
  }

  /**
   * Creates the $|+\rangle\langle +|$ Hadamard eigenstate.
   *
   * @return Pure single-qubit `DensityMatrix`.
   */
  public static plus(): DensityMatrix {
    return new DensityMatrix("plus");
  }

  /**
   * Creates the single-qubit maximally mixed state $I_2 / 2$.
   *
   * @return Maximally mixed `DensityMatrix`.
   */
  public static maximallyMixed(): DensityMatrix {
    return new DensityMatrix("maximally_mixed");
  }

  /**
   * Creates the 2-qubit maximally entangled Bell state $|\Phi^+\rangle\langle\Phi^+|$.
   *
   * @return Two-qubit Bell `DensityMatrix`.
   */
  public static bellPhiPlus(): DensityMatrix {
    return new DensityMatrix("bell_phi_plus");
  }

  /**
   * Creates the 2-qubit singlet Bell state $|\Psi^-\rangle\langle\Psi^-|$.
   *
   * @return Two-qubit singlet `DensityMatrix`.
   */
  public static bellPsiMinus(): DensityMatrix {
    return new DensityMatrix("bell_psi_minus");
  }

  /**
   * Creates the 2-qubit Werner state $W(p) = p|\Psi^-\rangle\langle\Psi^-| + (1-p)I_4/4$.
   *
   * @param visibility Mixing weight $p \in [0, 1]$ (entangled iff $p > 1/3$).
   * @return Two-qubit Werner `DensityMatrix`.
   */
  public static werner(visibility: number): DensityMatrix {
    return new DensityMatrix("werner", visibility);
  }

  /**
   * Returns the internal canonical state identifier for channel bridge calls.
   *
   * @return Canonical state name.
   */
  public getStateId(): string {
    return this.stateId;
  }

  /**
   * Returns the optional scalar parameter of this state.
   *
   * @return Scalar parameter or `undefined`.
   */
  public getParam(): number | undefined {
    return this.param;
  }

  /**
   * Computes full purity, von Neumann entropy, PPT, negativity, concurrence, and CHSH metrics.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `StateAnalysis` record.
   */
  public analyze(binaryPath?: string): StateAnalysis {
    const args = ["qit", "analyze-state", "--state", this.stateId];
    if (this.param !== undefined) {
      args.push("--param", String(this.param));
    }
    return runQitJson<StateAnalysis>(args, binaryPath);
  }

  /**
   * Computes trace distance $D(\rho, \sigma)$ and Uhlmann–Jozsa fidelity $F(\rho, \sigma)$ against `other`.
   *
   * @param other Comparison `DensityMatrix` $\sigma$.
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `StateComparison` record.
   */
  public compareTo(other: DensityMatrix, binaryPath?: string): StateComparison {
    const args = ["qit", "compare", "--state-a", this.stateId, "--state-b", other.stateId];
    if (this.param !== undefined) {
      args.push("--param-a", String(this.param));
    }
    if (other.param !== undefined) {
      args.push("--param-b", String(other.param));
    }
    return runQitJson<StateComparison>(args, binaryPath);
  }

  /**
   * Evaluates the Peres–Horodecki Positive Partial Transpose (PPT) separability criterion.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `true` if PPT (separable for 2-qubit states), `false` if entangled.
   */
  public isPpt(binaryPath?: string): boolean {
    const flag = this.analyze(binaryPath).isPpt;
    if (flag === null) {
      throw new Error("PPT check requires a bipartite 2-qubit state");
    }
    return flag;
  }

  /**
   * Computes exact Wootters concurrence $C(\rho) \in [0, 1]$ for a 2-qubit state.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return Concurrence scalar.
   */
  public concurrence(binaryPath?: string): number {
    const value = this.analyze(binaryPath).concurrence;
    if (value === null) {
      throw new Error("Concurrence requires a 2-qubit state");
    }
    return value;
  }

  /**
   * Computes the optimal CHSH nonlocal game winning probability for a 2-qubit state.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return Winning probability (Tsirelson bound $\approx 0.8536$ vs local bound $0.75$).
   */
  public chshWinProbability(binaryPath?: string): number {
    const value = this.analyze(binaryPath).chshWinProbability;
    if (value === null) {
      throw new Error("CHSH game evaluation requires a 2-qubit state");
    }
    return value;
  }

  /**
   * Computes trace distance $D(\rho, \sigma) = \frac{1}{2}\operatorname{Tr}|\rho - \sigma|$.
   *
   * @param other Comparison `DensityMatrix`.
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return Trace distance in `[0, 1]`.
   */
  public traceDistance(other: DensityMatrix, binaryPath?: string): number {
    return this.compareTo(other, binaryPath).traceDistance;
  }

  /**
   * Computes Uhlmann–Jozsa root fidelity $F(\rho, \sigma) = \operatorname{Tr}\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}}$.
   *
   * @param other Comparison `DensityMatrix`.
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return Fidelity in `[0, 1]`.
   */
  public fidelity(other: DensityMatrix, binaryPath?: string): number {
    return this.compareTo(other, binaryPath).fidelity;
  }
}

/**
 * Immutable CPTP quantum channel handle supporting Choi, Stinespring, and Kraus dot-operator queries.
 *
 * @author Ramiro Labs / q-lang contributors
 */
export class QuantumChannel {
  private readonly kind: string;
  private readonly param: number;

  /**
   * Private constructor enforcing creation via validated channel factories.
   *
   * @param kind Canonical channel name understood by `qlang qit`.
   * @param param Scalar noise parameter in `[0, 1]`.
   */
  private constructor(kind: string, param: number) {
    this.kind = kind;
    this.param = param;
  }

  /**
   * Creates the single-qubit depolarizing channel $\mathcal{D}_p$.
   *
   * @param probability Depolarizing probability $p \in [0, 1]$ (entanglement-breaking iff $p \ge 2/3$).
   * @return Immutable `QuantumChannel`.
   */
  public static depolarizing(probability: number): QuantumChannel {
    return new QuantumChannel("depolarizing", probability);
  }

  /**
   * Creates the single-qubit amplitude damping channel with decay rate $\gamma \in [0, 1]$.
   *
   * @param gamma Energy relaxation probability $\gamma \in [0, 1]$.
   * @return Immutable `QuantumChannel`.
   */
  public static amplitudeDamping(gamma: number): QuantumChannel {
    return new QuantumChannel("amplitude_damping", gamma);
  }

  /**
   * Creates the single-qubit phase damping channel with dephasing parameter $\lambda \in [0, 1]$.
   *
   * @param lambda Dephasing parameter $\lambda \in [0, 1]$.
   * @return Immutable `QuantumChannel`.
   */
  public static phaseDamping(lambda: number): QuantumChannel {
    return new QuantumChannel("phase_damping", lambda);
  }

  /**
   * Creates the single-qubit bit-flip channel $\mathcal{E}_p(\rho) = (1-p)\rho + p X\rho X$.
   *
   * @param probability Flip probability $p \in [0, 1]$.
   * @return Immutable `QuantumChannel`.
   */
  public static bitFlip(probability: number): QuantumChannel {
    return new QuantumChannel("bit_flip", probability);
  }

  /**
   * Creates the completely dephasing channel $\Delta(\rho) = \sum_i |i\rangle\langle i|\rho|i\rangle\langle i|$.
   *
   * @return Immutable `QuantumChannel`.
   */
  public static completelyDephasing(): QuantumChannel {
    return new QuantumChannel("completely_dephasing", 1.0);
  }

  /**
   * Returns the full Choi, Stinespring, Kraus, and CPTP characterization of this channel.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `ChannelRepresentation` object.
   */
  public inspect(binaryPath?: string): ChannelRepresentation {
    return runQitJson<ChannelRepresentation>(
      ["qit", "channel", "--kind", this.kind, "--param", String(this.param)],
      binaryPath,
    );
  }

  /**
   * Computes the Choi–Jamiołkowski matrix $J(\Lambda) = \sum_{i,j} |i\rangle\langle j| \otimes \Lambda(|i\rangle\langle j|)$.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return Choi `ComplexMatrix`.
   */
  public choi(binaryPath?: string): ComplexMatrix {
    return this.inspect(binaryPath).choi;
  }

  /**
   * Computes the minimal Stinespring dilation isometry $V : \mathcal{H}_I \to \mathcal{H}_O \otimes \mathcal{H}_E$.
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return Object containing `isometry`, `envDim`, and `isValidIsometry`.
   */
  public stinespring(binaryPath?: string): {
    readonly isometry: ComplexMatrix;
    readonly envDim: number;
    readonly isValidIsometry: boolean;
  } {
    const rep = this.inspect(binaryPath);
    return {
      isometry: rep.stinespringIsometry,
      envDim: rep.envDim,
      isValidIsometry: rep.isValidIsometry,
    };
  }

  /**
   * Checks whether this channel is entanglement-breaking (Horodecki PPT test on its Choi matrix).
   *
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `true` iff entanglement-breaking.
   */
  public isEntanglementBreaking(binaryPath?: string): boolean {
    const flag = this.inspect(binaryPath).isEntanglementBreaking;
    if (flag === null) {
      throw new Error("Exact entanglement-breaking check is only available for qubit channels");
    }
    return flag;
  }

  /**
   * Applies this channel to `state` via both Kraus operators and Stinespring dilation,
   * returning the output state, complementary environment state, and equivalence check.
   *
   * @param state Input `DensityMatrix`.
   * @param binaryPath Optional override path to the `qlang` executable.
   * @return `ChannelApplication` result.
   */
  public apply(state: DensityMatrix, binaryPath?: string): ChannelApplication {
    const args = [
      "qit",
      "apply",
      "--kind",
      this.kind,
      "--param",
      String(this.param),
      "--state",
      state.getStateId(),
    ];
    if (state.getParam() !== undefined) {
      args.push("--state-param", String(state.getParam()));
    }
    return runQitJson<ChannelApplication>(args, binaryPath);
  }
}

/**
 * Evaluates the optimal Unambiguous State Discrimination (USD) POVM distinguishing $|0\rangle$ vs $|+\rangle$.
 *
 * @param binaryPath Optional override path to the `qlang` executable.
 * @return Outcome probability triples `[p(0), p(+), p(?)]` for both inputs.
 */
export function unambiguousStateDiscrimination(binaryPath?: string): UsdResult {
  return runQitJson<UsdResult>(["qit", "usd"], binaryPath);
}

/**
 * Executes a `qlang qit` command and parses its JSON output.
 *
 * @param args CLI arguments passed to `qlang`.
 * @param explicitPath Optional executable override path.
 * @return Parsed JSON payload of type `T`.
 * @throws Error if the executable is missing or returns non-zero status.
 */
function runQitJson<T>(args: readonly string[], explicitPath?: string): T {
  const binary = resolveQitBinary(explicitPath);
  const stdout = execFileSync(binary, [...args], { encoding: "utf8" });
  return JSON.parse(stdout) as T;
}

/**
 * Resolves the compiled native `qlang` binary path.
 *
 * @param explicitPath Optional caller override path.
 * @return Resolved path string.
 * @throws Error if no binary exists.
 */
function resolveQitBinary(explicitPath?: string): string {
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
