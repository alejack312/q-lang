/**
 * TypeScript SDK bindings for `q-lang`'s 1D Many-Body MPS Theory & Two-Site DMRG subsystem.
 *
 * Exposes the complete 4EU+ Project 6 (*Matrix Product States & Parent Hamiltonians*) framework:
 * - Transfer matrix $\mathbb{E} = \sum_s A^s \otimes \bar{A}^s$ eigenvalues & correlation length $\xi$
 * - Condition C1 injectivity verification (AKLT vs. GHZ)
 * - Canonical frustration-free parent Hamiltonian construction $h_j = \Pi_{S_L^\perp}$
 * - SPT phase classification via $H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1))$, string order, and Schmidt degeneracy
 * - General-$d$ two-site variational DMRG (TFIM, Heisenberg XXZ, spin-1 AKLT)
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends ./runtime.ts
 */

import { invokeQlangJson } from "./runtime.ts";

/** Built-in translation-invariant MPS models. */
export type TiMpsModelName = "aklt" | "ghz" | "cluster" | "product";

/** Built-in 1D MPO Hamiltonian models for two-site DMRG. */
export type DmrgModelName = "tfim" | "heisenberg" | "aklt";

/** Complex eigenvalue entry from the transfer matrix spectrum. */
export interface ComplexEigenvalue {
  readonly re: number;
  readonly im: number;
  readonly abs: number;
}

/** Transfer matrix spectrum and correlation-length report. */
export interface TransferMatrixOutcome {
  readonly eigenvalues: readonly ComplexEigenvalue[];
  readonly dominantModulus: number;
  readonly secondModulus: number;
  readonly spectralGap: number;
  readonly hasUniqueDominant: boolean;
  readonly correlationLength: number | null;
}

/** Condition C1 injectivity rank progression entry. */
export interface BlockRankEntry {
  readonly blockLength: number;
  readonly rank: number;
}

/** Condition C1 injectivity analysis report. */
export interface InjectivityOutcome {
  readonly isInjective: boolean;
  readonly injectivityLength: number | null;
  readonly targetRank: number;
  readonly rankByBlockLength: readonly BlockRankEntry[];
}

/** Combined TI-MPS transfer matrix + Condition C1 injectivity inspection report. */
export interface ManyBodyInspectOutcome {
  readonly model: string;
  readonly physicalDim: number;
  readonly bondDim: number;
  readonly transferMatrix: TransferMatrixOutcome;
  readonly injectivity: InjectivityOutcome;
}

/** Canonical parent Hamiltonian verification report. */
export interface ParentHamiltonianOutcome {
  readonly model: string;
  readonly blockLength: number;
  readonly numSites: number;
  readonly localHilbertDim: number;
  readonly supportDim: number;
  readonly kernelProjectorRank: number;
  readonly isHermitian: boolean;
  readonly isProjector: boolean;
  readonly isFrustrationFree: boolean;
  readonly periodicGroundEnergy: number;
  readonly periodicGroundDegeneracy: number;
  readonly periodicSpectralGap: number;
  readonly openGroundEnergy: number;
  readonly openGroundDegeneracy: number;
}

/** Distance-indexed correlator sample. */
export interface DistanceCorrelatorSample {
  readonly r: number;
  readonly value: number;
}

/** SPT phase & $H^2(G, U(1))$ cocycle diagnostics report. */
export interface SptPhaseOutcome {
  readonly model: string;
  readonly symmetryGroup: string;
  readonly symmetryVerified: boolean;
  readonly maxGaugeResidual: number;
  readonly cocycleInvariant: number;
  readonly cohomologyClass: number;
  readonly isNontrivialSpt: boolean;
  readonly localCorrelator: readonly DistanceCorrelatorSample[];
  readonly stringOrder: readonly DistanceCorrelatorSample[];
  readonly entanglementSpectrum: readonly number[];
  readonly entanglementEntropy: number;
  readonly isEntanglementSpectrumDegenerate: boolean;
}

/** Options for two-site variational DMRG. */
export interface DmrgOptions {
  readonly sites?: number;
  readonly maxBond?: number;
  readonly sweeps?: number;
  readonly j?: number;
  readonly h?: number;
  readonly jz?: number;
  readonly cutoff?: number;
  readonly seed?: number | bigint;
  readonly binaryPath?: string;
}

/** Two-site variational DMRG ground-state report. */
export interface DmrgOutcome {
  readonly model: string;
  readonly numSites: number;
  readonly localDim: number;
  readonly mpoBondDim: number;
  readonly maxBond: number;
  readonly numSweeps: number;
  readonly groundEnergy: number;
  readonly energyPerSite: number;
  readonly sweepEnergies: readonly number[];
  readonly maxEntanglementEntropy: number;
  readonly midCutSchmidtValues: readonly number[];
  readonly maxTruncationError: number;
  readonly isEntanglementSpectrumDegenerate: boolean;
}

/**
 * Inspects a built-in translation-invariant MPS (`aklt`, `ghz`, `cluster`, `product`):
 * computes its transfer matrix spectrum, correlation length $\xi$, and Condition C1 injectivity.
 *
 * @param model Built-in TI-MPS model name.
 * @param options Optional `maxBlock` length and native CLI binary path.
 * @return Parsed `ManyBodyInspectOutcome`.
 */
export function inspectTiMps(
  model: TiMpsModelName,
  options?: { readonly maxBlock?: number; readonly binaryPath?: string },
): ManyBodyInspectOutcome {
  const args = ["manybody", "inspect", "--model", model];
  if (options?.maxBlock !== undefined) {
    args.push("--max-block", String(options.maxBlock));
  }
  return invokeQlangJson<ManyBodyInspectOutcome>(args, options?.binaryPath);
}

/**
 * Builds and analyzes the canonical frustration-free parent Hamiltonian $H = \sum_j \Pi_{S_L^\perp}$
 * for a built-in TI-MPS, comparing periodic uniqueness/gap against open-chain edge degeneracy.
 *
 * @param model Built-in TI-MPS model name.
 * @param options Optional `block` length, chain `sites`, and CLI binary path.
 * @return Parsed `ParentHamiltonianOutcome`.
 */
export function analyzeParentHamiltonian(
  model: TiMpsModelName,
  options?: { readonly block?: number; readonly sites?: number; readonly binaryPath?: string },
): ParentHamiltonianOutcome {
  const args = ["manybody", "parent", "--model", model];
  if (options?.block !== undefined) {
    args.push("--block", String(options.block));
  }
  if (options?.sites !== undefined) {
    args.push("--sites", String(options.sites));
  }
  return invokeQlangJson<ParentHamiltonianOutcome>(args, options?.binaryPath);
}

/**
 * Evaluates SPT phase invariants ($H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1))$ cocycle $\chi$,
 * string order $O^z_{\text{string}}(r)$ vs. local correlator, and Schmidt degeneracy).
 *
 * @param model Built-in symmetric TI-MPS model (`aklt`, `product`, `cluster`).
 * @param options Optional `maxR` correlation distance and CLI binary path.
 * @return Parsed `SptPhaseOutcome`.
 */
export function analyzeSptPhase(
  model: "aklt" | "product" | "cluster",
  options?: { readonly maxR?: number; readonly binaryPath?: string },
): SptPhaseOutcome {
  const args = ["manybody", "spt", "--model", model];
  if (options?.maxR !== undefined) {
    args.push("--max-r", String(options.maxR));
  }
  return invokeQlangJson<SptPhaseOutcome>(args, options?.binaryPath);
}

/**
 * Runs two-site variational DMRG over a mixed-canonical MPS manifold for TFIM, Heisenberg XXZ,
 * or the spin-1 AKLT parent Hamiltonian.
 *
 * @param model 1D MPO Hamiltonian model (`tfim`, `heisenberg`, `aklt`).
 * @param options Optional chain size, bond dimension, sweeps, couplings, and seed.
 * @return Parsed `DmrgOutcome`.
 */
export function runTwoSiteDmrg(model: DmrgModelName, options?: DmrgOptions): DmrgOutcome {
  const args = ["manybody", "dmrg", "--model", model];
  if (options?.sites !== undefined) {
    args.push("--sites", String(options.sites));
  }
  if (options?.maxBond !== undefined) {
    args.push("--max-bond", String(options.maxBond));
  }
  if (options?.sweeps !== undefined) {
    args.push("--sweeps", String(options.sweeps));
  }
  if (options?.j !== undefined) {
    args.push("--j", String(options.j));
  }
  if (options?.h !== undefined) {
    args.push("--h", String(options.h));
  }
  if (options?.jz !== undefined) {
    args.push("--jz", String(options.jz));
  }
  if (options?.cutoff !== undefined) {
    args.push("--cutoff", String(options.cutoff));
  }
  if (options?.seed !== undefined) {
    args.push("--seed", String(options.seed));
  }
  return invokeQlangJson<DmrgOutcome>(args, options?.binaryPath);
}
