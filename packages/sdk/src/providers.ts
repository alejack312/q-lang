/**
 * Vendor-neutral Cloud QPU submission adapters for `@q-lang/sdk` targeting
 * IBM Quantum Runtime, Amazon Braket, and IonQ over OpenQASM 3.0.
 *
 * Fully browser- and Node.js-compatible with ZERO `node:*` imports; uses standard
 * Web `fetch` with optional injected `fetchImpl` for deterministic offline testing.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends ./index.ts
 */

import {
  estimateSourceResources,
  transpileSource,
  type HardwareTargetName,
  type NativeBasisName,
  type ResourceMetrics,
  type ResourceReport,
  type TranspileReport,
} from "./index.ts";

/** IBM superconducting native bases accepted by `buildIbmRuntimePayload`. */
const IBM_NATIVE_BASES: ReadonlySet<string> = new Set(["ibm-heron", "ibm-eagle"]);

/** Options for building an IBM Quantum Runtime SamplerV2 REST payload. */
export interface IbmRuntimeOptions {
  readonly backendName?: string;
  readonly target?: HardwareTargetName;
  readonly basis?: "ibm-heron" | "ibm-eagle";
  readonly shots?: number;
  readonly dynamicalDecoupling?: boolean;
  readonly binaryPath?: string;
}

/** Structured IBM Quantum Runtime SamplerV2 job payload returned by `buildIbmRuntimePayload`. */
export interface IbmRuntimePayload {
  readonly program_id: "sampler";
  readonly backend: string;
  readonly params: {
    readonly pubs: readonly (readonly [string])[];
    readonly options: { readonly default_shots: number };
    readonly version: 2;
  };
  readonly metadata: {
    readonly provider: "ibm_quantum";
    readonly target: string;
    readonly basis: string;
    readonly dynamicalDecoupling: boolean;
    readonly physicalQubits: number;
    readonly swapsInserted: number;
    readonly resources: ResourceMetrics;
    readonly warnings: readonly string[];
  };
}

/** Options for building an Amazon Braket OpenQASM 3.0 `CreateQuantumTask` payload. */
export interface BraketTaskOptions {
  readonly deviceArn?: string;
  readonly target?: HardwareTargetName;
  readonly basis?: NativeBasisName;
  readonly shots?: number;
  readonly binaryPath?: string;
}

/** Standard Amazon Braket OpenQASM 3.0 task payload returned by `buildBraketTaskPayload`. */
export interface BraketTaskPayload {
  readonly deviceArn: string;
  readonly shots: number;
  readonly action: {
    readonly braketSchemaHeader: {
      readonly name: "braket.ir.openqasm.program";
      readonly version: "1";
    };
    readonly source: string;
    readonly inputs: Readonly<Record<string, unknown>>;
  };
  readonly metadata: {
    readonly provider: "amazon_braket";
    readonly target: string;
    readonly basis: string;
    readonly physicalQubits: number;
    readonly swapsInserted: number;
    readonly resources: ResourceMetrics;
    readonly warnings: readonly string[];
  };
}

/** Options for building an IonQ v0.3 OpenQASM 3.0 job payload. */
export interface IonqJobOptions {
  readonly targetBackend?: string;
  readonly shots?: number;
  readonly name?: string;
  readonly binaryPath?: string;
}

/** Structured IonQ v0.3 OpenQASM 3.0 job payload returned by `buildIonqJobPayload`. */
export interface IonqJobPayload {
  readonly lang: "qasm3";
  readonly name: string;
  readonly target: string;
  readonly shots: number;
  readonly body: string;
  readonly metadata: {
    readonly provider: "ionq";
    readonly targetTopology: string;
    readonly basis: string;
    readonly physicalQubits: number;
    readonly resources: ResourceMetrics;
    readonly warnings: readonly string[];
  };
}

/** Minimal Fetch API response shape used by `submitIonqJob` for browser/Node/mock portability. */
export interface IonqFetchResponseLike {
  readonly ok: boolean;
  readonly status: number;
  readonly statusText?: string;
  text(): Promise<string>;
}

/** Minimal Fetch API function signature accepted by `submitIonqJob`. */
export type IonqFetchLike = (
  input: string,
  init?: {
    readonly method?: string;
    readonly headers?: Readonly<Record<string, string>>;
    readonly body?: string;
  },
) => Promise<IonqFetchResponseLike>;

/** Options controlling `submitIonqJob` HTTP submission. */
export interface IonqSubmitOptions {
  readonly baseUrl?: string;
  readonly fetchImpl?: IonqFetchLike;
}

/**
 * Validates that `shots` is a positive integer.
 *
 * @param shots Candidate shot count.
 * @return Validated shot count.
 */
function validatePositiveShots(shots: number): number {
  if (!Number.isInteger(shots) || shots < 1) {
    throw new Error(`shots must be a positive integer, got ${shots}`);
  }
  return shots;
}

/**
 * Validates that a required string parameter is non-empty after trimming.
 *
 * @param label Field name for error messages.
 * @param value Candidate string.
 * @return Trimmed non-empty string.
 */
function validateNonEmpty(label: string, value: string): string {
  const trimmed = value.trim();
  if (trimmed.length === 0) {
    throw new Error(`${label} must be a non-empty string`);
  }
  return trimmed;
}

/**
 * Asserts that transpiled OpenQASM 3.0 contains zero opaque gate stubs.
 *
 * @param transpiled Transpiler report from `transpileSource`.
 * @return Verified OpenQASM 3.0 source string.
 */
function assertZeroStubQasm(transpiled: TranspileReport): string {
  const qasm = transpiled.openQasm3;
  if (!qasm.startsWith("OPENQASM 3.0;")) {
    throw new Error("Transpiled output is missing the 'OPENQASM 3.0;' header.");
  }
  if (transpiled.resources.opaqueUnitaryCount !== 0 || qasm.includes("{ }")) {
    throw new Error(
      "Transpiled OpenQASM 3.0 still contains opaque unitary stubs and cannot be submitted to a QPU.",
    );
  }
  return qasm;
}

/**
 * Merges and deduplicates resource warnings from pre-transpile estimation and final transpilation.
 *
 * @param preResources Pre-transpile `ResourceReport`.
 * @param transpiled Final `TranspileReport`.
 * @return Deduplicated warning array.
 */
function collectWarnings(
  preResources: ResourceReport,
  transpiled: TranspileReport,
): readonly string[] {
  const seen = new Set<string>();
  const out: string[] = [];
  for (const warning of [...preResources.resources.warnings, ...transpiled.resources.warnings]) {
    if (!seen.has(warning)) {
      seen.add(warning);
      out.push(warning);
    }
  }
  return out;
}

/**
 * Builds a ready-to-submit IBM Quantum Runtime SamplerV2 REST job payload with zero-stub
 * OpenQASM 3.0 and merged Abstraction Cliff / hardware warnings.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional IBM backend name, topology, native basis, shot count, and DD flag.
 * @return Structured `IbmRuntimePayload`.
 */
export function buildIbmRuntimePayload(
  source: string,
  options?: IbmRuntimeOptions,
): IbmRuntimePayload {
  const backendName = validateNonEmpty("backendName", options?.backendName ?? "ibm_torino");
  const target: HardwareTargetName = options?.target ?? "heavy-hex";
  const basis = (options?.basis ?? "ibm-heron") as string;
  if (!IBM_NATIVE_BASES.has(basis)) {
    throw new Error(
      `Unsupported IBM native basis '${basis}'. Expected 'ibm-heron' or 'ibm-eagle'.`,
    );
  }
  const shots = validatePositiveShots(options?.shots ?? 1024);
  const dynamicalDecoupling = options?.dynamicalDecoupling ?? true;

  const preResources = estimateSourceResources(source, {
    target,
    basis: basis as NativeBasisName,
    binaryPath: options?.binaryPath,
  });
  const transpiled = transpileSource(source, {
    target,
    basis: basis as NativeBasisName,
    dynamicalDecoupling,
    binaryPath: options?.binaryPath,
  });
  const qasm = assertZeroStubQasm(transpiled);
  const warnings = collectWarnings(preResources, transpiled);

  return {
    program_id: "sampler",
    backend: backendName,
    params: {
      pubs: [[qasm]],
      options: { default_shots: shots },
      version: 2,
    },
    metadata: {
      provider: "ibm_quantum",
      target: transpiled.target,
      basis: transpiled.basis,
      dynamicalDecoupling,
      physicalQubits: transpiled.physicalQubits,
      swapsInserted: transpiled.swapsInserted,
      resources: transpiled.resources,
      warnings,
    },
  };
}

/**
 * Builds a standard Amazon Braket `CreateQuantumTask` OpenQASM 3.0 payload.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional Braket `deviceArn`, topology, native basis, and shot count.
 * @return Structured `BraketTaskPayload`.
 */
export function buildBraketTaskPayload(
  source: string,
  options?: BraketTaskOptions,
): BraketTaskPayload {
  const deviceArn = validateNonEmpty(
    "deviceArn",
    options?.deviceArn ?? "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
  );
  const target: HardwareTargetName = options?.target ?? "all-to-all";
  const basis: NativeBasisName = options?.basis ?? "ionq";
  const shots = validatePositiveShots(options?.shots ?? 1024);

  const preResources = estimateSourceResources(source, {
    target,
    basis,
    binaryPath: options?.binaryPath,
  });
  const transpiled = transpileSource(source, {
    target,
    basis,
    binaryPath: options?.binaryPath,
  });
  const qasm = assertZeroStubQasm(transpiled);
  const warnings = collectWarnings(preResources, transpiled);

  return {
    deviceArn,
    shots,
    action: {
      braketSchemaHeader: {
        name: "braket.ir.openqasm.program",
        version: "1",
      },
      source: qasm,
      inputs: {},
    },
    metadata: {
      provider: "amazon_braket",
      target: transpiled.target,
      basis: transpiled.basis,
      physicalQubits: transpiled.physicalQubits,
      swapsInserted: transpiled.swapsInserted,
      resources: transpiled.resources,
      warnings,
    },
  };
}

/**
 * Builds an IonQ v0.3 OpenQASM 3.0 job submission payload transpiled to IonQ's native basis.
 *
 * @param source Valid `.ql` source text.
 * @param options Optional IonQ target backend, shot count, and job name.
 * @return Structured `IonqJobPayload`.
 */
export function buildIonqJobPayload(
  source: string,
  options?: IonqJobOptions,
): IonqJobPayload {
  const targetBackend = validateNonEmpty("targetBackend", options?.targetBackend ?? "simulator");
  const name = validateNonEmpty("name", options?.name ?? "qlang_job");
  const shots = validatePositiveShots(options?.shots ?? 1024);

  const preResources = estimateSourceResources(source, {
    target: "all-to-all",
    basis: "ionq",
    binaryPath: options?.binaryPath,
  });
  const transpiled = transpileSource(source, {
    target: "all-to-all",
    basis: "ionq",
    binaryPath: options?.binaryPath,
  });
  const qasm = assertZeroStubQasm(transpiled);
  const warnings = collectWarnings(preResources, transpiled);

  return {
    lang: "qasm3",
    name,
    target: targetBackend,
    shots,
    body: qasm,
    metadata: {
      provider: "ionq",
      targetTopology: transpiled.target,
      basis: transpiled.basis,
      physicalQubits: transpiled.physicalQubits,
      resources: transpiled.resources,
      warnings,
    },
  };
}

/**
 * Submits an IonQ OpenQASM 3.0 job payload via standard `fetch` (or injected `fetchImpl`).
 *
 * @param payload Payload built by `buildIonqJobPayload`.
 * @param apiKey IonQ API key sent in `Authorization: apiKey <apiKey>`.
 * @param options Optional `baseUrl` override and `fetchImpl` injection for offline tests.
 * @return Parsed JSON response object from the IonQ REST API.
 */
export async function submitIonqJob(
  payload: IonqJobPayload,
  apiKey: string,
  options?: IonqSubmitOptions,
): Promise<Record<string, unknown>> {
  const cleanKey = validateNonEmpty("apiKey", apiKey);
  const baseUrl = validateNonEmpty("baseUrl", options?.baseUrl ?? "https://api.ionq.co/v0.3").replace(
    /\/+$/,
    "",
  );
  const fetchFn: IonqFetchLike | undefined =
    options?.fetchImpl ?? (globalThis.fetch as IonqFetchLike | undefined);
  if (!fetchFn) {
    throw new Error("No fetch implementation available to submit IonQ job.");
  }

  const endpoint = `${baseUrl}/jobs`;
  const response = await fetchFn(endpoint, {
    method: "POST",
    headers: {
      Authorization: `apiKey ${cleanKey}`,
      "Content-Type": "application/json",
      Accept: "application/json",
    },
    body: JSON.stringify(payload),
  });

  const text = await response.text();
  if (!response.ok) {
    throw new Error(
      `IonQ API request failed with HTTP ${response.status}: ${text || response.statusText || "Unknown error"}`,
    );
  }

  return text.trim().length > 0 ? (JSON.parse(text) as Record<string, unknown>) : {};
}
