/**
 * End-to-end test suite for the `@q-lang/sdk` TypeScript dot-operator API.
 *
 * Verifies that TypeScript applications can construct graphs, search spaces,
 * and quantum registers and execute compiled quantum algorithms via dot
 * notation backed by the Rust `qlang` compiler and simulator.
 *
 * @author Ramiro Labs / q-lang contributors
 * @depends node:assert/strict, node:test, ../src/index.ts
 */

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";
import {
  analyzeCqSecrecy,
  analyzeParentHamiltonian,
  analyzeSptPhase,
  bb84KeyRates,
  buildBraketTaskPayload,
  buildIbmRuntimePayload,
  buildIonqJobPayload,
  checkSource,
  compareSqlVsHeisenberg,
  compileToOpenQasm,
  computeParamShift,
  DensityMatrix,
  encodeFramedArgs,
  estimateSourceResources,
  evaluateBlochQfim,
  executeSource,
  getActiveBackend,
  Graph,
  Hypergraph,
  initWasm,
  inspectTiMps,
  MbqcPattern,
  planBennettPebbling,
  QlangWasmRuntime,
  QuantumChannel,
  QuantumRegister,
  QuantumSpace,
  quantumSpace,
  runAdiabaticGrover,
  runBb84,
  runMps,
  runPhaseInference,
  runShorFactor,
  runStabilizer,
  runSuperdenseCoding,
  runTeleportation,
  runTwoSiteDmrg,
  runVubqcVerification,
  setBackend,
  StabilizerCode,
  submitIonqJob,
  transpileSource,
  unambiguousStateDiscrimination,
  verifySource,
  verifySymbolic,
} from "../src/index.ts";

test("Graph.complete(4).quantumWalk amplifies marked vertex to exact 25/36", () => {
  const g = Graph.complete(4);
  const result = g.quantumWalk({ marked: [3], steps: 2, shots: 1024, seed: 42 });

  assert.equal(result.algorithm, "discrete");
  assert.equal(result.mostLikelyVertex, 3);
  assert.ok(
    Math.abs(result.markedSuccessProbability - 25 / 36) < 1e-6,
    `Expected ~0.694444, got ${result.markedSuccessProbability}`,
  );
  assert.ok(result.openQasm3.startsWith("OPENQASM 3.0;"));
});

test("Graph.complete(4).continuousQuantumWalk reaches unit fidelity at t = pi", () => {
  const g = Graph.complete(4);
  const result = g.continuousQuantumWalk({
    marked: [1],
    time: Math.PI,
    shots: 512,
    seed: 7,
  });

  assert.equal(result.algorithm, "continuous");
  assert.equal(result.mostLikelyVertex, 1);
  assert.ok(
    Math.abs(result.markedSuccessProbability - 1.0) < 1e-6,
    `Expected ~1.0, got ${result.markedSuccessProbability}`,
  );
});

test("Graph.fromEdges builds custom topology and executes quantum walk", () => {
  const diamond = Graph.fromEdges(4, [
    [0, 1],
    [1, 2],
    [2, 3],
    [3, 0],
    [0, 2],
  ]);
  const result = diamond.quantumWalk({ marked: [2], steps: 2, shots: 512 });

  assert.equal(diamond.getNumVertices(), 4);
  assert.equal(diamond.getEdges().length, 5);
  assert.equal(result.vertexProbabilities.length, 4);
  const totalProb = result.vertexProbabilities.reduce((a, b) => a + b, 0);
  assert.ok(Math.abs(totalProb - 1.0) < 1e-6);
});

test("quantumSpace(...).quantumSearch finds marked item with 121/128 probability", () => {
  const planets = [
    "Mercury",
    "Venus",
    "Earth",
    "Mars",
    "Jupiter",
    "Saturn",
    "Uranus",
    "Neptune",
  ];
  const result = quantumSpace(planets).quantumSearch({ marked: [5], shots: 1024 });

  assert.equal(result.mostLikelyIndex, 5);
  assert.equal(result.mostLikelyItem, "Saturn");
  assert.ok(
    Math.abs(result.markedSuccessProbability - 121 / 128) < 1e-6,
    `Expected 121/128, got ${result.markedSuccessProbability}`,
  );
  assert.ok(result.openQasm3.includes("ccx"));
});

test("QuantumRegister(4).qpe recovers exact eigenphase 0.25", () => {
  const reg = new QuantumRegister(4);
  const result = reg.qpe({ phase: 0.25, shots: 256 });

  assert.equal(result.estimatedPhase, 0.25);
  assert.equal(result.mostLikelyBitstring, "0100");
  assert.ok(Math.abs(result.confidence - 1.0) < 1e-6);
});

test("checkSource rejects static no-cloning violations", () => {
  assert.throws(
    () => checkSource("let q: Qubit = Qubit(); cx(q, q);"),
    /NoCloningViolation/,
  );
});

test("QuantumChannel.amplitudeDamping exposes Choi matrix, minimal Stinespring isometry, and exact evolution", () => {
  const amp = QuantumChannel.amplitudeDamping(0.3);
  const rep = amp.inspect();
  assert.equal(rep.isCptp, true);
  assert.equal(rep.krausRank, 2);
  assert.equal(rep.envDim, 2);
  assert.equal(rep.isValidIsometry, true);
  assert.equal(rep.choi.rows, 4);
  assert.equal(rep.stinespringIsometry.rows, 4);
  assert.equal(rep.stinespringIsometry.cols, 2);

  const evolved = amp.apply(DensityMatrix.basis1());
  assert.equal(evolved.stinespringMatchesKraus, true);
  assert.ok(Math.abs(evolved.output.entries[0][0] - 0.3) < 1e-8);
  assert.ok(Math.abs(evolved.output.entries[3][0] - 0.7) < 1e-8);
});

test("QuantumChannel.depolarizing detects entanglement-breaking threshold at p = 0.5", () => {
  assert.equal(QuantumChannel.depolarizing(0.25).isEntanglementBreaking(), false);
  assert.equal(QuantumChannel.depolarizing(0.6).isEntanglementBreaking(), true);
  assert.equal(QuantumChannel.completelyDephasing().isEntanglementBreaking(), true);
});

test("DensityMatrix analyzes Bell CHSH Tsirelson bound and Werner PPT/concurrence threshold", () => {
  const bell = DensityMatrix.bellPhiPlus();
  assert.equal(bell.isPpt(), false);
  assert.ok(Math.abs(bell.concurrence() - 1.0) < 1e-8);
  assert.ok(Math.abs(bell.chshWinProbability() - (2 + Math.SQRT2) / 4) < 1e-8);

  const sep = DensityMatrix.werner(0.25);
  assert.equal(sep.isPpt(), true);
  assert.ok(sep.concurrence() < 1e-8);

  const ent = DensityMatrix.werner(0.7);
  assert.equal(ent.isPpt(), false);
  assert.ok(Math.abs(ent.concurrence() - 0.55) < 1e-8);
});

test("DensityMatrix traceDistance, fidelity, and USD POVM match Sorbonne QIT exact values", () => {
  const zero = DensityMatrix.basis0();
  const plus = DensityMatrix.plus();
  assert.ok(Math.abs(zero.traceDistance(plus) - Math.SQRT1_2) < 1e-8);
  assert.ok(Math.abs(zero.fidelity(plus) - Math.SQRT1_2) < 1e-8);

  const usd = unambiguousStateDiscrimination();
  assert.ok(Math.abs(usd.onZero[0] - (1 - Math.SQRT1_2)) < 1e-8);
  assert.ok(usd.onZero[1] < 1e-8);
  assert.ok(Math.abs(usd.onZero[2] - Math.SQRT1_2) < 1e-8);
});

test("Graph.cycle(4).toGraphState and Graph.brickwork(2,5).toGraphState verify all +1 stabilizers", () => {
  const ringGs = Graph.cycle(4).toGraphState();
  assert.equal(ringGs.numVertices, 4);
  assert.equal(ringGs.allStabilizersVerified, true);
  assert.equal(ringGs.stabilizers.length, 4);
  for (const stab of ringGs.stabilizers) {
    assert.ok(Math.abs(stab.expectation - 1.0) < 1e-8);
  }
  assert.ok(ringGs.openQasm3.startsWith("OPENQASM 3.0;"));

  const brickGs = Graph.brickwork(2, 5).toGraphState();
  assert.equal(brickGs.numVertices, 10);
  assert.equal(brickGs.allStabilizersVerified, true);
});

test("MbqcPattern standardizes CNOT and J(a)J(0)J(b), verifies flow and strong determinism, and runs blind UBQC", () => {
  const cnot = MbqcPattern.cnot().verify();
  assert.equal(cnot.isStandardized, true);
  assert.equal(cnot.isStronglyDeterministic, true);
  assert.equal(cnot.totalBranches, 4);
  assert.ok(Math.abs(cnot.minBranchFidelity - 1.0) < 1e-8);

  const composed = MbqcPattern.composeJ(Math.PI / 3, Math.PI / 5).verify();
  assert.equal(composed.isStandardized, true);
  assert.equal(composed.hasCausalFlow, true);
  assert.equal(composed.isStronglyDeterministic, true);
  assert.equal(composed.totalBranches, 8);

  const blind = MbqcPattern.phaseGate(Math.PI / 4).runBlind(42);
  assert.ok(Math.abs(blind.correctnessFidelity - 1.0) < 1e-8);
  assert.ok(blind.blindnessTraceDistance < 1e-10);
});

test("runVubqcVerification accepts honest Bob (100%) and rejects cheating Bob", () => {
  const honest = runVubqcVerification({ rows: 2, cols: 5, trapVertex: 2, rounds: 25, cheatProbability: 0, seed: 7 });
  assert.equal(honest.accepted, true);
  assert.equal(honest.trapsPassed, 25);
  assert.equal(honest.trapsFailed, 0);

  const cheater = runVubqcVerification({ rows: 2, cols: 5, trapVertex: 2, rounds: 25, cheatProbability: 0.5, seed: 7 });
  assert.equal(cheater.accepted, false);
  assert.ok(cheater.trapsFailed > 0);
});

test("Graph.cycle(4).maxCutAdiabatic finds optimal cut 4 with positive spectral gap", () => {
  const result = Graph.cycle(4).maxCutAdiabatic({ time: 10.0, steps: 64 });
  assert.equal(result.optimalCutValue, 4);
  assert.equal(result.bestCutValue, 4);
  assert.ok(result.optimalSubspaceProbability > 0.9);
  assert.ok(result.minimumSpectralGap !== null && result.minimumSpectralGap > 0.1);
});

test("runAdiabaticGrover local Roland-Cerf schedule reaches >95% for N=64", () => {
  const local = runAdiabaticGrover({ searchSpaceSize: 64, time: 80.0, steps: 500, localSchedule: true });
  assert.ok(Math.abs(local.analyticalMinGap - 0.125) < 1e-8);
  assert.ok(local.markedProbability > 0.95);
});

test("QuantumRegister.bernsteinVazirani recovers secret in both phase and bit-kickback modes", () => {
  const reg = new QuantumRegister(5);
  const phase = reg.bernsteinVazirani({ secret: 21, mode: "phase" });
  const bit = reg.bernsteinVazirani({ secret: 21, mode: "bit" });
  assert.equal(phase.recovered, 21);
  assert.ok(Math.abs(phase.probability - 1.0) < 1e-8);
  assert.equal(bit.recovered, 21);
  assert.ok(Math.abs(bit.probability - 1.0) < 1e-8);
  assert.ok(bit.openQasm3.includes("cx "));
});

test("runShorFactor factors N=15 (r=4) and N=21 (r=6) via quantum order finding + continued fractions", () => {
  const r15 = runShorFactor({ n: 15, base: 7, countingQubits: 8, seed: 42 });
  assert.equal(r15.foundOrder, 4);
  assert.deepEqual(r15.factors, [3, 5]);

  const r21 = runShorFactor({ n: 21, base: 2, countingQubits: 8, seed: 42 });
  assert.equal(r21.foundOrder, 6);
  assert.deepEqual(r21.factors, [3, 7]);
});

test("runTeleportation transfers arbitrary Bloch state with unit fidelity across all 4 Bell branches", () => {
  const result = runTeleportation({ theta: 1.23, phi: 2.41 });
  assert.equal(result.branches.length, 4);
  assert.ok(Math.abs(result.minFidelity - 1.0) < 1e-8);
  for (const branch of result.branches) {
    assert.ok(Math.abs(branch.probability - 0.25) < 1e-8);
    assert.ok(Math.abs(branch.fidelity - 1.0) < 1e-8);
  }
  assert.ok(result.openQasm3.startsWith("OPENQASM 3.0;"));
});

test("runSuperdenseCoding decodes all four 2-bit messages with probability 1.0", () => {
  for (const [b0, b1] of [[0, 0], [0, 1], [1, 0], [1, 1]] as const) {
    const res = runSuperdenseCoding({ b0, b1 });
    assert.deepEqual(res.decodedBits, [b0, b1]);
    assert.ok(Math.abs(res.successProbability - 1.0) < 1e-8);
  }
});

test("runBb84 extracts secret key when honest and aborts under intercept-and-resend Eve", () => {
  const honest = runBb84({ numSignals: 4000, eavesdropRate: 0.0, seed: 42 });
  assert.equal(honest.aborted, false);
  assert.equal(honest.keysMatch, true);
  assert.ok(honest.finiteKeyLength > 500);
  assert.ok(honest.extractedKeyHex.length > 0);

  const attacked = runBb84({ numSignals: 6000, eavesdropRate: 1.0, seed: 42 });
  assert.equal(attacked.aborted, true);
  assert.equal(attacked.finiteKeyLength, 0);
  assert.ok(Math.abs(attacked.observedQber - 0.25) < 0.04);
});

test("bb84KeyRates and analyzeCqSecrecy match Devetak-Winter and Holevo bounds", () => {
  const safe = bb84KeyRates(0.05);
  assert.ok(safe.devetakWinterRate > 0.4);
  const broken = bb84KeyRates(0.12);
  assert.equal(broken.devetakWinterRate, 0);

  const perfect = analyzeCqSecrecy("perfect");
  assert.ok(perfect.holevoChi < 1e-8);
  assert.ok(perfect.secrecyTraceDistance < 1e-8);

  const leaked = analyzeCqSecrecy("leaked");
  assert.ok(Math.abs(leaked.holevoChi - 1.0) < 1e-8);
  assert.ok(Math.abs(leaked.secrecyTraceDistance - 0.5) < 1e-8);
});

test("StabilizerCode verifies Knill-Laflamme and recovers arbitrary Pauli errors across 5-, 7-, and 9-qubit codes", () => {
  const p5 = StabilizerCode.perfect5();
  const info5 = p5.inspect();
  assert.equal(info5.numPhysical, 5);
  assert.equal(info5.distance, 3);
  assert.equal(info5.knillLaflammeVerified, true);
  assert.equal(info5.knillLaflammePairsChecked, 256);

  const rec5 = p5.recoverPauli(2, "Y");
  assert.ok(Math.abs(rec5.recoveredFidelity - 1.0) < 1e-8);

  const rec7 = StabilizerCode.steane7().recoverPauli(5, "Z");
  assert.ok(Math.abs(rec7.recoveredFidelity - 1.0) < 1e-8);

  const rec9 = StabilizerCode.shor9().recoverPauli(7, "Y");
  assert.ok(Math.abs(rec9.recoveredFidelity - 1.0) < 1e-8);
});

test("StabilizerCode discretizes continuous rotations and achieves noisy-channel break-even advantage", () => {
  const disc = StabilizerCode.perfect5().correctContinuousRotation(1, 0.8, 1.1);
  assert.ok(disc.branchesObserved >= 2);
  assert.ok(Math.abs(disc.minBranchFidelity - 1.0) < 1e-8);

  const bfNoise = StabilizerCode.bitFlip3().simulateNoise({
    noise: "bit_flip",
    physicalErrorRate: 0.1,
    trials: 4000,
    seed: 42,
  });
  assert.equal(bfNoise.hasQeccAdvantage, true);
  assert.ok(bfNoise.logicalErrorRate < 0.05);

  const depolNoise = StabilizerCode.steane7().simulateNoise({
    noise: "depolarizing",
    physicalErrorRate: 0.03,
    trials: 4000,
    seed: 42,
  });
  assert.equal(depolNoise.hasQeccAdvantage, true);
});

test("compareSqlVsHeisenberg reproduces SQL=n, Heisenberg=n^2, and dephasing monotonicity", () => {
  const ideal = compareSqlVsHeisenberg({ numQubits: 5, dephasingLambda: 0 });
  assert.ok(Math.abs(ideal.sqlQfi - 5) < 1e-8);
  assert.ok(Math.abs(ideal.ghzQfi - 25) < 1e-8);
  assert.ok(Math.abs(ideal.quantumAdvantageRatio - 5) < 1e-8);

  const noisy = compareSqlVsHeisenberg({ numQubits: 3, dephasingLambda: 0.2 });
  assert.ok(noisy.ghzQfi < 9);
  assert.ok(Math.abs(noisy.ghzQfi - 9 * Math.pow(0.8, 3)) < 1e-6);
});

test("evaluateBlochQfim and runPhaseInference match multi-parameter QFIM and Heisenberg QCRB", () => {
  const qfim = evaluateBlochQfim({ theta: Math.PI / 3, noise: 0 });
  assert.equal(qfim.isSymmetric, true);
  assert.ok(Math.abs(qfim.qfim[0][0] - 1.0) < 1e-8);
  assert.ok(Math.abs(qfim.qfim[1][1] - 0.75) < 1e-8);

  const inf = runPhaseInference({ truePhase: 0.3, numQubits: 4, repetitions: 2000, seed: 42 });
  assert.ok(Math.abs(inf.classicalFisherInfo - 16) < 1e-8);
  assert.ok(Math.abs(inf.quantumFisherInfo - 16) < 1e-8);
  assert.ok(Math.abs(inf.mleEstimate - 0.3) < 0.03);
  assert.ok(Math.abs(inf.bayesianMean - 0.3) < 0.03);
});

test("first-class .ql open quantum systems syntax runs noisy circuits, POVMs, and static checks", () => {
  const source = [
    "let depol: Channel = Channel.depolarizing(0.15);",
    "let damp: Channel = Channel.amplitudeDamping(0.2);",
    "let usd: POVM = POVM.usdZeroVsPlus();",
    "let bell: DensityMatrix = DensityMatrix.bellPhiPlus();",
    "let noisy: DensityMatrix = bell.apply(depol.tensor(damp));",
    "let q0: Qubit = Qubit();",
    "let q1: Qubit = Qubit();",
    "h(q0);",
    "cx(q0, q1);",
    "if (!noisy.isPpt(2, 2)) {",
    "  depol.apply(q0);",
    "  damp.apply(q1);",
    "}",
    "let bell_out: Measurement = measure(q0, q1);",
    "let probe: Qubit = Qubit();",
    "h(probe);",
    "let usd_out: Measurement = probe.measurePovm(usd);",
  ].join("\n");

  const sim = executeSource(source, { shots: 512, seed: 42 });
  assert.equal(sim.isNoisy, true);
  assert.ok(Math.abs(sim.normSquared - 1.0) < 1e-8);
  assert.ok(sim.purity < 1.0 && sim.purity > 0.5);
  assert.ok(sim.vonNeumannEntropy !== null && sim.vonNeumannEntropy > 0.1);
  assert.equal(sim.outcomes.length, 2);
  assert.equal(sim.outcomes[1].kind, "povm");
  assert.equal(sim.outcomes[1].probabilities.length, 3);
  assert.ok(Math.abs(sim.outcomes[1].probabilities[0]) < 1e-6);
  assert.ok(Math.abs(sim.outcomes[1].probabilities[2] - Math.SQRT1_2) < 1e-6);

  const qasm = compileToOpenQasm(source);
  assert.ok(qasm.includes("pragma qlang.channel"));
  assert.ok(qasm.includes("pragma qlang.povm"));

  assert.throws(
    () =>
      checkSource(
        "let usd: POVM = POVM.usdZeroVsPlus(); let q: Qubit = Qubit(); let m = q.measurePovm(usd); h(q);",
      ),
    /UseAfterMeasure/,
  );
  assert.throws(
    () =>
      checkSource(
        "let ch: Channel = Channel.depolarizing(0.1).tensor(Channel.bitFlip(0.1)); let q: Qubit = Qubit(); ch.apply(q, q);",
      ),
    /NoCloningViolation/,
  );
});

test("initWasm runs @q-lang/sdk purely in WebAssembly with native CLI parity and zero static node imports", async () => {
  const runtime = await initWasm();
  assert.equal(runtime.kind, "wasm");
  assert.equal(runtime.getVersion(), "0.1.0");
  assert.equal(getActiveBackend(), "wasm");

  setBackend("wasm");
  const walkWasm = Graph.complete(4).quantumWalk({ marked: [3], steps: 2, shots: 512, seed: 7 });
  const verifyWasm = verifySource(
    "let q: Qubit = Qubit(); h(q); h(q); x(q); let m: Measurement = measure(q);",
  );
  assert.equal(verifyWasm.verified, true);
  assert.ok(Math.abs(verifyWasm.fidelity - 1.0) < 1e-10);
  assert.equal(verifyWasm.gatesBefore, 3);
  assert.equal(verifyWasm.gatesAfter, 1);

  // Confirm exact parity between in-process WebAssembly and native CLI backend.
  setBackend("native");
  const walkNative = Graph.complete(4).quantumWalk({ marked: [3], steps: 2, shots: 512, seed: 7 });
  setBackend("auto");

  assert.equal(walkWasm.mostLikelyVertex, walkNative.mostLikelyVertex);
  assert.ok(
    Math.abs(walkWasm.markedSuccessProbability - walkNative.markedSuccessProbability) < 1e-10,
  );
  assert.equal(walkWasm.openQasm3, walkNative.openQasm3);

  // Guard browser compatibility: no static `from "node:...` imports anywhere in packages/sdk/src/.
  const here = dirname(fileURLToPath(import.meta.url));
  const srcDir = resolve(here, "..", "src");
  for (const file of readdirSync(srcDir).filter((f) => f.endsWith(".ts"))) {
    const text = readFileSync(resolve(srcDir, file), "utf8");
    assert.equal(
      /from\s+["']node:/.test(text),
      false,
      `packages/sdk/src/${file} must not contain static node:* imports so browsers can bundle it`,
    );
  }
});

test("SDK rejects invalid boundary arguments across Graph, QuantumSpace, QuantumRegister, and QIT", () => {
  assert.throws(() => Graph.complete(1), />= 2/);
  assert.throws(() => Graph.cycle(2), />= 3/);
  assert.throws(() => Graph.hypercube(0), /1\.\.10/);
  assert.throws(() => Graph.hypercube(11), /1\.\.10/);
  assert.throws(() => Graph.brickwork(1, 5), /rows >= 2/);
  assert.throws(() => Graph.brickwork(2, 4), /cols >= 5/);
  assert.throws(() => Graph.fromEdges(0, []), /numVertices >= 1/);
  assert.throws(() => Graph.fromEdges(2, [[0, 5]]), /out of bounds/);
  assert.throws(() => new QuantumSpace(["only-one"]), /at least 2/);
  assert.throws(() => new QuantumRegister(0), /positive integer/);
  assert.throws(() => DensityMatrix.werner(1.5), /\[0, 1\]/);
  assert.throws(() => DensityMatrix.werner(Number.NaN), /\[0, 1\]/);
  assert.throws(() => QuantumChannel.depolarizing(-0.1), /\[0, 1\]/);
  assert.throws(() => QuantumChannel.amplitudeDamping(Number.NaN), /\[0, 1\]/);
  assert.throws(() => QuantumChannel.phaseDamping(Number.POSITIVE_INFINITY), /\[0, 1\]/);
});

test("QlangWasmRuntime mock-instance isolation verifies framing and alloc/dealloc ownership on ok and error paths", () => {
  // Missing export guard
  assert.throws(
    () => QlangWasmRuntime.fromInstance({ exports: {} } as unknown as WebAssembly.Instance),
    /missing export/,
  );

  // Mock WebAssembly.Instance verifying exact binary framing and memory deallocation even on error
  const memory = new WebAssembly.Memory({ initial: 1 });
  const encoder = new TextEncoder();
  const decoder = new TextDecoder();
  let nextOffset = 1024;
  let allocCount = 0;
  let deallocCount = 0;
  let lastDecodedArgs: string[] = [];
  let responseBytes = new Uint8Array();
  const resultOffset = 32768;
  const versionBytes = encoder.encode("0.1.0-mock");
  new Uint8Array(memory.buffer, 64, versionBytes.byteLength).set(versionBytes);

  const mockExports = {
    memory,
    qlang_alloc(size: number): number {
      allocCount += 1;
      const ptr = nextOffset;
      nextOffset += Math.max(size, 1);
      return ptr;
    },
    qlang_dealloc(_ptr: number, _size: number): void {
      deallocCount += 1;
    },
    qlang_dispatch(ptr: number, len: number): number {
      const view = new DataView(memory.buffer, ptr, len);
      const count = view.getUint32(0, true);
      let cursor = 4;
      lastDecodedArgs = [];
      for (let i = 0; i < count; i += 1) {
        const argLen = view.getUint32(cursor, true);
        cursor += 4;
        const slice = new Uint8Array(memory.buffer, ptr + cursor, argLen);
        lastDecodedArgs.push(decoder.decode(slice));
        cursor += argLen;
      }
      if (lastDecodedArgs[0] === "fail") {
        responseBytes = encoder.encode("Simulated WASM error");
        new Uint8Array(memory.buffer, resultOffset, responseBytes.byteLength).set(responseBytes);
        return 1;
      }
      responseBytes = encoder.encode('{"ok":true}');
      new Uint8Array(memory.buffer, resultOffset, responseBytes.byteLength).set(responseBytes);
      return 0;
    },
    qlang_result_ptr(): number {
      return resultOffset;
    },
    qlang_result_len(): number {
      return responseBytes.byteLength;
    },
    qlang_version_ptr(): number {
      return 64;
    },
    qlang_version_len(): number {
      return versionBytes.byteLength;
    },
  };

  const mocked = QlangWasmRuntime.fromInstance({
    exports: mockExports,
  } as unknown as WebAssembly.Instance);

  assert.equal(mocked.getVersion(), "0.1.0-mock");
  const okOut = mocked.dispatch(["eval", "--code", "let s = \"|ψ⟩\";"]);
  assert.equal(okOut, '{"ok":true}');
  assert.deepEqual(lastDecodedArgs, ["eval", "--code", 'let s = "|ψ⟩";']);
  assert.equal(allocCount, 1);
  assert.equal(deallocCount, 1);

  // Error path must still deallocate input buffer via `finally` (zero memory leaks)
  assert.throws(() => mocked.dispatch(["fail", "arg"]), /Simulated WASM error/);
  assert.equal(allocCount, 2);
  assert.equal(deallocCount, 2);

  // Direct framing helper check
  const framed = encodeFramedArgs(["a", "bc"]);
  assert.equal(framed.byteLength, 4 + (4 + 1) + (4 + 2));
});

test("C/Java/TS for-loops, QRegister.size(), Qubit[] packing, and Qubit dot-gates run in WASM", () => {
  const source = [
    "let q0: Qubit = Qubit();",
    "let q1: Qubit = Qubit();",
    "let q2: Qubit = Qubit();",
    "let q3: Qubit = Qubit();",
    "let qubits: Qubit[] = [q0, q1, q2, q3];",
    "for (let i = 0; i < qubits.size(); i++) {",
    "  if (i % 2 == 0) {",
    "    qubits[i].h();",
    "  }",
    "}",
    "for (int i = 0; i < qubits.size() - 1; i++) {",
    "  qubits[i].cx(qubits[i + 1]);",
    "}",
    "let out: Measurement = qubits.measureAll();",
  ].join("\n");

  const sim = executeSource(source, { shots: 512, seed: 42 });
  assert.equal(sim.numQubits, 4);
  const probs = sim.outcomes[0].probabilities;
  assert.ok(Math.abs(probs[0b0000] - 0.25) < 1e-6);
  assert.ok(Math.abs(probs[0b0011] - 0.25) < 1e-6);
  assert.ok(Math.abs(probs[0b1100] - 0.25) < 1e-6);
  assert.ok(Math.abs(probs[0b1111] - 0.25) < 1e-6);
});

test("Hypergraph SMART connectivities, Init schemes, den Nest expectation, and MMD gradient variance run in WASM", () => {
  assert.throws(() => Hypergraph.lattice2d(6), /perfect square/);
  assert.throws(() => Graph.lattice2d(6), /perfect square/);
  assert.equal(Graph.productState(4).getEdges().length, 0);
  assert.equal(Graph.lattice2d(9).getEdges().length, 12);

  const lat9 = Hypergraph.lattice2d(9).inspect({ includeQasm: true });
  assert.equal(lat9.numQubits, 9);
  assert.equal(lat9.numGenerators, 12);
  assert.equal(lat9.maxGeneratorWeight, 2);
  assert.ok(lat9.openQasm3 !== null && lat9.openQasm3.startsWith("OPENQASM 3.0;"));

  // Exact vs MC den Nest expectation on K_6
  const expK6 = Hypergraph.complete(6).expectation({
    init: "small_angle",
    std: 0.15,
    zWord: [0, 3],
    samples: 2048,
    exact: true,
    seed: 42,
  });
  assert.ok(expK6.exactValue !== null);
  assert.ok(Math.abs(expK6.mcValue - expK6.exactValue) < 4.5 * expK6.mcStdError + 0.04);

  // 25-qubit sparse Erdos-Renyi classical den Nest + locked Gaussian MMD² directly in WASM!
  const er25 = Hypergraph.erdosRenyi(25, 2.0, 42);
  const mmd = er25.mmdSquared({
    init: "small_angle",
    std: 0.1,
    sigma: 1.5,
    aSamples: 48,
    zSamples: 64,
    seed: 7,
  });
  assert.equal(mmd.numQubits, 25);
  assert.ok(Math.abs(mmd.tau - Math.tanh(1 / (4 * 1.5 * 1.5))) < 1e-8);
  assert.ok(mmd.mmdSquared >= 0);

  const gv = Hypergraph.lattice2d(9).gradientVariance({
    init: "uniform",
    sigma: 1.5,
    paramIndex: 0,
    trials: 16,
    aSamples: 32,
    zSamples: 64,
    seed: 42,
  });
  assert.equal(gv.numGenerators, 12);
  assert.ok(gv.gradientVariance > 0);
});

test("Milestones 1–3 (dynamic feedback, auto-uncomputation, SABRE transpile & resources) run in WASM", () => {
  // M1: Dynamic mid-circuit measurement feedback teleportation + reset
  const teleportSrc = [
    "let q0: Qubit = Qubit();",
    "let q1: Qubit = Qubit();",
    "let q2: Qubit = Qubit();",
    "q0.ry(1.1);",
    "q1.h();",
    "q1.cx(q2);",
    "q0.cx(q1);",
    "q0.h();",
    "let b0: Bit = q0.measureBit();",
    "let b1: Bit = q1.measureBit();",
    "if (b1 == 1) { q2.x(); }",
    "if (b0 == 1) { q2.z(); }",
    "q0.reset();",
    "q0.x();",
    "q2.ry(-1.1);",
    "let verified: Measurement = measure(q2);",
    "let reused: Measurement = measure(q0);",
  ].join("\n");
  const teleSim = executeSource(teleportSrc, { shots: 256, seed: 7 });
  assert.ok(Math.abs(teleSim.outcomes[0].probabilities[0] - 1.0) < 1e-6);
  assert.ok(Math.abs(teleSim.outcomes[1].probabilities[1] - 1.0) < 1e-6);
  const teleQasm = compileToOpenQasm(teleportSrc);
  assert.ok(teleQasm.includes("reset q[0];"));
  assert.ok(teleQasm.includes("if ("));

  // M2: Auto-uncomputation (mfree + const)
  const uncomputeSrc = [
    "mfree circuit phaseAnd(const a: Qubit, const b: Qubit) {",
    "  let tmp: Qubit = Qubit();",
    "  ccx(a, b, tmp);",
    "  tmp.z();",
    "}",
    "let a: Qubit = Qubit();",
    "let b: Qubit = Qubit();",
    "a.h();",
    "b.h();",
    "phaseAnd(a, b);",
    "let out: Measurement = measure(a, b);",
  ].join("\n");
  const uncompVerify = verifySource(uncomputeSrc);
  assert.equal(uncompVerify.verified, true);
  assert.ok(uncompVerify.fidelity > 0.999999);

  // M3: Honest Resource Estimator + SABRE transpilation with zero opaque QASM stubs
  const walkSrc = [
    "let g: Graph = Graph.complete(4);",
    "let walk: WalkResult = g.quantumWalk(marked: [3], steps: 1);",
  ].join("\n");
  const res = estimateSourceResources(walkSrc, { target: "heavy-hex", basis: "ibm-heron" });
  assert.ok(res.resources.opaqueUnitaryCount > 0);
  assert.ok(res.resources.warnings.some((w) => w.includes("Abstraction Cliff")));

  const transpiled = transpileSource(walkSrc, { target: "heavy-hex", basis: "ibm-heron" });
  assert.equal(transpiled.physicalQubits, 16);
  assert.equal(transpiled.resources.opaqueUnitaryCount, 0);
  assert.ok(transpiled.openQasm3.startsWith("OPENQASM 3.0;"));
  assert.ok(!transpiled.openQasm3.includes("{ }"));
  assert.ok(transpiled.openQasm3.includes("cz "));
});

test("Milestones 4–7 (parametric VQE, dynamic CFG routing + DD, Bennett pebbling, 100q CHP & ZX verify) run in WASM", () => {
  // M4: Symbolic parametric ansatz -> compile once, transpile, bind, and compute analytic parameter-shift
  const paramSrc = [
    "param theta: Float[2];",
    "let q: QRegister = QRegister(2);",
    "q[0].ry(theta[0]);",
    "q[0].cx(q[1]);",
    "q[1].rz(theta[1]);",
    "let out: Measurement = q.measureAll();",
  ].join("\n");
  const paramQasm = compileToOpenQasm(paramSrc);
  assert.ok(paramQasm.includes("input float[64] theta_0;"));
  const boundSim = executeSource(paramSrc, { bind: [Math.PI, 0.5], shots: 128, seed: 7 });
  assert.ok(Math.abs(boundSim.outcomes[0].probabilities[0b11] - 1.0) < 1e-6);
  const ps = computeParamShift(paramSrc, 0, [0.7, 0.3], { shots: 128, seed: 7 });
  // <Z0> = cos(theta_0) => d/d(theta_0) <Z0> = -sin(0.7)
  assert.ok(Math.abs(ps.gradientExpectationZ0 - (-Math.sin(0.7))) < 1e-6);

  // M5: Dynamic mid-circuit teleportation transpiled onto linear chain with --dd dynamical decoupling
  const dynSrc = [
    "let q0: Qubit = Qubit();",
    "let q1: Qubit = Qubit();",
    "let q2: Qubit = Qubit();",
    "q0.ry(1.1);",
    "q1.h();",
    "q1.cx(q2);",
    "q0.cx(q1);",
    "q0.h();",
    "let b0: Bit = q0.measureBit();",
    "let b1: Bit = q1.measureBit();",
    "if (b1 == 1) { q2.x(); }",
    "if (b0 == 1) { q2.z(); }",
    "let out: Measurement = measure(q2);",
  ].join("\n");
  const dynTranspiled = transpileSource(dynSrc, {
    target: "linear",
    basis: "ibm-heron",
    dynamicalDecoupling: true,
  });
  assert.ok(dynTranspiled.openQasm3.includes("if ("));
  assert.ok((dynTranspiled.resources.midCircuitMeasurements ?? 0) >= 2);
  assert.ok((dynTranspiled.resources.estimatedDurationNs ?? 0) > 1000);

  // M6: Bennett pebble-game space-time frontier
  const pebble = planBennettPebbling(8, { budget: 4 });
  assert.equal(pebble.minAncillas, 3);
  assert.equal(pebble.peakAncillas, 4);
  assert.equal(pebble.totalSteps, 21);
  assert.equal(pebble.gateOptimalSteps, 15);
  assert.equal(pebble.ancillaSavings, 3);

  // M7: 100-qubit Clifford GHZ via CHP stabilizer + symbolic verification directly in WASM!
  const ghz100 = [
    "let q: QRegister = QRegister(100);",
    "q[0].h();",
    "for (let i = 0; i < 99; i++) { q[i].cx(q[i + 1]); }",
    "let out: Measurement = q.measureAll();",
  ].join("\n");
  const stab = runStabilizer(ghz100, { shots: 32, seed: 42 });
  assert.equal(stab.backend, "chp_stabilizer");
  assert.equal(stab.numQubits, 100);
  const keys = Object.keys(stab.readouts[0].counts);
  assert.ok(keys.every((k) => k === "0".repeat(100) || k === "1".repeat(100)));

  const sym = verifySymbolic(ghz100);
  assert.equal(sym.verified, true);
  assert.equal(sym.status, "proven_equivalent");
  assert.equal(sym.numQubits, 100);
});

test("Milestone 9 Cloud QPU adapters (IBM Runtime, Amazon Braket, IonQ REST) run in WASM with mocked fetch", async () => {
  const walkSrc = [
    "let g: Graph = Graph.complete(4);",
    "let walk: WalkResult = g.quantumWalk(marked: [3], steps: 1);",
  ].join("\n");

  // 1. IBM Quantum Runtime SamplerV2 payload
  const ibm = buildIbmRuntimePayload(walkSrc, {
    backendName: "ibm_torino",
    target: "heavy-hex",
    basis: "ibm-heron",
    shots: 2048,
    dynamicalDecoupling: true,
  });
  assert.equal(ibm.program_id, "sampler");
  assert.equal(ibm.backend, "ibm_torino");
  assert.equal(ibm.params.version, 2);
  assert.equal(ibm.params.options.default_shots, 2048);
  const ibmQasm = ibm.params.pubs[0][0];
  assert.ok(ibmQasm.startsWith("OPENQASM 3.0;"));
  assert.ok(!ibmQasm.includes("{ }"));
  assert.ok(ibmQasm.includes("cz "));
  assert.equal(ibm.metadata.resources.opaqueUnitaryCount, 0);
  assert.ok(ibm.metadata.warnings.some((w) => w.includes("Abstraction Cliff")));

  // 2. Amazon Braket OpenQASM 3.0 task payload
  const braket = buildBraketTaskPayload(walkSrc, {
    deviceArn: "arn:aws:braket:::device/quantum-simulator/amazon/sv1",
    target: "all-to-all",
    basis: "ionq",
    shots: 512,
  });
  assert.equal(braket.deviceArn, "arn:aws:braket:::device/quantum-simulator/amazon/sv1");
  assert.equal(braket.shots, 512);
  assert.equal(braket.action.braketSchemaHeader.name, "braket.ir.openqasm.program");
  assert.ok(braket.action.source.startsWith("OPENQASM 3.0;"));
  assert.ok(!braket.action.source.includes("{ }"));

  // 3. IonQ job payload + mocked fetchImpl REST contract + HTTP error handling
  const ionq = buildIonqJobPayload(walkSrc, {
    targetBackend: "simulator",
    shots: 1024,
    name: "walk_k4_ts",
  });
  assert.equal(ionq.lang, "qasm3");
  assert.equal(ionq.target, "simulator");
  assert.equal(ionq.name, "walk_k4_ts");
  assert.ok(ionq.body.startsWith("OPENQASM 3.0;"));
  assert.ok(!ionq.body.includes("{ }"));

  let capturedUrl = "";
  let capturedMethod = "";
  let capturedAuth = "";
  let capturedBody = "";
  const resp = await submitIonqJob(ionq, "ts-secret-key", {
    baseUrl: "https://api.ionq.co/v0.3/",
    fetchImpl: async (url, init) => {
      capturedUrl = url;
      capturedMethod = init?.method ?? "";
      capturedAuth = init?.headers?.Authorization ?? "";
      capturedBody = init?.body ?? "";
      return {
        ok: true,
        status: 200,
        text: async () => JSON.stringify({ id: "ionq-ts-job-99", status: "submitted" }),
      };
    },
  });
  assert.equal(resp.id, "ionq-ts-job-99");
  assert.equal(capturedUrl, "https://api.ionq.co/v0.3/jobs");
  assert.equal(capturedMethod, "POST");
  assert.equal(capturedAuth, "apiKey ts-secret-key");
  const parsedBody = JSON.parse(capturedBody) as { body: string; lang: string };
  assert.equal(parsedBody.lang, "qasm3");
  assert.ok(parsedBody.body.startsWith("OPENQASM 3.0;"));
  assert.ok(!parsedBody.body.includes("{ }"));

  await assert.rejects(
    () =>
      submitIonqJob(ionq, "bad-key", {
        fetchImpl: async () => ({
          ok: false,
          status: 401,
          statusText: "Unauthorized",
          text: async () => '{"error":"invalid_api_key"}',
        }),
      }),
    /HTTP 401/,
  );
});

test("Milestone 8 (MPS 64-qubit non-Clifford tensor-network simulator) runs directly in WASM", () => {
  const src64 = [
    "let q: QRegister = QRegister(64);",
    "for (let i = 0; i < 64; i++) { q[i].ry(0.7); q[i].t(); }",
    "for (let i = 0; i < 63; i++) { q[i].cx(q[i + 1]); }",
    "let out: Measurement = q.measureAll();",
  ].join("\n");
  const mps = runMps(src64, { maxBond: 16, shots: 32, seed: 42 });
  assert.equal(mps.backend, "mps_tensor_network");
  assert.equal(mps.numQubits, 64);
  assert.ok(mps.fidelityLowerBound > 0.999999);
  assert.equal(mps.zExpectations.length, 64);
  // <Z_0> = cos(0.7) for initial Ry(0.7) on qubit 0 before CX chain
  assert.ok(Math.abs(mps.zExpectations[0] - Math.cos(0.7)) < 1e-6);
  assert.ok(mps.maxEntanglementEntropy > 0.0);
  assert.equal(mps.readouts.length, 1);
});

test("Milestone 10 (4EU+ Many-Body MPS Theory, Parent Hamiltonians, SPT H² & Two-Site DMRG) runs in WASM", () => {
  const akltInspect = inspectTiMps("aklt", { maxBlock: 3 });
  assert.equal(akltInspect.physicalDim, 3);
  assert.equal(akltInspect.bondDim, 2);
  assert.equal(akltInspect.transferMatrix.hasUniqueDominant, true);
  assert.ok(
    akltInspect.transferMatrix.correlationLength !== null &&
      Math.abs(akltInspect.transferMatrix.correlationLength - 1 / Math.log(3)) < 1e-6,
  );
  assert.equal(akltInspect.injectivity.isInjective, true);
  assert.equal(akltInspect.injectivity.injectivityLength, 2);

  const ghzInspect = inspectTiMps("ghz", { maxBlock: 3 });
  assert.equal(ghzInspect.injectivity.isInjective, false);
  assert.equal(ghzInspect.transferMatrix.correlationLength, null);

  const akltParent = analyzeParentHamiltonian("aklt", { block: 2, sites: 4 });
  assert.equal(akltParent.isProjector, true);
  assert.equal(akltParent.isFrustrationFree, true);
  assert.equal(akltParent.periodicGroundDegeneracy, 1);
  assert.ok(akltParent.periodicSpectralGap > 0.2);
  assert.equal(akltParent.openGroundDegeneracy, 4);

  const akltSpt = analyzeSptPhase("aklt", { maxR: 5 });
  assert.equal(akltSpt.symmetryVerified, true);
  assert.equal(akltSpt.isNontrivialSpt, true);
  assert.ok(Math.abs(akltSpt.cocycleInvariant - -1.0) < 1e-8);
  assert.ok(Math.abs(akltSpt.stringOrder[4].value - 4 / 9) < 1e-8);
  assert.equal(akltSpt.isEntanglementSpectrumDegenerate, true);

  const dmrgAklt = runTwoSiteDmrg("aklt", { sites: 6, maxBond: 8, sweeps: 6, seed: 42 });
  assert.ok(Math.abs(dmrgAklt.groundEnergy) < 1e-8);
  assert.equal(dmrgAklt.isEntanglementSpectrumDegenerate, true);
});
