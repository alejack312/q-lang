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
import test from "node:test";
import {
  checkSource,
  DensityMatrix,
  Graph,
  QuantumChannel,
  QuantumRegister,
  quantumSpace,
  unambiguousStateDiscrimination,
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
