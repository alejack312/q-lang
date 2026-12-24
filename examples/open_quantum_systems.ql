// First-class Open Quantum Systems in q-lang (.ql):
// DensityMatrix, Channel, POVM, and noisy circuit simulation.

let depol: Channel = Channel.depolarizing(0.15);
let damp: Channel = Channel.amplitudeDamping(0.2);
let usd: POVM = POVM.usdZeroVsPlus();

// Compile-time QIT analysis of a noisy Bell state
let bell: DensityMatrix = DensityMatrix.bellPhiPlus();
let noisy_bell_dm: DensityMatrix = bell.apply(depol.tensor(damp));
let still_entangled: Bool = !noisy_bell_dm.isPpt(2, 2);

// Noisy 2-qubit Bell circuit guarded by compile-time entanglement verification
let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
h(q0);
cx(q0, q1);
if (still_entangled) {
    depol.apply(q0);
    damp.apply(q1);
}
let noisy_bell: Measurement = measure(q0, q1);

// Generalized 3-outcome Unambiguous State Discrimination (USD) POVM on |+>
let probe: Qubit = Qubit();
h(probe);
let usd_plus: Measurement = probe.measurePovm(usd);
