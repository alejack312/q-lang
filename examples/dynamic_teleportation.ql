// Dynamic mid-circuit measurement feedback: Quantum Teleportation with qubit reset & reuse.
//
// Prepares |psi> = Ry(theta)|0> on Alice's payload qubit q0, entangles a Bell pair
// across (q1, q2), performs a Bell-basis measurement into classical runtime bits
// (b0, b1: Bit), applies real-time Pauli corrections on Bob's qubit q2, resets and
// reuses q0, and uncomputes Ry(-theta) on q2 to verify teleportation fidelity = 1.0.

let theta: Float = 1.15;

let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
let q2: Qubit = Qubit();

// Prepare arbitrary single-qubit state |psi> = Ry(theta)|0> on q0.
q0.ry(theta);

// Create maximally entangled Bell pair |Phi+> on (q1, q2).
q1.h();
q1.cx(q2);

// Bell-basis measurement on Alice's qubits (q0, q1) into runtime classical bits.
q0.cx(q1);
q0.h();
let b0: Bit = q0.measureBit();
let b1: Bit = q1.measureBit();

// Real-time classical feed-forward Pauli corrections on Bob's qubit q2.
if (b1 == 1) {
    q2.x();
}
if (b0 == 1) {
    q2.z();
}

// Active mid-circuit reset restores measured q0 to |0> so it can be reused safely.
q0.reset();
q0.x();

// Verify q2 holds |psi> = Ry(theta)|0> by applying inverse Ry(-theta) -> |0> with probability 1.0.
q2.ry(-theta);

let teleport_verified: Measurement = q2.measure();
let reused_q0: Measurement = q0.measure();
