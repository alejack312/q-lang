// Hardware-efficient variational ansatz for hybrid VQE / QAOA loops.
// Compiled, optimized, and hardware-routed ONCE symbolically; bound to fresh
// variational parameter vectors at every classical optimizer iteration.

param theta[4];

let q = QRegister(4);

// Layer 1: parameterized single-qubit Y rotations
for i in 0..4 {
    ry(q[i], theta[i]);
}

// Entangling ladder across nearest-neighbor pairs
for i in 0..3 {
    cx(q[i], q[i + 1]);
}

// Layer 2: affine-scaled Z phase rotations + closing entangler
for i in 0..4 {
    rz(q[i], 2.0 * theta[i] + pi / 4.0);
}
cx(q[3], q[0]);

// Layer 3: final mixing rotations
for i in 0..4 {
    ry(q[i], theta[i] - theta[(i + 1) % 4] / 2.0);
}

let readout = q.measureAll();
