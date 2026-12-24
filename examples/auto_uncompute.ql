// Silq-style automatic uncomputation with `qfree`, `mfree`, and `const` borrowing.
// Demonstrates multi-input reversible AND oracles, phase-kickback with chained
// ancillas, and nested `qfree` calls that automatically disentangle every local
// ancilla back to |0> at scope exit.

qfree circuit andOracle(const a: Qubit, const b: Qubit, target: Qubit) {
    let tmp: Qubit = Qubit();
    ccx(a, b, tmp);
    cx(tmp, target);
    // `tmp` exits scope unmeasured -> automatically uncomputed via ccx(a, b, tmp).
}

mfree circuit phaseFlipAnd(const a: Qubit, const b: Qubit) {
    let tmp: Qubit = Qubit();
    ccx(a, b, tmp);
    tmp.z();
    // Diagonal Z preserves computational basis -> `tmp` uncomputes cleanly back to |0>,
    // kicking back a -1 phase exclusively onto |11>.
}

mfree circuit phaseFlipAnd3(const a: Qubit, const b: Qubit, const c: Qubit) {
    let tmp1: Qubit = Qubit();
    let tmp2: Qubit = Qubit();
    andOracle(a, b, tmp1);
    ccx(tmp1, c, tmp2);
    tmp2.z();
    // LIFO uncomputation restores `tmp2`, then `tmp1` (via adjoint of `andOracle`).
}

// 1. Verify 2-qubit Grover search for |11> using `phaseFlipAnd` (1 iteration -> P(11) = 1.0)
let q0: Qubit = Qubit();
let q1: Qubit = Qubit();
q0.h();
q1.h();
phaseFlipAnd(q0, q1);
// 2-qubit Grover diffuser: H -> X -> CZ -> X -> H
q0.h();
q1.h();
q0.x();
q1.x();
cz(q0, q1);
q0.x();
q1.x();
q0.h();
q1.h();
let grover_two: Measurement = measure(q0, q1);

// 2. Compute 3-input reversible AND oracle on |111> -> target flips to |1>
let x0: Qubit = Qubit();
let x1: Qubit = Qubit();
let x2: Qubit = Qubit();
let out: Qubit = Qubit();
x0.x();
x1.x();
x2.x();
let mid: Qubit = Qubit();
andOracle(x0, x1, mid);
andOracle(mid, x2, out);
phaseFlipAnd3(x0, x1, x2);
let and_out: Measurement = measure(out);
