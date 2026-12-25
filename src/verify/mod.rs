//! Symbolic circuit equivalence verification via CHP stabilizer RREF and ZX-calculus.
//!
//! Breaks the exponential $2^n$ statevector verification wall by verifying unitary and
//! hardware-routed circuit equivalence symbolically in polynomial time for Clifford circuits
//! (exact Aaronson–Gottesman CHP completeness) and via confluent graph-like ZX-calculus
//! rewriting (local complementation, pivoting, gadgetization, and phase-gadget fusion)
//! for arbitrary non-Clifford circuits at 50–100+ qubits.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends verify::zx

pub mod zx;
