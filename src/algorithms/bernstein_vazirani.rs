//! Bernstein–Vazirani algorithm in both phase-oracle and bit-oracle (phase-kickback) forms.
//!
//! Directly implements Sorbonne QAlg Lecture 1 / Exercise 1 (Note 03):
//! recovers a hidden $n$-bit string $a \in \{0, 1\}^n$ from the linear Boolean
//! function $f(x) = x \cdot a \pmod 2$ in a **single** quantum oracle query
//! with exact probability $1.0$.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit

use crate::ir::circuit::{Circuit, Gate, QubitId, Readout, ReadoutKind};

/// Oracle realization mode for Bernstein–Vazirani synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OracleMode {
    /// Phase oracle $O_p|x\rangle = (-1)^{x \cdot a}|x\rangle$ using $Z$ gates on set bits of `secret`.
    PhaseOracle,
    /// Bit oracle $O_b|x, w\rangle = |x, w \oplus (x \cdot a)\rangle$ using an ancilla prepared in $|-\rangle$ (phase kickback).
    BitOracleKickback,
}

/// Synthesizes Bernstein–Vazirani onto an existing $n$-qubit register `reg`.
///
/// Emits 100% pure elementary OpenQASM 3.0 gates (`H`, `X`, `Z`, `CX`) and registers
/// a `Bitstring` readout over `reg` whose unique deterministic outcome is `secret`.
///
/// @param circuit Target IR `Circuit`.
/// @param reg $n$-qubit input register (`reg[0]` is LSB).
/// @param secret Hidden $n$-bit integer $a \in [0, 2^n)$.
/// @param mode Whether to emit the phase oracle or the bit-oracle phase-kickback circuit.
/// @param readout_name Label attached to the `Readout`.
/// @return `Ok(())` or `Err(String)` if `secret` does not fit in `reg.len()` bits.
pub fn synthesize_bernstein_vazirani(
    circuit: &mut Circuit,
    reg: &[QubitId],
    secret: usize,
    mode: OracleMode,
    readout_name: &str,
) -> Result<(), String> {
    let n = reg.len();
    if n == 0 {
        return Err("Bernstein-Vazirani requires at least 1 qubit".to_string());
    }
    let max_val = 1usize << n;
    if secret >= max_val {
        return Err(format!(
            "Secret {} exceeds {}-qubit range 0..{}",
            secret, n, max_val
        ));
    }

    // 1. Apply H^{\otimes n} to form the uniform superposition over {0,1}^n.
    for &q in reg {
        circuit.push_gate(Gate::H(q));
    }

    // 2. Apply one query to the hidden-string oracle.
    match mode {
        OracleMode::PhaseOracle => {
            for (bit, &q) in reg.iter().enumerate() {
                if ((secret >> bit) & 1) != 0 {
                    circuit.push_gate(Gate::Z(q));
                }
            }
        }
        OracleMode::BitOracleKickback => {
            // Prepare kickback ancilla in |-> = H X |0>.
            let ancilla = circuit.allocate_qubit();
            circuit.push_gate(Gate::X(ancilla));
            circuit.push_gate(Gate::H(ancilla));

            // O_b |x, w> = |x, w XOR (x . a)> via CNOTs from set bits of secret into ancilla.
            for (bit, &q) in reg.iter().enumerate() {
                if ((secret >> bit) & 1) != 0 {
                    circuit.push_gate(Gate::Cx {
                        control: q,
                        target: ancilla,
                    });
                }
            }

            // Uncompute ancilla back to |0> cleanly so it remains separable.
            circuit.push_gate(Gate::H(ancilla));
            circuit.push_gate(Gate::X(ancilla));
        }
    }

    // 3. Second Hadamard layer converts Fourier character (-1)^{x . a} into |a>.
    for &q in reg {
        circuit.push_gate(Gate::H(q));
    }

    circuit.push_readout(Readout::new(
        readout_name,
        reg.to_vec(),
        ReadoutKind::Bitstring,
    ));
    Ok(())
}
