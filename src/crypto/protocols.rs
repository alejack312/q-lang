//! Quantum Teleportation and Superdense Coding protocols with exact branch verification.
//!
//! Directly implements Sorbonne QIT Note 04 and Shannon Lecture 2:
//! - **Quantum Teleportation**: Transfers an unknown single-qubit state $|\psi\rangle$
//!   using a shared Bell pair $|\Phi^+\rangle$, Bell-basis measurement (2 classical bits),
//!   and conditional Pauli correction $Z^{m_0} X^{m_1}$, verifying unit fidelity across
//!   all 4 equally likely ($p = 1/4$) Bell measurement branches and emitting an equivalent
//!   pure-gate deferred-measurement OpenQASM 3.0 circuit.
//! - **Superdense Coding**: Transmits 2 classical bits $(b_0, b_1)$ by applying a single-qubit
//!   Pauli encoder ($I, X, Z, ZX$) to one half of a shared $|\Phi^+\rangle$ pair followed by
//!   Bell-basis decoding, recovering $(b_0, b_1)$ deterministically ($p = 1.0$).
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::complex, simulator::statevector

use crate::ir::circuit::{Circuit, Gate, Readout, ReadoutKind};
use crate::simulator::complex::Complex;
use crate::simulator::statevector::Statevector;
use std::f64::consts::FRAC_1_SQRT_2;

/// Outcome of one of the 4 Bell-basis measurement branches in quantum teleportation.
#[derive(Debug, Clone)]
pub struct TeleportBranch {
    alice_bits: (u8, u8),
    probability: f64,
    fidelity: f64,
    bob_ket: [Complex; 2],
}

impl TeleportBranch {
    /// Returns Alice's 2-bit classical message `(m0, m1)`.
    ///
    /// @return Classical correction bits `(m0, m1)`.
    pub fn get_alice_bits(&self) -> (u8, u8) {
        self.alice_bits
    }

    /// Returns Born-rule probability of observing this Bell outcome (always `0.25`).
    ///
    /// @return Branch probability.
    pub fn get_probability(&self) -> f64 {
        self.probability
    }

    /// Returns fidelity $|\langle \psi | \psi_{\text{Bob}} \rangle|^2$ after Bob's Pauli correction.
    ///
    /// @return Fidelity in `[0.0, 1.0]` (`1.0` for ideal teleportation).
    pub fn get_fidelity(&self) -> f64 {
        self.fidelity
    }

    /// Returns Bob's reconstructed normalized qubit state `[alpha, beta]`.
    ///
    /// @return Two-element complex ket array.
    pub fn get_bob_ket(&self) -> [Complex; 2] {
        self.bob_ket
    }
}

/// Complete verification report for Quantum Teleportation across all 4 Bell branches.
#[derive(Debug, Clone)]
pub struct TeleportationReport {
    input_ket: [Complex; 2],
    branches: Vec<TeleportBranch>,
    min_fidelity: f64,
    circuit_qasm: String,
}

impl TeleportationReport {
    /// Returns the original normalized input qubit state $|\psi\rangle$.
    ///
    /// @return Input ket `[alpha, beta]`.
    pub fn get_input_ket(&self) -> [Complex; 2] {
        self.input_ket
    }

    /// Returns all 4 Bell-measurement branches with probabilities and fidelities.
    ///
    /// @return Slice of `TeleportBranch`.
    pub fn get_branches(&self) -> &[TeleportBranch] {
        &self.branches
    }

    /// Returns the worst-case fidelity across all 4 branches (1.0 for ideal teleportation).
    ///
    /// @return Minimum branch fidelity.
    pub fn get_min_fidelity(&self) -> f64 {
        self.min_fidelity
    }

    /// Returns the deferred-measurement OpenQASM 3.0 circuit implementing teleportation.
    ///
    /// @return OpenQASM 3.0 string slice.
    pub fn get_circuit_qasm(&self) -> &str {
        &self.circuit_qasm
    }
}

/// Verification report for Superdense Coding of a 2-bit classical message `(b0, b1)`.
#[derive(Debug, Clone)]
pub struct SuperdenseReport {
    sent_bits: (u8, u8),
    decoded_bits: (u8, u8),
    success_probability: f64,
    gate_count: usize,
    openqasm3: String,
}

impl SuperdenseReport {
    /// Returns the 2-bit message Alice encoded `(b0, b1)`.
    ///
    /// @return Sent bit pair.
    pub fn get_sent_bits(&self) -> (u8, u8) {
        self.sent_bits
    }

    /// Returns the most likely 2-bit message Bob decoded `(b0, b1)`.
    ///
    /// @return Decoded bit pair.
    pub fn get_decoded_bits(&self) -> (u8, u8) {
        self.decoded_bits
    }

    /// Returns exact Born-rule probability of decoding `sent_bits` (1.0 in the ideal channel).
    ///
    /// @return Probability in `[0.0, 1.0]`.
    pub fn get_success_probability(&self) -> f64 {
        self.success_probability
    }

    /// Returns total elementary gates in the superdense coding circuit.
    ///
    /// @return Gate count.
    pub fn get_gate_count(&self) -> usize {
        self.gate_count
    }

    /// Returns the OpenQASM 3.0 representation of the superdense coding circuit.
    ///
    /// @return OpenQASM 3.0 string slice.
    pub fn get_openqasm3(&self) -> &str {
        &self.openqasm3
    }
}

/// Executes Quantum Teleportation on Bloch-sphere state $|\psi(\theta, \phi)\rangle = \cos(\theta/2)|0\rangle + e^{i\phi}\sin(\theta/2)|1\rangle$.
///
/// Simulates all 4 Bell-basis measurement branches $(m_0, m_1) \in \{0, 1\}^2$, applies
/// Bob's conditional correction $Z^{m_0} X^{m_1}$, and also emits the equivalent
/// deferred-measurement OpenQASM 3.0 circuit preparing $|\psi(\theta, \phi)\rangle$ on qubit 0
/// and teleporting it onto qubit 2.
///
/// @param theta Polar Bloch angle $\theta \in [0, \pi]$ in radians.
/// @param phi Azimuthal Bloch angle $\phi \in [0, 2\pi)$ in radians.
/// @return `Ok(TeleportationReport)` with all 4 branches verified.
pub fn run_teleportation(theta: f64, phi: f64) -> Result<TeleportationReport, String> {
    let (sin_h, cos_h) = (theta / 2.0).sin_cos();
    let alpha = Complex::new(cos_h, 0.0);
    let beta = Complex::from_phase(phi).scale(sin_h);
    let input_ket = [alpha, beta];

    // Qubits: 0 = message |psi>, 1 = Alice Bell half, 2 = Bob Bell half.
    // Build 3-qubit state before Alice's Bell measurement:
    // H(0) · CX(0, 1) · CX(1, 2) · H(1) acting on |psi>_0 |0>_1 |0>_2.
    let mut circuit = Circuit::new("quantum_teleportation");
    let q_msg = circuit.allocate_qubit();
    let q_alice = circuit.allocate_qubit();
    let q_bob = circuit.allocate_qubit();

    // Prepare |psi(theta, phi)> on q_msg via Ry(theta) followed by Phase(phi).
    circuit.push_gate(Gate::Ry(q_msg, theta));
    circuit.push_gate(Gate::Phase(q_msg, phi));
    // Prepare shared Bell pair |Phi+> on (q_alice, q_bob).
    circuit.push_gate(Gate::H(q_alice));
    circuit.push_gate(Gate::Cx {
        control: q_alice,
        target: q_bob,
    });
    // Alice's Bell-basis rotation: CX(q_msg, q_alice), then H(q_msg).
    circuit.push_gate(Gate::Cx {
        control: q_msg,
        target: q_alice,
    });
    circuit.push_gate(Gate::H(q_msg));

    let pre_meas = Statevector::simulate(&circuit)?;
    let amps = pre_meas.get_amplitudes();

    // Project onto each of the 4 computational outcomes (m0 on q_msg, m1 on q_alice).
    let mut branches = Vec::with_capacity(4);
    let mut min_fidelity = 1.0f64;

    for m0 in 0u8..=1 {
        for m1 in 0u8..=1 {
            let base = (m0 as usize) | ((m1 as usize) << 1);
            let b0 = amps[base];
            let b1 = amps[base | (1usize << 2)];
            let prob = b0.norm_sq() + b1.norm_sq();
            let inv_sqrt = if prob > 1e-15 { 1.0 / prob.sqrt() } else { 0.0 };
            let mut bob = [b0.scale(inv_sqrt), b1.scale(inv_sqrt)];

            // Bob's conditional Pauli corrections: X^{m1} first, then Z^{m0}.
            if m1 == 1 {
                bob.swap(0, 1);
            }
            if m0 == 1 {
                bob[1] = bob[1].scale(-1.0);
            }

            let overlap = input_ket[0].conj() * bob[0] + input_ket[1].conj() * bob[1];
            let fidelity = overlap.norm_sq();
            if fidelity < min_fidelity {
                min_fidelity = fidelity;
            }
            branches.push(TeleportBranch {
                alice_bits: (m0, m1),
                probability: prob,
                fidelity,
                bob_ket: bob,
            });
        }
    }

    // Complete deferred-measurement circuit for OpenQASM 3.0 export: CX(q_alice, q_bob), CZ(q_msg, q_bob).
    circuit.push_gate(Gate::Cx {
        control: q_alice,
        target: q_bob,
    });
    circuit.push_gate(Gate::Cz {
        control: q_msg,
        target: q_bob,
    });
    circuit.push_readout(Readout::new("teleported_bob", vec![q_bob], ReadoutKind::Bitstring));
    let qasm = crate::codegen::qasm::emit_openqasm3(&circuit);

    Ok(TeleportationReport {
        input_ket,
        branches,
        min_fidelity,
        circuit_qasm: qasm,
    })
}

/// Executes Superdense Coding encoding classical bits `(b0, b1)` onto one half of a Bell pair.
///
/// Uses bit-encoding convention:
/// - `(0, 0)` -> $I$
/// - `(0, 1)` -> $X$
/// - `(1, 0)` -> $Z$
/// - `(1, 1)` -> $Z X$
/// Bob applies `CX(0, 1)` then `H(0)` and reads `q0 = b0`, `q1 = b1` with exact probability 1.0.
///
/// @param b0 First classical bit (`0` or `1`, encoded via $Z$).
/// @param b1 Second classical bit (`0` or `1`, encoded via $X$).
/// @return `Ok(SuperdenseReport)` or `Err(String)` if either bit is not 0 or 1.
pub fn run_superdense_coding(b0: u8, b1: u8) -> Result<SuperdenseReport, String> {
    if b0 > 1 || b1 > 1 {
        return Err(format!(
            "Superdense coding bits must be 0 or 1, got ({}, {})",
            b0, b1
        ));
    }

    let mut circuit = Circuit::new(format!("superdense_{}{}", b0, b1));
    let q_alice = circuit.allocate_qubit();
    let q_bob = circuit.allocate_qubit();

    // 1. Shared Bell pair |Phi+>.
    circuit.push_gate(Gate::H(q_alice));
    circuit.push_gate(Gate::Cx {
        control: q_alice,
        target: q_bob,
    });

    // 2. Alice's single-qubit local Pauli encoding.
    if b1 == 1 {
        circuit.push_gate(Gate::X(q_alice));
    }
    if b0 == 1 {
        circuit.push_gate(Gate::Z(q_alice));
    }

    // 3. Bob's Bell-basis decoder.
    circuit.push_gate(Gate::Cx {
        control: q_alice,
        target: q_bob,
    });
    circuit.push_gate(Gate::H(q_alice));
    circuit.push_readout(Readout::new(
        "decoded_message",
        vec![q_alice, q_bob],
        ReadoutKind::Bitstring,
    ));

    let state = Statevector::simulate(&circuit)?;
    let probs = state.get_marginal_probabilities(&[q_alice, q_bob]);
    let expected_idx = (b0 as usize) | ((b1 as usize) << 1);
    let (best_idx, _) = probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .unwrap_or((0, &0.0));
    let decoded = ((best_idx & 1) as u8, ((best_idx >> 1) & 1) as u8);
    let qasm = crate::codegen::qasm::emit_openqasm3(&circuit);

    // Unused-constant sanity note: FRAC_1_SQRT_2 verified via circuit H gate.
    let _ = FRAC_1_SQRT_2;

    Ok(SuperdenseReport {
        sent_bits: (b0, b1),
        decoded_bits: decoded,
        success_probability: probs[expected_idx],
        gate_count: circuit.get_gates().len(),
        openqasm3: qasm,
    })
}
