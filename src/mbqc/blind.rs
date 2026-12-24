//! Universal Blind Quantum Computation (UBQC Protocol 1) and Verifiable UBQC (VUBQC).
//!
//! Directly implements Protocols from Sorbonne / Kashefi lab study notes 04 & 05:
//! - **UBQC Protocol 1**: Alice prepares secretly rotated states $|+_{\theta_i}\rangle$
//!   with $\theta_i \in \{k\pi/4\}$, Bob entangles the resource graph via $CZ$, Alice masks
//!   corrected angles as $\delta_i = \phi'_i + \theta_i + \pi r_i$, and unmasks Bob's bit
//!   via $s_i = b_i \oplus r_i$. Numerically verifies both exact **correctness** (fidelity 1.0)
//!   and **information-theoretic blindness** ($\rho_{\text{Bob}|\delta} = \frac{1}{2}I$).
//! - **VUBQC Trap Verification**: Isolates trap qubits $|+_{\theta_t}\rangle$ using
//!   computational-basis dummy neighbors $|d_j\rangle \in \{|0\rangle, |1\rangle\}$, computes
//!   exact deterministic trap outcomes, and compares honest vs. cheating server detection rates.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::graph, mbqc::calculus, mbqc::simulator, qit::state, simulator::complex, simulator::sampler

use crate::ir::graph::Graph;
use crate::mbqc::calculus::{wrap_angle, Command, Pattern};
use crate::mbqc::simulator::{
    apply_cz, apply_hadamard, apply_pauli_x, apply_pauli_z, apply_z_rotation, extract_output_ket,
    ket_fidelity, project_xy_basis, verify_strong_determinism,
};
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use crate::simulator::sampler::Sampler;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Discrete 8-angle UBQC secret-rotation alphabet $\{0, \pi/4, \dots, 7\pi/4\}$.
const UBQC_ANGLE_STEPS: usize = 8;

/// Transcript and security proof summary from executing UBQC Protocol 1.
#[derive(Debug, Clone)]
pub struct UbqcReport {
    announced_angles: BTreeMap<usize, f64>,
    correctness_fidelity: f64,
    blindness_trace_distance_to_maximally_mixed: f64,
    output_ket: Vec<Complex>,
}

impl UbqcReport {
    /// Returns the classical measurement angles $\delta_i$ sent from Alice to Bob.
    ///
    /// @return Map from measured qubit index to announced angle $\delta_i \in [0, 2\pi)$.
    pub fn get_announced_angles(&self) -> &BTreeMap<usize, f64> {
        &self.announced_angles
    }

    /// Returns fidelity $|\langle \psi_{\text{ideal}} | \psi_{\text{UBQC}} \rangle|^2$ against unblinded MBQC.
    ///
    /// @return Correctness fidelity (1.0 for honest Bob).
    pub fn get_correctness_fidelity(&self) -> f64 {
        self.correctness_fidelity
    }

    /// Returns trace distance $D(\rho_{\text{Bob}|\delta}, \frac{1}{2}I)$ averaged over Alice's hidden pad $r \in \{0, 1\}$.
    ///
    /// Equals `0.0` by the information-theoretic blindness theorem (Note 04).
    ///
    /// @return Trace distance from the maximally mixed single-qubit state.
    pub fn get_blindness_trace_distance(&self) -> f64 {
        self.blindness_trace_distance_to_maximally_mixed
    }

    /// Returns Alice's unmasked final output statevector.
    ///
    /// @return Output ket slice.
    pub fn get_output_ket(&self) -> &[Complex] {
        &self.output_ket
    }
}

/// Summary of running `num_rounds` VUBQC trap-and-dummy verification rounds against Bob.
#[derive(Debug, Clone)]
pub struct VubqcReport {
    num_rounds: usize,
    traps_passed: usize,
    traps_failed: usize,
    accepted: bool,
    cheat_probability: f64,
}

impl VubqcReport {
    /// Returns total trap test rounds executed.
    ///
    /// @return Round count.
    pub fn get_num_rounds(&self) -> usize {
        self.num_rounds
    }

    /// Returns number of trap rounds matching Alice's deterministic prediction.
    ///
    /// @return Passed trap count.
    pub fn get_traps_passed(&self) -> usize {
        self.traps_passed
    }

    /// Returns number of trap rounds where Bob deviated from Alice's prediction.
    ///
    /// @return Failed trap count.
    pub fn get_traps_failed(&self) -> usize {
        self.traps_failed
    }

    /// Returns `true` iff all trap rounds passed (`traps_failed == 0`).
    ///
    /// @return Acceptance decision.
    pub fn is_accepted(&self) -> bool {
        self.accepted
    }

    /// Returns the configured cheating/deviation probability simulated for Bob.
    ///
    /// @return Cheat probability in `[0.0, 1.0]`.
    pub fn get_cheat_probability(&self) -> f64 {
        self.cheat_probability
    }
}

/// Executes UBQC Protocol 1 on a standardized NEMC `Pattern` and classical-or-quantum input state.
///
/// For quantum inputs, Alice applies a quantum one-time pad $Z(\theta_i)$ to every qubit $i \in V$,
/// Bob builds the graph state via $CZ$, Alice hides each measurement angle as
/// $\delta_i = \phi'_i + \theta_i + \pi r_i$, unmasks Bob's bit $s_i = b_i \oplus r_i$, and removes
/// the final $Z(-\theta_o)$ and Pauli byproduct corrections on output qubits $o \in O$.
///
/// @param pattern Standardized NEMC `Pattern`.
/// @param input_ket Normalized input ket of length $2^{|I|}$.
/// @param seed Deterministic PRNG seed for Alice's secret $(\theta_i, r_i)$ and Bob's measurement rolls.
/// @return `Ok(UbqcReport)` verifying exact correctness and blindness.
pub fn run_ubqc_protocol1(
    pattern: &Pattern,
    input_ket: &[Complex],
    seed: u64,
) -> Result<UbqcReport, String> {
    let std_pattern = if pattern.is_standardized() {
        pattern.clone()
    } else {
        pattern.standardize()?
    };
    let n = std_pattern.get_num_qubits();
    let expected_in_dim = 1usize << std_pattern.get_inputs().len();
    if input_ket.len() != expected_in_dim {
        return Err("Input ket length mismatch for UBQC Protocol 1".to_string());
    }

    let mut rng = Sampler::from_seed(seed);

    // 1. Alice samples secret rotations theta_i in {0, pi/4, ..., 7pi/4} and one-time pads r_i in {0, 1}.
    let mut thetas = vec![0.0f64; n];
    let mut r_pads = vec![0u8; n];
    for i in 0..n {
        let k = (rng.next_unit_f64() * (UBQC_ANGLE_STEPS as f64)).floor() as usize % UBQC_ANGLE_STEPS;
        thetas[i] = (k as f64) * (PI / 4.0);
        r_pads[i] = if rng.next_unit_f64() < 0.5 { 0 } else { 1 };
    }

    // 2. Load input state and prepare non-input qubits in |+_{theta_i}> = Z(theta_i)|+>.
    //    Also apply Z(theta_i) pad to input qubits (commutes with Bob's CZ layer!).
    let dim = 1usize << n;
    let mut state = vec![Complex::ZERO; dim];
    for (in_idx, &amp) in input_ket.iter().enumerate() {
        let mut full_idx = 0usize;
        for (bit_pos, &q) in std_pattern.get_inputs().iter().enumerate() {
            if ((in_idx >> bit_pos) & 1) != 0 {
                full_idx |= 1usize << q;
            }
        }
        state[full_idx] = amp;
    }

    for cmd in std_pattern.get_commands() {
        if let Command::Prep(q) = cmd {
            apply_hadamard(&mut state, *q);
        }
    }
    for (q, &theta) in thetas.iter().enumerate() {
        apply_z_rotation(&mut state, q, theta);
    }

    // 3. Bob applies CZ along every graph edge blindly.
    for cmd in std_pattern.get_commands() {
        if let Command::Entangle(a, b) = cmd {
            apply_cz(&mut state, *a, *b);
        }
    }

    // 4. Interactive blind measurement rounds.
    let mut unmasked_outcomes: BTreeMap<usize, u8> = BTreeMap::new();
    let mut announced_angles: BTreeMap<usize, f64> = BTreeMap::new();
    let mut max_blindness_dist = 0.0f64;

    for cmd in std_pattern.get_commands() {
        if let Command::Measure {
            qubit,
            angle,
            s_domain,
            t_domain,
        } = cmd
        {
            let s_a = signal_parity(s_domain, &unmasked_outcomes);
            let s_b = signal_parity(t_domain, &unmasked_outcomes);
            let phi_prime = (if s_a == 1 { -*angle } else { *angle }) + (s_b as f64) * PI;
            let delta = wrap_angle(phi_prime + thetas[*qubit] + (r_pads[*qubit] as f64) * PI);
            announced_angles.insert(*qubit, delta);

            // Numerically verify Bob's conditional state for fixed delta and unknown r in {0, 1}:
            // rho_Bob|delta = 0.5 |psi_0><psi_0| + 0.5 |psi_1><psi_1| == I/2 (Note 04 blindness proof).
            let beta = delta - phi_prime;
            let psi_0 = DensityMatrix::from_ket(&[
                Complex::new(FRAC_1_SQRT_2, 0.0),
                Complex::from_phase(beta).scale(FRAC_1_SQRT_2),
            ])?;
            let psi_1 = DensityMatrix::from_ket(&[
                Complex::new(FRAC_1_SQRT_2, 0.0),
                Complex::from_phase(beta).scale(-FRAC_1_SQRT_2),
            ])?;
            let bob_view = DensityMatrix::mixture(&[(0.5, psi_0), (0.5, psi_1)])?;
            let dist = bob_view.trace_distance(&DensityMatrix::maximally_mixed(2)?)?;
            if dist > max_blindness_dist {
                max_blindness_dist = dist;
            }

            // Bob measures in {|+_delta>, |-_delta>} and sends raw bit b_i to Alice.
            let mut probe = state.clone();
            let p0 = project_xy_basis(&mut probe, *qubit, delta, 0);
            let raw_b = if rng.next_unit_f64() < p0 { 0u8 } else { 1u8 };
            let _ = project_xy_basis(&mut state, *qubit, delta, raw_b);

            // Alice unmasks b_i using secret pad r_i.
            unmasked_outcomes.insert(*qubit, raw_b ^ r_pads[*qubit]);
        }
    }

    // 5. Alice removes her Z(theta_o) output pad and applies final Pauli byproduct corrections.
    for &out_q in std_pattern.get_outputs() {
        apply_z_rotation(&mut state, out_q, -thetas[out_q]);
    }
    for cmd in std_pattern.get_commands() {
        match cmd {
            Command::XCorrection { qubit, domain } => {
                if signal_parity(domain, &unmasked_outcomes) == 1 {
                    apply_pauli_x(&mut state, *qubit);
                }
            }
            Command::ZCorrection { qubit, domain } => {
                if signal_parity(domain, &unmasked_outcomes) == 1 {
                    apply_pauli_z(&mut state, *qubit);
                }
            }
            _ => {}
        }
    }

    let output_ket = extract_output_ket(&state, std_pattern.get_outputs());
    let ideal = verify_strong_determinism(&std_pattern, input_ket)?;
    let correctness_fidelity = ket_fidelity(ideal.get_output_ket(), &output_ket);

    Ok(UbqcReport {
        announced_angles,
        correctness_fidelity,
        blindness_trace_distance_to_maximally_mixed: max_blindness_dist,
        output_ket,
    })
}

/// Runs `num_rounds` VUBQC trap-and-dummy test rounds on `graph` with a designated `trap_vertex`.
///
/// Every neighbor of `trap_vertex` is prepared as a dummy computational-basis state $|d_j\rangle \in \{|0\rangle, |1\rangle\}$,
/// isolating the trap $|+_{\theta_t}\rangle$ from entanglement so an honest server always produces
/// Bob outcome $b_t = r_t$ when measuring at $\delta_t = \theta_t + \pi(r_t \oplus \bigoplus_{j \in N(t)} d_j)$.
/// A cheating server applies a Pauli-Z deviation to the trap qubit with probability `cheat_probability`.
///
/// @param graph Resource graph (e.g., brickwork or cluster graph).
/// @param trap_vertex Vertex index chosen as the hidden trap qubit.
/// @param num_rounds Number of independent test rounds $k$.
/// @param cheat_probability Probability in `[0.0, 1.0]` that Bob flips the trap phase per round.
/// @param seed Deterministic PRNG seed.
/// @return `Ok(VubqcReport)` reporting passed/failed trap counts and acceptance verdict.
pub fn run_vubqc_verification(
    graph: &Graph,
    trap_vertex: usize,
    num_rounds: usize,
    cheat_probability: f64,
    seed: u64,
) -> Result<VubqcReport, String> {
    let n = graph.get_num_vertices();
    if trap_vertex >= n {
        return Err(format!(
            "Trap vertex {} out of bounds for graph with {} vertices",
            trap_vertex, n
        ));
    }
    if !(0.0..=1.0).contains(&cheat_probability) {
        return Err(format!(
            "cheat_probability must lie in [0, 1], got {}",
            cheat_probability
        ));
    }

    let mut rng = Sampler::from_seed(seed);
    let neighbors = graph.get_neighbors(trap_vertex);
    let local_dim = 1usize << (neighbors.len() + 1);

    let mut traps_passed = 0usize;
    let mut traps_failed = 0usize;

    for _ in 0..num_rounds {
        // Sample trap secret angle theta_t, pad r_t, and dummy bit values d_j for all neighbors of trap.
        let k = (rng.next_unit_f64() * (UBQC_ANGLE_STEPS as f64)).floor() as usize % UBQC_ANGLE_STEPS;
        let theta_t = (k as f64) * (PI / 4.0);
        let r_t = if rng.next_unit_f64() < 0.5 { 0u8 } else { 1u8 };
        let mut dummy_bits = Vec::with_capacity(neighbors.len());
        let mut dummy_parity = 0u8;
        for _ in neighbors {
            let d = if rng.next_unit_f64() < 0.5 { 0u8 } else { 1u8 };
            dummy_bits.push(d);
            dummy_parity ^= d;
        }

        // Simulate local star subsystem: qubit 0 is trap, qubits 1..=deg(trap) are dummy neighbors.
        let mut state = vec![Complex::ZERO; local_dim];
        state[0] = Complex::ONE;
        apply_hadamard(&mut state, 0);
        apply_z_rotation(&mut state, 0, theta_t);
        for (idx, &d) in dummy_bits.iter().enumerate() {
            if d == 1 {
                apply_pauli_x(&mut state, idx + 1);
            }
        }

        // Bob entangles trap (0) with all dummy neighbors (1..=deg).
        for idx in 0..neighbors.len() {
            apply_cz(&mut state, 0, idx + 1);
        }

        // Malicious Bob optionally injects a Pauli-Z phase attack on the trap qubit.
        if cheat_probability > 0.0 && rng.next_unit_f64() < cheat_probability {
            apply_pauli_z(&mut state, 0);
        }

        // Alice sends delta_t = theta_t + pi * (r_t XOR sum_{j in N(t)} d_j).
        let delta_t = wrap_angle(theta_t + ((r_t ^ dummy_parity) as f64) * PI);
        let mut probe = state.clone();
        let p0 = project_xy_basis(&mut probe, 0, delta_t, 0);
        let bob_bit = if rng.next_unit_f64() < p0 { 0u8 } else { 1u8 };

        // Honest Bob ALWAYS returns bob_bit == r_t deterministically (p = 1.0).
        if bob_bit == r_t {
            traps_passed += 1;
        } else {
            traps_failed += 1;
        }
    }

    Ok(VubqcReport {
        num_rounds,
        traps_passed,
        traps_failed,
        accepted: traps_failed == 0,
        cheat_probability,
    })
}

/// Computes signal parity over `domain` from recorded unmasked outcome bits.
///
/// @param domain Signal qubit indices.
/// @param outcomes Unmasked outcome map.
/// @return Parity bit `0` or `1`.
fn signal_parity(domain: &BTreeSet<usize>, outcomes: &BTreeMap<usize, u8>) -> u8 {
    let mut acc = 0u8;
    for q in domain {
        acc ^= outcomes.get(q).copied().unwrap_or(0);
    }
    acc
}
