//! Exact branch-complete Measurement-Based Quantum Computing (MBQC) simulator.
//!
//! Executes Measurement Calculus `Pattern`s over arbitrary quantum input states,
//! evaluates equatorial XY-plane projections $\{\langle +_\alpha|, \langle -_\alpha|\}$
//! with classical feed-forward, verifies **strong determinism** across all $2^m$
//! measurement outcome branches, and extracts the logical unitary operator implemented
//! by any deterministic pattern.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends mbqc::calculus, qit::matrix, simulator::complex

use crate::mbqc::calculus::{Command, Pattern};
use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Result of executing one specific measurement outcome branch $s \in \{0, 1\}^m$.
#[derive(Debug, Clone)]
pub struct BranchOutcome {
    outcomes: BTreeMap<usize, u8>,
    probability: f64,
    output_ket: Vec<Complex>,
}

impl BranchOutcome {
    /// Returns the map from measured qubit index to classical bit outcome `0` or `1`.
    ///
    /// @return Reference to outcome map.
    pub fn get_outcomes(&self) -> &BTreeMap<usize, u8> {
        &self.outcomes
    }

    /// Returns the Born-rule probability $p(s)$ of observing this measurement branch.
    ///
    /// @return Probability in `[0.0, 1.0]`.
    pub fn get_probability(&self) -> f64 {
        self.probability
    }

    /// Returns the normalized logical output statevector on `pattern.get_outputs()`.
    ///
    /// @return Output ket slice of length $2^{|O|}$.
    pub fn get_output_ket(&self) -> &[Complex] {
        &self.output_ket
    }
}

/// Summary proving whether a `Pattern` is strongly deterministic across all $2^m$ branches.
#[derive(Debug, Clone)]
pub struct DeterminismReport {
    total_branches: usize,
    total_probability: f64,
    min_branch_fidelity: f64,
    is_strongly_deterministic: bool,
    output_ket: Vec<Complex>,
}

impl DeterminismReport {
    /// Returns the number of explored outcome branches ($2^m$).
    ///
    /// @return Branch count.
    pub fn get_total_branches(&self) -> usize {
        self.total_branches
    }

    /// Returns the summed probability across all branches (must equal 1.0).
    ///
    /// @return Total probability.
    pub fn get_total_probability(&self) -> f64 {
        self.total_probability
    }

    /// Returns the worst-case fidelity $|\langle \psi_{\text{ref}} | \psi_s \rangle|^2$ across all branches.
    ///
    /// @return Minimum branch fidelity in `[0.0, 1.0]`.
    pub fn get_min_branch_fidelity(&self) -> f64 {
        self.min_branch_fidelity
    }

    /// Returns `true` iff every non-zero branch outputs the identical logical state up to global phase.
    ///
    /// @return Strong determinism boolean.
    pub fn is_strongly_deterministic(&self) -> bool {
        self.is_strongly_deterministic
    }

    /// Returns the canonical normalized output statevector produced by the pattern.
    ///
    /// @return Reference to output ket slice.
    pub fn get_output_ket(&self) -> &[Complex] {
        &self.output_ket
    }
}

/// Executes one forced measurement branch of `pattern` on `input_ket`.
///
/// @param pattern Well-formed Measurement Calculus `Pattern`.
/// @param input_ket Normalized statevector of length $2^{|I|}$ (`inputs[0]` is LSB).
/// @param forced_outcomes Map assigning `0` or `1` to every measured qubit in `pattern`.
/// @return `Ok(BranchOutcome)` with branch probability and normalized output ket on `O`.
pub fn simulate_branch(
    pattern: &Pattern,
    input_ket: &[Complex],
    forced_outcomes: &BTreeMap<usize, u8>,
) -> Result<BranchOutcome, String> {
    pattern.check_well_formed()?;
    let n = pattern.get_num_qubits();
    let expected_in_dim = 1usize << pattern.get_inputs().len();
    if input_ket.len() != expected_in_dim {
        return Err(format!(
            "Input ket length {} does not match 2^|I| = {}",
            input_ket.len(),
            expected_in_dim
        ));
    }

    // Initialize full 2^n statevector with input qubits loaded into pattern.get_inputs() and all other qubits in |0>.
    let dim = 1usize << n;
    let mut state = vec![Complex::ZERO; dim];
    for (in_idx, &amp) in input_ket.iter().enumerate() {
        if amp == Complex::ZERO {
            continue;
        }
        let mut full_idx = 0usize;
        for (bit_pos, &q) in pattern.get_inputs().iter().enumerate() {
            if ((in_idx >> bit_pos) & 1) != 0 {
                full_idx |= 1usize << q;
            }
        }
        state[full_idx] = amp;
    }

    let mut recorded: BTreeMap<usize, u8> = BTreeMap::new();
    let mut branch_prob = 1.0f64;

    for cmd in pattern.get_commands() {
        match cmd {
            Command::Prep(q) => apply_hadamard(&mut state, *q),
            Command::Entangle(a, b) => apply_cz(&mut state, *a, *b),
            Command::Measure {
                qubit,
                angle,
                s_domain,
                t_domain,
            } => {
                let s_parity = domain_parity(s_domain, &recorded);
                let t_parity = domain_parity(t_domain, &recorded);
                let effective_angle =
                    (if s_parity == 1 { -*angle } else { *angle }) + (t_parity as f64) * PI;
                let outcome = *forced_outcomes.get(qubit).ok_or_else(|| {
                    format!("Missing forced outcome for measured qubit {}", qubit)
                })?;
                let p_step = project_xy_basis(&mut state, *qubit, effective_angle, outcome);
                branch_prob *= p_step;
                recorded.insert(*qubit, outcome);
            }
            Command::XCorrection { qubit, domain } => {
                if domain_parity(domain, &recorded) == 1 {
                    apply_pauli_x(&mut state, *qubit);
                }
            }
            Command::ZCorrection { qubit, domain } => {
                if domain_parity(domain, &recorded) == 1 {
                    apply_pauli_z(&mut state, *qubit);
                }
            }
        }
    }

    let output_ket = extract_output_ket(&state, pattern.get_outputs());
    Ok(BranchOutcome {
        outcomes: recorded,
        probability: branch_prob,
        output_ket,
    })
}

/// Enumerates all $2^m$ measurement outcome branches to verify strong determinism on `input_ket`.
///
/// @param pattern Well-formed `Pattern` with $m = |V \setminus O|$ measured qubits.
/// @param input_ket Normalized input statevector of length $2^{|I|}$.
/// @return `Ok(DeterminismReport)` summarizing probabilities and worst-case fidelity across branches.
pub fn verify_strong_determinism(
    pattern: &Pattern,
    input_ket: &[Complex],
) -> Result<DeterminismReport, String> {
    pattern.check_well_formed()?;
    let measured_qubits: Vec<usize> = pattern
        .get_commands()
        .iter()
        .filter_map(|cmd| match cmd {
            Command::Measure { qubit, .. } => Some(*qubit),
            _ => None,
        })
        .collect();

    let total_branches = 1usize << measured_qubits.len();
    let mut total_prob = 0.0f64;
    let mut reference_ket: Option<Vec<Complex>> = None;
    let mut min_fidelity = 1.0f64;

    for mask in 0..total_branches {
        let mut forced = BTreeMap::new();
        for (bit, &q) in measured_qubits.iter().enumerate() {
            forced.insert(q, ((mask >> bit) & 1) as u8);
        }
        let branch = simulate_branch(pattern, input_ket, &forced)?;
        total_prob += branch.probability;
        if branch.probability <= 1e-12 {
            continue;
        }
        if let Some(ref_ket) = &reference_ket {
            let fid = ket_fidelity(ref_ket, &branch.output_ket);
            if fid < min_fidelity {
                min_fidelity = fid;
            }
        } else {
            reference_ket = Some(branch.output_ket);
        }
    }

    let output_ket = reference_ket.unwrap_or_default();
    let is_deterministic = (total_prob - 1.0).abs() < 1e-9 && (1.0 - min_fidelity).abs() < 1e-9;
    Ok(DeterminismReport {
        total_branches,
        total_probability: total_prob,
        min_branch_fidelity: min_fidelity,
        is_strongly_deterministic: is_deterministic,
        output_ket,
    })
}

/// Extracts the $2^{|O|} \times 2^{|I|}$ linear operator implemented by a deterministic `Pattern`
/// using the all-zero outcome branch (verifying strong determinism on every computational basis input).
///
/// @param pattern Strongly deterministic `Pattern`.
/// @return `Ok(Matrix)` representing the logical unitary up to a single global phase.
pub fn extract_logical_unitary(pattern: &Pattern) -> Result<Matrix, String> {
    let in_dim = 1usize << pattern.get_inputs().len();
    let out_dim = 1usize << pattern.get_outputs().len();
    let measured_qubits: Vec<usize> = pattern
        .get_commands()
        .iter()
        .filter_map(|cmd| match cmd {
            Command::Measure { qubit, .. } => Some(*qubit),
            _ => None,
        })
        .collect();
    let all_zero: BTreeMap<usize, u8> = measured_qubits.into_iter().map(|q| (q, 0u8)).collect();

    let mut unitary = Matrix::zeros(out_dim, in_dim);
    for col in 0..in_dim {
        let mut basis = vec![Complex::ZERO; in_dim];
        basis[col] = Complex::ONE;
        let det = verify_strong_determinism(pattern, &basis)?;
        if !det.is_strongly_deterministic() {
            return Err(format!(
                "Pattern is not strongly deterministic on basis input |{}> (min fidelity = {:.6})",
                col,
                det.get_min_branch_fidelity()
            ));
        }
        let branch = simulate_branch(pattern, &basis, &all_zero)?;
        for row in 0..out_dim {
            unitary.set(row, col, branch.get_output_ket()[row]);
        }
    }
    Ok(unitary)
}

/// Computes the exact $2 \times 2$ $J(\alpha) = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & e^{i\alpha} \\ 1 & -e^{i\alpha} \end{pmatrix}$ matrix.
///
/// @param alpha Angle in radians.
/// @return $2 \times 2$ unitary `Matrix`.
pub fn analytical_j_matrix(alpha: f64) -> Matrix {
    let e_ia = Complex::from_phase(alpha);
    Matrix::from_entries(
        2,
        2,
        vec![
            Complex::new(FRAC_1_SQRT_2, 0.0),
            e_ia.scale(FRAC_1_SQRT_2),
            Complex::new(FRAC_1_SQRT_2, 0.0),
            e_ia.scale(-FRAC_1_SQRT_2),
        ],
    )
    .expect("2x2 matrix")
}

/// Checks whether two unitary matrices agree up to a single global phase $e^{i\phi}$.
///
/// @param lhs First unitary matrix.
/// @param rhs Second unitary matrix.
/// @param tolerance Maximum allowed Frobenius error after global-phase alignment.
/// @return `true` if $U_1 \approx e^{i\phi} U_2$.
pub fn unitaries_equal_up_to_global_phase(lhs: &Matrix, rhs: &Matrix, tolerance: f64) -> bool {
    if lhs.get_rows() != rhs.get_rows() || lhs.get_cols() != rhs.get_cols() {
        return false;
    }
    let mut inner = Complex::ZERO;
    for (&a, &b) in lhs.get_entries().iter().zip(rhs.get_entries().iter()) {
        inner += a.conj() * b;
    }
    let mag = inner.norm_sq().sqrt();
    if mag < 1e-12 {
        return false;
    }
    let phase = inner.scale(1.0 / mag);
    let aligned = lhs.scale(phase);
    aligned.approx_eq(rhs, tolerance)
}

/// Computes parity (XOR mod 2) of recorded outcomes over `domain`.
///
/// @param domain Signal dependency qubit indices.
/// @param recorded Map of observed classical measurement outcomes.
/// @return `0` or `1`.
fn domain_parity(domain: &BTreeSet<usize>, recorded: &BTreeMap<usize, u8>) -> u8 {
    let mut acc = 0u8;
    for q in domain {
        acc ^= recorded.get(q).copied().unwrap_or(0);
    }
    acc
}

/// Projects `qubit` onto $\langle +_\alpha|$ (`outcome == 0`) or $\langle -_\alpha|$ (`outcome == 1`),
/// resets `qubit` to $|0\rangle$ in the composite buffer, and renormalizes the surviving state.
///
/// Matches Note 01: $|+_\alpha\rangle = \frac{|0\rangle + e^{i\alpha}|1\rangle}{\sqrt{2}}$,
/// $|-_\alpha\rangle = \frac{|0\rangle - e^{i\alpha}|1\rangle}{\sqrt{2}}$.
/// Side effect: mutates `state` in-place.
///
/// @param state Full $2^n$ complex statevector.
/// @param qubit Measured qubit index.
/// @param angle Equatorial measurement angle $\alpha$ in radians.
/// @param outcome Forced outcome bit (`0` for $|+_\alpha\rangle$, `1` for $|-_\alpha\rangle$).
/// @return Born-rule probability of observing `outcome`.
pub(crate) fn project_xy_basis(
    state: &mut [Complex],
    qubit: usize,
    angle: f64,
    outcome: u8,
) -> f64 {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = state.len();
    // Bra coefficients: <+_alpha| = (1/sqrt(2))(<0| + e^{-i alpha}<1|),
    //                   <-_alpha| = (1/sqrt(2))(<0| - e^{-i alpha}<1|).
    let bra_0 = Complex::new(FRAC_1_SQRT_2, 0.0);
    let sign = if outcome == 0 { 1.0 } else { -1.0 };
    let bra_1 = Complex::from_phase(-angle).scale(sign * FRAC_1_SQRT_2);

    let mut prob = 0.0f64;
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            let i0 = base + offset;
            let i1 = i0 + bit;
            let projected = bra_0 * state[i0] + bra_1 * state[i1];
            prob += projected.norm_sq();
            // Store collapsed post-measurement spectator amplitude in the |0> slot and clear |1>.
            state[i0] = projected;
            state[i1] = Complex::ZERO;
        }
        base += stride;
    }

    if prob > 1e-15 {
        let inv_sqrt = 1.0 / prob.sqrt();
        for amp in state.iter_mut() {
            *amp = amp.scale(inv_sqrt);
        }
    }
    prob
}

/// Applies a Hadamard gate to `qubit` in-place on `state`.
///
/// @param state Composite statevector.
/// @param qubit Target qubit index.
pub(crate) fn apply_hadamard(state: &mut [Complex], qubit: usize) {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = state.len();
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            let i0 = base + offset;
            let i1 = i0 + bit;
            let a0 = state[i0];
            let a1 = state[i1];
            state[i0] = (a0 + a1).scale(FRAC_1_SQRT_2);
            state[i1] = (a0 - a1).scale(FRAC_1_SQRT_2);
        }
        base += stride;
    }
}

/// Applies $Z(\theta) = \operatorname{diag}(1, e^{i\theta})$ to `qubit` in-place on `state`.
///
/// @param state Composite statevector.
/// @param qubit Target qubit index.
/// @param theta Phase rotation angle in radians.
pub(crate) fn apply_z_rotation(state: &mut [Complex], qubit: usize, theta: f64) {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = state.len();
    let phase = Complex::from_phase(theta);
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            let i1 = base + offset + bit;
            state[i1] = state[i1] * phase;
        }
        base += stride;
    }
}

/// Applies $CZ$ between `a` and `b` in-place on `state`.
///
/// @param state Composite statevector.
/// @param a First qubit index.
/// @param b Second qubit index.
pub(crate) fn apply_cz(state: &mut [Complex], a: usize, b: usize) {
    let mask = (1usize << a) | (1usize << b);
    for (idx, amp) in state.iter_mut().enumerate() {
        if (idx & mask) == mask {
            *amp = amp.scale(-1.0);
        }
    }
}

/// Applies Pauli-X to `qubit` in-place on `state`.
///
/// @param state Composite statevector.
/// @param qubit Target qubit index.
pub(crate) fn apply_pauli_x(state: &mut [Complex], qubit: usize) {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = state.len();
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            state.swap(base + offset, base + offset + bit);
        }
        base += stride;
    }
}

/// Applies Pauli-Z to `qubit` in-place on `state`.
///
/// @param state Composite statevector.
/// @param qubit Target qubit index.
pub(crate) fn apply_pauli_z(state: &mut [Complex], qubit: usize) {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = state.len();
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            let i1 = base + offset + bit;
            state[i1] = state[i1].scale(-1.0);
        }
        base += stride;
    }
}

/// Extracts the $2^{|O|}$-amplitude ket on `outputs` assuming all non-output qubits were collapsed to $|0\rangle$.
///
/// @param state Composite $2^n$ statevector.
/// @param outputs Ordered output qubit indices (`outputs[0]` is LSB).
/// @return Output ket vector.
pub(crate) fn extract_output_ket(state: &[Complex], outputs: &[usize]) -> Vec<Complex> {
    let out_dim = 1usize << outputs.len();
    let mut out = vec![Complex::ZERO; out_dim];
    for (out_idx, slot) in out.iter_mut().enumerate() {
        let mut full_idx = 0usize;
        for (bit_pos, &q) in outputs.iter().enumerate() {
            if ((out_idx >> bit_pos) & 1) != 0 {
                full_idx |= 1usize << q;
            }
        }
        *slot = state[full_idx];
    }
    out
}

/// Computes pure-state overlap fidelity $|\langle \psi_1 | \psi_2 \rangle|^2$.
///
/// @param lhs First normalized ket.
/// @param rhs Second normalized ket.
/// @return Squared overlap fidelity in `[0.0, 1.0]`.
pub(crate) fn ket_fidelity(lhs: &[Complex], rhs: &[Complex]) -> f64 {
    let mut inner = Complex::ZERO;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        inner += a.conj() * b;
    }
    inner.norm_sq()
}
