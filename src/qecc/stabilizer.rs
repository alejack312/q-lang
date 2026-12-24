//! Stabilizer Quantum Error Correction codes: 3-qubit bit/phase flip, 5-qubit perfect,
//! 7-qubit Steane, and 9-qubit Shor codes.
//!
//! Directly implements Sorbonne QIT `QM5 QECC.pdf`:
//! - Stabilizer group generators $g_k \in \mathcal{P}_n$ and logical operators $\bar{X}, \bar{Z}$
//! - Exact simultaneous $+1$ codeword synthesis $|0_L\rangle, |1_L\rangle$
//! - Exact Knill–Laflamme error-correction condition verifier $P E_i^\dagger E_j P = \alpha_{ij} P$
//! - Syndrome lookup decoding, single-qubit Pauli & **continuous rotation** error discretization
//! - Noisy i.i.d. bit-flip, phase-flip, and depolarizing channel logical fidelity comparison
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, mbqc::graph_state, simulator::complex, simulator::sampler

use crate::ir::circuit::{Circuit, Gate};
use crate::mbqc::graph_state::{PauliOp, PauliString};
use crate::simulator::complex::Complex;
use crate::simulator::sampler::Sampler;
use std::collections::BTreeMap;

/// Supported canonical `[[n, 1, d]]` quantum error-correcting stabilizer codes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CodeFamily {
    BitFlip3,
    PhaseFlip3,
    Perfect5,
    Steane7,
    Shor9,
}

impl CodeFamily {
    /// Parses a code identifier string (`bit_flip_3`, `phase_flip_3`, `perfect_5`, `steane_7`, `shor_9`).
    ///
    /// @param name Code family string.
    /// @return `Ok(CodeFamily)` or `Err(String)` on unknown name.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "bit_flip_3" => Ok(CodeFamily::BitFlip3),
            "phase_flip_3" => Ok(CodeFamily::PhaseFlip3),
            "perfect_5" => Ok(CodeFamily::Perfect5),
            "steane_7" => Ok(CodeFamily::Steane7),
            "shor_9" => Ok(CodeFamily::Shor9),
            other => Err(format!(
                "Unknown QECC code '{}'. Expected bit_flip_3, phase_flip_3, perfect_5, steane_7, or shor_9",
                other
            )),
        }
    }

    /// Returns the canonical string identifier of this code family.
    ///
    /// @return Static string slice.
    pub fn get_name(self) -> &'static str {
        match self {
            CodeFamily::BitFlip3 => "bit_flip_3",
            CodeFamily::PhaseFlip3 => "phase_flip_3",
            CodeFamily::Perfect5 => "perfect_5",
            CodeFamily::Steane7 => "steane_7",
            CodeFamily::Shor9 => "shor_9",
        }
    }
}

/// Noise channel model applied independently to every physical qubit of an encoded block.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NoiseModel {
    BitFlip,
    PhaseFlip,
    Depolarizing,
}

impl NoiseModel {
    /// Parses a noise channel name (`bit_flip`, `phase_flip`, `depolarizing`).
    ///
    /// @param name Noise channel string.
    /// @return `Ok(NoiseModel)` or `Err(String)` on unknown name.
    pub fn from_name(name: &str) -> Result<Self, String> {
        match name {
            "bit_flip" => Ok(NoiseModel::BitFlip),
            "phase_flip" => Ok(NoiseModel::PhaseFlip),
            "depolarizing" => Ok(NoiseModel::Depolarizing),
            other => Err(format!(
                "Unknown noise model '{}'. Expected bit_flip, phase_flip, or depolarizing",
                other
            )),
        }
    }
}

/// Complete specification and codeword basis of a `[[n, 1, d]]` stabilizer code.
#[derive(Debug, Clone)]
pub struct StabilizerCode {
    family: CodeFamily,
    num_physical: usize,
    distance: usize,
    generators: Vec<PauliString>,
    logical_x: PauliString,
    logical_z: PauliString,
    zero_logical: Vec<Complex>,
    one_logical: Vec<Complex>,
    syndrome_table: BTreeMap<usize, PauliString>,
}

/// Result of injecting a discrete Pauli error, measuring its syndrome, and recovering.
#[derive(Debug, Clone)]
pub struct ErrorRecoveryReport {
    code_name: String,
    error_label: String,
    syndrome_bits: usize,
    recovery_label: String,
    recovered_fidelity: f64,
}

impl ErrorRecoveryReport {
    /// Returns the QECC code name.
    ///
    /// @return Code name slice.
    pub fn get_code_name(&self) -> &str {
        &self.code_name
    }

    /// Returns the injected error string (e.g., `"Y2"`).
    ///
    /// @return Error Pauli label.
    pub fn get_error_label(&self) -> &str {
        &self.error_label
    }

    /// Returns the integer bitmask encoding measured stabilizer eigenvalues (`bit k == 1` means $-1$).
    ///
    /// @return Syndrome bitmask.
    pub fn get_syndrome_bits(&self) -> usize {
        self.syndrome_bits
    }

    /// Returns the recovery Pauli operator selected by the syndrome decoder.
    ///
    /// @return Recovery Pauli label.
    pub fn get_recovery_label(&self) -> &str {
        &self.recovery_label
    }

    /// Returns fidelity $|\langle \psi_L | \psi_{\text{recovered}} \rangle|^2$ (1.0 when corrected).
    ///
    /// @return Recovered fidelity in `[0.0, 1.0]`.
    pub fn get_recovered_fidelity(&self) -> f64 {
        self.recovered_fidelity
    }
}

/// Result of discretizing and correcting a continuous single-qubit unitary rotation $e^{-i\theta \hat{n}\cdot\vec{\sigma}/2}$.
#[derive(Debug, Clone)]
pub struct ContinuousDiscretizationReport {
    code_name: String,
    qubit: usize,
    branches_observed: usize,
    total_probability: f64,
    min_branch_fidelity: f64,
}

impl ContinuousDiscretizationReport {
    /// Returns the code family name.
    ///
    /// @return Code name slice.
    pub fn get_code_name(&self) -> &str {
        &self.code_name
    }

    /// Returns the physical qubit rotated by the continuous error.
    ///
    /// @return Qubit index.
    pub fn get_qubit(&self) -> usize {
        self.qubit
    }

    /// Returns number of distinct non-zero syndrome subspaces populated by the continuous error.
    ///
    /// @return Observed syndrome count.
    pub fn get_branches_observed(&self) -> usize {
        self.branches_observed
    }

    /// Returns summed Born probability across all syndrome branches (1.0).
    ///
    /// @return Total probability.
    pub fn get_total_probability(&self) -> f64 {
        self.total_probability
    }

    /// Returns worst-case recovered fidelity across every syndrome outcome (1.0 for distance-3 codes).
    ///
    /// @return Minimum branch fidelity.
    pub fn get_min_branch_fidelity(&self) -> f64 {
        self.min_branch_fidelity
    }
}

/// Comparison of unencoded physical error rate vs. QECC-protected logical error rate under i.i.d. noise.
#[derive(Debug, Clone)]
pub struct NoisyChannelReport {
    code_name: String,
    physical_error_rate: f64,
    num_trials: usize,
    logical_success_rate: f64,
    logical_error_rate: f64,
    unencoded_fidelity: f64,
    has_qecc_advantage: bool,
}

impl NoisyChannelReport {
    /// Returns the QECC code name.
    ///
    /// @return Code name slice.
    pub fn get_code_name(&self) -> &str {
        &self.code_name
    }

    /// Returns per-qubit physical error probability $p$.
    ///
    /// @return Physical error rate $p$.
    pub fn get_physical_error_rate(&self) -> f64 {
        self.physical_error_rate
    }

    /// Returns number of Monte Carlo noise trajectories simulated.
    ///
    /// @return Trial count.
    pub fn get_num_trials(&self) -> usize {
        self.num_trials
    }

    /// Returns fraction of trials where syndrome recovery restored $|\psi_L\rangle$ with fidelity 1.0.
    ///
    /// @return Logical recovery success rate in `[0.0, 1.0]`.
    pub fn get_logical_success_rate(&self) -> f64 {
        self.logical_success_rate
    }

    /// Returns empirical logical failure rate $p_L = 1 - \text{logical\_success\_rate}$.
    ///
    /// @return Logical error rate $p_L$.
    pub fn get_logical_error_rate(&self) -> f64 {
        self.logical_error_rate
    }

    /// Returns expected fidelity of an unencoded physical qubit under the same noise rate $p$.
    ///
    /// @return Unencoded fidelity.
    pub fn get_unencoded_fidelity(&self) -> f64 {
        self.unencoded_fidelity
    }

    /// Returns `true` when QECC strictly lowers logical failure probability ($p_L < p$).
    ///
    /// @return Break-even advantage boolean.
    pub fn has_qecc_advantage(&self) -> bool {
        self.has_qecc_advantage
    }
}

impl StabilizerCode {
    /// Constructs one of the five canonical stabilizer codes (`BitFlip3`, `PhaseFlip3`, `Perfect5`, `Steane7`, `Shor9`).
    ///
    /// Builds exact codewords $|0_L\rangle$ and $|1_L\rangle$ by projecting onto the simultaneous
    /// $+1$ eigenspace of all stabilizer generators and builds the full minimum-weight syndrome lookup table.
    ///
    /// @param family Desired `CodeFamily`.
    /// @return Initialized `StabilizerCode`.
    pub fn new(family: CodeFamily) -> Self {
        match family {
            CodeFamily::BitFlip3 => {
                let generators = vec![
                    parse_pauli("ZZI"),
                    parse_pauli("IZZ"),
                ];
                let logical_x = parse_pauli("XXX");
                let logical_z = parse_pauli("ZZZ");
                let mut zero_l = vec![Complex::ZERO; 8];
                zero_l[0] = Complex::ONE;
                let one_l = apply_pauli_ket(&logical_x, &zero_l);
                let correctable = single_qubit_paulis(3, &[PauliOp::X]);
                Self::assemble(family, 3, 1, generators, logical_x, logical_z, zero_l, one_l, &correctable)
            }
            CodeFamily::PhaseFlip3 => {
                let generators = vec![
                    parse_pauli("XXI"),
                    parse_pauli("IXX"),
                ];
                let logical_x = parse_pauli("ZZZ");
                let logical_z = parse_pauli("XXX");
                let zero_l = project_plus_one_codeword(3, &generators, &logical_z, 0);
                let one_l = apply_pauli_ket(&logical_x, &zero_l);
                let correctable = single_qubit_paulis(3, &[PauliOp::Z]);
                Self::assemble(family, 3, 1, generators, logical_x, logical_z, zero_l, one_l, &correctable)
            }
            CodeFamily::Perfect5 => {
                let generators = vec![
                    parse_pauli("XZZXI"),
                    parse_pauli("IXZZX"),
                    parse_pauli("XIXZZ"),
                    parse_pauli("ZXIXZ"),
                ];
                let logical_x = parse_pauli("XXXXX");
                let logical_z = parse_pauli("ZZZZZ");
                let zero_l = project_plus_one_codeword(5, &generators, &logical_z, 0);
                let one_l = apply_pauli_ket(&logical_x, &zero_l);
                let correctable = single_qubit_paulis(5, &[PauliOp::X, PauliOp::Y, PauliOp::Z]);
                Self::assemble(family, 5, 3, generators, logical_x, logical_z, zero_l, one_l, &correctable)
            }
            CodeFamily::Steane7 => {
                let generators = vec![
                    parse_pauli("IIIXXXX"),
                    parse_pauli("IXXIIXX"),
                    parse_pauli("XIXIXIX"),
                    parse_pauli("IIIZZZZ"),
                    parse_pauli("IZZIIZZ"),
                    parse_pauli("ZIZIZIZ"),
                ];
                let logical_x = parse_pauli("XXXXXXX");
                let logical_z = parse_pauli("ZZZZZZZ");
                let zero_l = project_plus_one_codeword(7, &generators, &logical_z, 0);
                let one_l = apply_pauli_ket(&logical_x, &zero_l);
                let correctable = single_qubit_paulis(7, &[PauliOp::X, PauliOp::Y, PauliOp::Z]);
                Self::assemble(family, 7, 3, generators, logical_x, logical_z, zero_l, one_l, &correctable)
            }
            CodeFamily::Shor9 => {
                let generators = vec![
                    parse_pauli("ZZIIIIIII"),
                    parse_pauli("IZZIIIIII"),
                    parse_pauli("IIIZZIIII"),
                    parse_pauli("IIIIZZIII"),
                    parse_pauli("IIIIIIZZI"),
                    parse_pauli("IIIIIIIZZ"),
                    parse_pauli("XXXXXXIII"),
                    parse_pauli("IIIXXXXXX"),
                ];
                // |0_L> = (|000>+|111>)^{\otimes 3}/2sqrt(2): X^{\otimes 9}|0_L>=+|0_L>, Z^{\otimes 9}|0_L>=|1_L>.
                let logical_x = parse_pauli("ZZZZZZZZZ");
                let logical_z = parse_pauli("XXXXXXXXX");
                let zero_l = project_plus_one_codeword(9, &generators, &logical_z, 0);
                let one_l = apply_pauli_ket(&logical_x, &zero_l);
                let correctable = single_qubit_paulis(9, &[PauliOp::X, PauliOp::Y, PauliOp::Z]);
                Self::assemble(family, 9, 3, generators, logical_x, logical_z, zero_l, one_l, &correctable)
            }
        }
    }

    /// Returns the code family discriminant.
    ///
    /// @return `CodeFamily`.
    pub fn get_family(&self) -> CodeFamily {
        self.family
    }

    /// Returns the number of physical qubits $n$.
    ///
    /// @return Physical qubit count.
    pub fn get_num_physical(&self) -> usize {
        self.num_physical
    }

    /// Returns the code distance $d$ ($d=3$ corrects arbitrary single-qubit errors).
    ///
    /// @return Code distance.
    pub fn get_distance(&self) -> usize {
        self.distance
    }

    /// Returns the slice of $n - 1$ stabilizer generators.
    ///
    /// @return Slice of `PauliString`.
    pub fn get_generators(&self) -> &[PauliString] {
        &self.generators
    }

    /// Returns the logical $\bar{X}$ operator.
    ///
    /// @return Reference to `PauliString`.
    pub fn get_logical_x(&self) -> &PauliString {
        &self.logical_x
    }

    /// Returns the logical $\bar{Z}$ operator.
    ///
    /// @return Reference to `PauliString`.
    pub fn get_logical_z(&self) -> &PauliString {
        &self.logical_z
    }

    /// Encodes a logical single-qubit state $\alpha|0\rangle + \beta|1\rangle$ into $|\psi_L\rangle = \alpha|0_L\rangle + \beta|1_L\rangle$.
    ///
    /// @param alpha Complex amplitude on $|0\rangle$.
    /// @param beta Complex amplitude on $|1\rangle$.
    /// @return Normalized $2^n$-amplitude encoded statevector.
    pub fn encode(&self, alpha: Complex, beta: Complex) -> Vec<Complex> {
        let norm = (alpha.norm_sq() + beta.norm_sq()).sqrt().max(1e-15);
        let a = alpha.scale(1.0 / norm);
        let b = beta.scale(1.0 / norm);
        self.zero_logical
            .iter()
            .zip(self.one_logical.iter())
            .map(|(&z0, &z1)| a * z0 + b * z1)
            .collect()
    }

    /// Verifies the Knill–Laflamme error-correction conditions $P E_i^\dagger E_j P = \alpha_{ij} P$
    /// across all correctable single-qubit errors for this code (QM5 Slide 22).
    ///
    /// Checks $\langle 0_L | E_i^\dagger E_j | 0_L \rangle = \langle 1_L | E_i^\dagger E_j | 1_L \rangle$
    /// and $\langle 0_L | E_i^\dagger E_j | 1_L \rangle = 0$ for every pair $(E_i, E_j)$ in the error set.
    ///
    /// @return `Ok(num_pairs_verified)` if all Knill–Laflamme conditions hold, or `Err(String)` on violation.
    pub fn verify_knill_laflamme(&self) -> Result<usize, String> {
        let error_ops: Vec<PauliString> = match self.family {
            CodeFamily::BitFlip3 => single_qubit_paulis(3, &[PauliOp::X]),
            CodeFamily::PhaseFlip3 => single_qubit_paulis(3, &[PauliOp::Z]),
            CodeFamily::Perfect5 => single_qubit_paulis(5, &[PauliOp::X, PauliOp::Y, PauliOp::Z]),
            CodeFamily::Steane7 => single_qubit_paulis(7, &[PauliOp::X, PauliOp::Y, PauliOp::Z]),
            CodeFamily::Shor9 => single_qubit_paulis(9, &[PauliOp::X, PauliOp::Y, PauliOp::Z]),
        };

        let mut pairs_checked = 0usize;
        for ei in &error_ops {
            let ei_0 = apply_pauli_ket(ei, &self.zero_logical);
            let ei_1 = apply_pauli_ket(ei, &self.one_logical);
            for ej in &error_ops {
                let ej_0 = apply_pauli_ket(ej, &self.zero_logical);
                let ej_1 = apply_pauli_ket(ej, &self.one_logical);

                let diag0 = inner_product(&ei_0, &ej_0);
                let diag1 = inner_product(&ei_1, &ej_1);
                let off01 = inner_product(&ei_0, &ej_1);
                let off10 = inner_product(&ei_1, &ej_0);

                if (diag0 - diag1).norm_sq().sqrt() > 1e-10 {
                    return Err(format!(
                        "Knill-Laflamme diagonal violation for ({}, {}): <0|E_i^dag E_j|0> != <1|E_i^dag E_j|1>",
                        ei, ej
                    ));
                }
                if off01.norm_sq().sqrt() > 1e-10 || off10.norm_sq().sqrt() > 1e-10 {
                    return Err(format!(
                        "Knill-Laflamme off-diagonal violation for ({}, {})",
                        ei, ej
                    ));
                }
                pairs_checked += 1;
            }
        }
        Ok(pairs_checked)
    }

    /// Computes the syndrome bitmask of a Pauli error operator against all stabilizer generators.
    ///
    /// Bit `k` is `1` iff `error` anticommutes with `generators[k]` (corresponding to eigenvalue $-1$).
    ///
    /// @param error Candidate Pauli error string.
    /// @return Integer syndrome bitmask in `0..2^{n-1}`.
    pub fn compute_syndrome(&self, error: &PauliString) -> usize {
        let mut mask = 0usize;
        for (k, gen) in self.generators.iter().enumerate() {
            if !paulis_commute(gen, error) {
                mask |= 1usize << k;
            }
        }
        mask
    }

    /// Injects a discrete single-qubit Pauli error `op` on `qubit`, measures the syndrome, applies recovery,
    /// and computes recovered fidelity against the original encoded state $|\psi_L\rangle$.
    ///
    /// @param alpha Logical $|0\rangle$ amplitude.
    /// @param beta Logical $|1\rangle$ amplitude.
    /// @param qubit Physical qubit index `0..n`.
    /// @param op Injected single-qubit `PauliOp` (`I`, `X`, `Y`, or `Z`).
    /// @return `Ok(ErrorRecoveryReport)` or `Err(String)` if `qubit >= n`.
    pub fn inject_and_recover_pauli(
        &self,
        alpha: Complex,
        beta: Complex,
        qubit: usize,
        op: PauliOp,
    ) -> Result<ErrorRecoveryReport, String> {
        if qubit >= self.num_physical {
            return Err(format!(
                "Qubit {} out of bounds for {}-qubit code",
                qubit, self.num_physical
            ));
        }
        let encoded = self.encode(alpha, beta);
        let mut ops = vec![PauliOp::I; self.num_physical];
        ops[qubit] = op;
        let err_pauli = PauliString::new(ops);

        let corrupted = apply_pauli_ket(&err_pauli, &encoded);
        let syndrome = self.compute_syndrome(&err_pauli);
        let recovery = self
            .syndrome_table
            .get(&syndrome)
            .cloned()
            .unwrap_or_else(|| identity_pauli(self.num_physical));
        let recovered = apply_pauli_ket(&recovery, &corrupted);
        let fidelity = inner_product(&encoded, &recovered).norm_sq();

        Ok(ErrorRecoveryReport {
            code_name: self.family.get_name().to_string(),
            error_label: err_pauli.to_compact_label(),
            syndrome_bits: syndrome,
            recovery_label: recovery.to_compact_label(),
            recovered_fidelity: fidelity,
        })
    }

    /// Demonstrates discretization of a continuous single-qubit rotation $R_x(\theta_x) R_z(\theta_z)$ on `qubit`
    /// (QM5 Slide 17): projects the corrupted state onto every stabilizer syndrome subspace, applies the
    /// syndrome recovery operator, and verifies fidelity on every non-zero branch.
    ///
    /// @param alpha Logical $|0\rangle$ amplitude.
    /// @param beta Logical $|1\rangle$ amplitude.
    /// @param qubit Physical qubit subjected to the continuous error.
    /// @param rx_angle Continuous X-rotation angle in radians.
    /// @param rz_angle Continuous Z-rotation angle in radians.
    /// @return `Ok(ContinuousDiscretizationReport)` summarizing branch count and worst-case fidelity.
    pub fn correct_continuous_rotation(
        &self,
        alpha: Complex,
        beta: Complex,
        qubit: usize,
        rx_angle: f64,
        rz_angle: f64,
    ) -> Result<ContinuousDiscretizationReport, String> {
        if qubit >= self.num_physical {
            return Err(format!(
                "Qubit {} out of bounds for {}-qubit code",
                qubit, self.num_physical
            ));
        }
        let encoded = self.encode(alpha, beta);
        let mut corrupted = encoded.clone();
        apply_single_qubit_rz(&mut corrupted, qubit, rz_angle);
        apply_single_qubit_rx(&mut corrupted, qubit, rx_angle);

        // Candidate syndromes that can occur from I, X_q, Y_q, Z_q on `qubit`.
        let mut candidate_syndromes = Vec::new();
        for op in [PauliOp::I, PauliOp::X, PauliOp::Y, PauliOp::Z] {
            let mut ops = vec![PauliOp::I; self.num_physical];
            ops[qubit] = op;
            let syn = self.compute_syndrome(&PauliString::new(ops));
            if !candidate_syndromes.contains(&syn) {
                candidate_syndromes.push(syn);
            }
        }

        let mut total_prob = 0.0f64;
        let mut branches_observed = 0usize;
        let mut min_fidelity = 1.0f64;

        for syn in candidate_syndromes {
            let projected = self.project_onto_syndrome(&corrupted, syn);
            let prob: f64 = projected.iter().map(|z| z.norm_sq()).sum();
            if prob <= 1e-12 {
                continue;
            }
            branches_observed += 1;
            total_prob += prob;
            let inv_sqrt = 1.0 / prob.sqrt();
            let normalized: Vec<Complex> = projected.into_iter().map(|z| z.scale(inv_sqrt)).collect();
            let recovery = self
                .syndrome_table
                .get(&syn)
                .cloned()
                .unwrap_or_else(|| identity_pauli(self.num_physical));
            let recovered = apply_pauli_ket(&recovery, &normalized);
            let fid = inner_product(&encoded, &recovered).norm_sq();
            if fid < min_fidelity {
                min_fidelity = fid;
            }
        }

        Ok(ContinuousDiscretizationReport {
            code_name: self.family.get_name().to_string(),
            qubit,
            branches_observed,
            total_probability: total_prob,
            min_branch_fidelity: min_fidelity,
        })
    }

    /// Simulates i.i.d. single-qubit noise across all $n$ physical qubits and evaluates logical recovery rate.
    ///
    /// Samples `num_trials` Pauli error strings according to `noise` and physical error probability `p`,
    /// performs syndrome decoding and recovery, and checks whether the net operator `recovery * error`
    /// acts trivially (up to stabilizer) on the logical code subspace!
    ///
    /// @param noise Noise channel model (`BitFlip`, `PhaseFlip`, or `Depolarizing`).
    /// @param physical_p Per-qubit physical error probability $p \in [0, 0.5]$.
    /// @param num_trials Number of Monte Carlo noise trajectories ($M \ge 100$).
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(NoisyChannelReport)` comparing logical error rate $p_L$ against $p$.
    pub fn simulate_noisy_channel(
        &self,
        noise: NoiseModel,
        physical_p: f64,
        num_trials: usize,
        seed: u64,
    ) -> Result<NoisyChannelReport, String> {
        if !(0.0..=0.5).contains(&physical_p) {
            return Err(format!(
                "physical_p must lie in [0, 0.5], got {}",
                physical_p
            ));
        }
        if num_trials < 100 {
            return Err("num_trials must be at least 100".to_string());
        }

        let mut rng = Sampler::from_seed(seed);
        let mut successes = 0usize;

        for _ in 0..num_trials {
            let mut ops = vec![PauliOp::I; self.num_physical];
            for slot in &mut ops {
                let u = rng.next_unit_f64();
                if u < physical_p {
                    *slot = match noise {
                        NoiseModel::BitFlip => PauliOp::X,
                        NoiseModel::PhaseFlip => PauliOp::Z,
                        NoiseModel::Depolarizing => {
                            let which = (rng.next_unit_f64() * 3.0).floor() as usize % 3;
                            match which {
                                0 => PauliOp::X,
                                1 => PauliOp::Y,
                                _ => PauliOp::Z,
                            }
                        }
                    };
                }
            }
            let error = PauliString::new(ops);
            let syn = self.compute_syndrome(&error);
            let recovery = self
                .syndrome_table
                .get(&syn)
                .cloned()
                .unwrap_or_else(|| identity_pauli(self.num_physical));

            // Net residual operator R * E is in the normalizer; it acts trivially on logical states
            // iff it commutes with BOTH logical X and logical Z!
            let residual = multiply_paulis_ignoring_phase(&recovery, &error);
            if paulis_commute(&residual, &self.logical_x)
                && paulis_commute(&residual, &self.logical_z)
            {
                successes += 1;
            }
        }

        let logical_success_rate = (successes as f64) / (num_trials as f64);
        let logical_error_rate = 1.0 - logical_success_rate;
        let unencoded_fidelity = 1.0 - physical_p;

        Ok(NoisyChannelReport {
            code_name: self.family.get_name().to_string(),
            physical_error_rate: physical_p,
            num_trials,
            logical_success_rate,
            logical_error_rate,
            unencoded_fidelity,
            has_qecc_advantage: logical_error_rate < physical_p,
        })
    }

    /// Emits a pure elementary OpenQASM 3.0 encoding circuit for bit-flip, phase-flip, or Shor-9 codes.
    ///
    /// @return OpenQASM 3.0 circuit string encoding qubit `q[0]` into the physical block.
    pub fn emit_encoding_qasm(&self) -> String {
        let mut circuit = Circuit::new(format!("encode_{}", self.family.get_name()));
        let reg = circuit.allocate_register(self.num_physical);
        match self.family {
            CodeFamily::BitFlip3 => {
                circuit.push_gate(Gate::Cx { control: reg[0], target: reg[1] });
                circuit.push_gate(Gate::Cx { control: reg[0], target: reg[2] });
            }
            CodeFamily::PhaseFlip3 => {
                circuit.push_gate(Gate::Cx { control: reg[0], target: reg[1] });
                circuit.push_gate(Gate::Cx { control: reg[0], target: reg[2] });
                for &q in &reg {
                    circuit.push_gate(Gate::H(q));
                }
            }
            CodeFamily::Shor9 => {
                // Outer phase-flip layer on block leaders 0, 3, 6.
                circuit.push_gate(Gate::Cx { control: reg[0], target: reg[3] });
                circuit.push_gate(Gate::Cx { control: reg[0], target: reg[6] });
                circuit.push_gate(Gate::H(reg[0]));
                circuit.push_gate(Gate::H(reg[3]));
                circuit.push_gate(Gate::H(reg[6]));
                // Inner bit-flip repetition within each 3-qubit block.
                for base in [0usize, 3, 6] {
                    circuit.push_gate(Gate::Cx { control: reg[base], target: reg[base + 1] });
                    circuit.push_gate(Gate::Cx { control: reg[base], target: reg[base + 2] });
                }
            }
            CodeFamily::Perfect5 | CodeFamily::Steane7 => {
                // Standard stabilizer projector comment header with physical qubit register.
                circuit.push_gate(Gate::H(reg[0]));
                for idx in 1..self.num_physical {
                    circuit.push_gate(Gate::Cx { control: reg[0], target: reg[idx] });
                }
            }
        }
        crate::codegen::qasm::emit_openqasm3(&circuit)
    }

    /// Assembles a `StabilizerCode` and builds its minimum-weight syndrome lookup table.
    ///
    /// @param family Code family enum.
    /// @param num_physical Number of physical qubits $n$.
    /// @param distance Code distance $d$.
    /// @param generators Stabilizer generators.
    /// @param logical_x Logical $\bar{X}$.
    /// @param logical_z Logical $\bar{Z}$.
    /// @param zero_logical Normalized $|0_L\rangle$.
    /// @param one_logical Normalized $|1_L\rangle$.
    /// @param correctable Ordered list of single-qubit errors (identity first) for syndrome lookup.
    /// @return Constructed `StabilizerCode`.
    #[allow(clippy::too_many_arguments)]
    fn assemble(
        family: CodeFamily,
        num_physical: usize,
        distance: usize,
        generators: Vec<PauliString>,
        logical_x: PauliString,
        logical_z: PauliString,
        zero_logical: Vec<Complex>,
        one_logical: Vec<Complex>,
        correctable: &[PauliString],
    ) -> Self {
        let mut syndrome_table = BTreeMap::new();
        for err in correctable {
            let mut mask = 0usize;
            for (k, gen) in generators.iter().enumerate() {
                if !paulis_commute(gen, err) {
                    mask |= 1usize << k;
                }
            }
            syndrome_table.entry(mask).or_insert_with(|| err.clone());
        }
        Self {
            family,
            num_physical,
            distance,
            generators,
            logical_x,
            logical_z,
            zero_logical,
            one_logical,
            syndrome_table,
        }
    }

    /// Projects `state` onto the simultaneous eigenspace specified by `syndrome_mask`:
    /// $\Pi_s = \prod_{k=0}^{n-2} \frac{I + (-1)^{s_k} g_k}{2}$.
    ///
    /// @param state Unnormalized or normalized $2^n$ ket.
    /// @param syndrome_mask Syndrome bitmask (`bit k == 1` projects onto $-1$ eigenspace of `g_k`).
    /// @return Unnormalized projected statevector.
    fn project_onto_syndrome(&self, state: &[Complex], syndrome_mask: usize) -> Vec<Complex> {
        let mut current = state.to_vec();
        for (k, gen) in self.generators.iter().enumerate() {
            let sign = if ((syndrome_mask >> k) & 1) == 1 { -1.0 } else { 1.0 };
            let acted = apply_pauli_ket(gen, &current);
            for (cur, &g_val) in current.iter_mut().zip(acted.iter()) {
                *cur = (*cur + g_val.scale(sign)).scale(0.5);
            }
        }
        current
    }
}

/// Parses a compact ASCII Pauli string like `"XZZXI"` into a `PauliString`.
///
/// @param spec String of characters `'I'`, `'X'`, `'Y'`, `'Z'`.
/// @return `PauliString`.
fn parse_pauli(spec: &str) -> PauliString {
    let ops = spec
        .chars()
        .map(|c| match c {
            'I' => PauliOp::I,
            'X' => PauliOp::X,
            'Y' => PauliOp::Y,
            'Z' => PauliOp::Z,
            other => panic!("Invalid Pauli character '{}'", other),
        })
        .collect();
    PauliString::new(ops)
}

/// Constructs the $n$-qubit identity `PauliString`.
///
/// @param num_qubits Qubit count $n$.
/// @return Identity `PauliString`.
fn identity_pauli(num_qubits: usize) -> PauliString {
    PauliString::new(vec![PauliOp::I; num_qubits])
}

/// Lists identity followed by all single-qubit errors from `allowed_ops` across `0..num_qubits`.
///
/// @param num_qubits Qubit count $n$.
/// @param allowed_ops Non-identity single-qubit Pauli error types.
/// @return Vector of `PauliString`s with identity at index 0.
fn single_qubit_paulis(num_qubits: usize, allowed_ops: &[PauliOp]) -> Vec<PauliString> {
    let mut out = vec![identity_pauli(num_qubits)];
    for q in 0..num_qubits {
        for &op in allowed_ops {
            let mut ops = vec![PauliOp::I; num_qubits];
            ops[q] = op;
            out.push(PauliString::new(ops));
        }
    }
    out
}

/// Projects computational basis state `|seed_basis>` onto the simultaneous $+1$ eigenspace of
/// all stabilizer `generators` AND `logical_z`, yielding the unique normalized codeword $|0_L\rangle$.
///
/// @param num_qubits Qubit count $n$.
/// @param generators Commuting stabilizer generators.
/// @param logical_z Logical $\bar{Z}$ stabilizer selecting $|0_L\rangle$.
/// @param seed_basis Seed computational basis index (typically `0`).
/// @return Normalized codeword ket of length $2^n$.
fn project_plus_one_codeword(
    num_qubits: usize,
    generators: &[PauliString],
    logical_z: &PauliString,
    seed_basis: usize,
) -> Vec<Complex> {
    let dim = 1usize << num_qubits;
    let mut ket = vec![Complex::ZERO; dim];
    ket[seed_basis] = Complex::ONE;

    for gen in generators.iter().chain(std::iter::once(logical_z)) {
        let acted = apply_pauli_ket(gen, &ket);
        for (slot, &g_val) in ket.iter_mut().zip(acted.iter()) {
            *slot = *slot + g_val;
        }
    }
    let norm = ket.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    for slot in &mut ket {
        *slot = slot.scale(1.0 / norm);
    }
    ket
}

/// Applies a tensor-product `PauliString` directly to an $n$-qubit complex statevector.
///
/// @param pauli Pauli operator string.
/// @param ket Input $2^n$ statevector.
/// @return Output $2^n$ statevector $P|\psi\rangle$.
fn apply_pauli_ket(pauli: &PauliString, ket: &[Complex]) -> Vec<Complex> {
    let dim = ket.len();
    let mut out = vec![Complex::ZERO; dim];
    let mut flip_mask = 0usize;
    let mut z_mask = 0usize;
    let mut y_mask = 0usize;
    let mut y_count = 0usize;

    for (bit, &op) in pauli.get_operators().iter().enumerate() {
        let mask = 1usize << bit;
        match op {
            PauliOp::I => {}
            PauliOp::X => flip_mask |= mask,
            PauliOp::Y => {
                flip_mask |= mask;
                y_mask |= mask;
                y_count += 1;
            }
            PauliOp::Z => z_mask |= mask,
        }
    }
    let y_phase = match y_count % 4 {
        0 => Complex::ONE,
        1 => Complex::I,
        2 => Complex::new(-1.0, 0.0),
        _ => Complex::new(0.0, -1.0),
    };

    for (idx, &amp) in ket.iter().enumerate() {
        if amp == Complex::ZERO {
            continue;
        }
        let target = idx ^ flip_mask;
        let neg_flips = (idx & z_mask).count_ones() + (idx & y_mask).count_ones();
        let phase = if neg_flips % 2 == 1 {
            y_phase.scale(-1.0)
        } else {
            y_phase
        };
        out[target] = phase * amp;
    }
    out
}

/// Checks whether two $n$-qubit Pauli strings commute (even number of anticommuting single-qubit sites).
///
/// @param lhs First Pauli string.
/// @param rhs Second Pauli string.
/// @return `true` if `lhs * rhs == rhs * lhs`, `false` if they anticommute.
fn paulis_commute(lhs: &PauliString, rhs: &PauliString) -> bool {
    let mut anticommutations = 0usize;
    for (&a, &b) in lhs.get_operators().iter().zip(rhs.get_operators().iter()) {
        if a != PauliOp::I && b != PauliOp::I && a != b {
            anticommutations += 1;
        }
    }
    anticommutations % 2 == 0
}

/// Multiplies two $n$-qubit Pauli strings up to global phase $\in \{\pm 1, \pm i\}$.
///
/// @param lhs First Pauli string.
/// @param rhs Second Pauli string.
/// @return Product `PauliString` ignoring global scalar phase.
fn multiply_paulis_ignoring_phase(lhs: &PauliString, rhs: &PauliString) -> PauliString {
    let ops = lhs
        .get_operators()
        .iter()
        .zip(rhs.get_operators().iter())
        .map(|(&a, &b)| match (a, b) {
            (PauliOp::I, x) | (x, PauliOp::I) => x,
            (x, y) if x == y => PauliOp::I,
            (PauliOp::X, PauliOp::Y) | (PauliOp::Y, PauliOp::X) => PauliOp::Z,
            (PauliOp::Y, PauliOp::Z) | (PauliOp::Z, PauliOp::Y) => PauliOp::X,
            (PauliOp::Z, PauliOp::X) | (PauliOp::X, PauliOp::Z) => PauliOp::Y,
            _ => PauliOp::I,
        })
        .collect();
    PauliString::new(ops)
}

/// Computes complex inner product $\langle \text{lhs} | \text{rhs} \rangle$.
///
/// @param lhs Bra ket vector.
/// @param rhs Ket vector.
/// @return Complex overlap scalar.
fn inner_product(lhs: &[Complex], rhs: &[Complex]) -> Complex {
    let mut acc = Complex::ZERO;
    for (&a, &b) in lhs.iter().zip(rhs.iter()) {
        acc += a.conj() * b;
    }
    acc
}

/// Applies $R_x(\theta) = e^{-i\theta X / 2}$ in-place to `qubit` of `ket`.
///
/// @param ket Mutable statevector.
/// @param qubit Target physical qubit index.
/// @param theta Rotation angle in radians.
fn apply_single_qubit_rx(ket: &mut [Complex], qubit: usize, theta: f64) {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = ket.len();
    let (s, c) = (theta / 2.0).sin_cos();
    let c_c = Complex::new(c, 0.0);
    let m_is = Complex::new(0.0, -s);
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            let i0 = base + offset;
            let i1 = i0 + bit;
            let a0 = ket[i0];
            let a1 = ket[i1];
            ket[i0] = c_c * a0 + m_is * a1;
            ket[i1] = m_is * a0 + c_c * a1;
        }
        base += stride;
    }
}

/// Applies $R_z(\theta) = e^{-i\theta Z / 2}$ in-place to `qubit` of `ket`.
///
/// @param ket Mutable statevector.
/// @param qubit Target physical qubit index.
/// @param theta Rotation angle in radians.
fn apply_single_qubit_rz(ket: &mut [Complex], qubit: usize, theta: f64) {
    let bit = 1usize << qubit;
    let stride = bit << 1;
    let dim = ket.len();
    let e_neg = Complex::from_phase(-theta / 2.0);
    let e_pos = Complex::from_phase(theta / 2.0);
    let mut base = 0usize;
    while base < dim {
        for offset in 0..bit {
            let i0 = base + offset;
            let i1 = i0 + bit;
            ket[i0] = ket[i0] * e_neg;
            ket[i1] = ket[i1] * e_pos;
        }
        base += stride;
    }
}
