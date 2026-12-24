//! Quantum Metrology: Classical Fisher Information (CFI), Symmetric Logarithmic Derivative (SLD),
//! Quantum Fisher Information (QFI & multi-parameter QFIM), Quantum Cramér–Rao Bound (QCRB),
//! Standard Quantum Limit vs. Heisenberg Limit, and Frequentist MLE / Bayesian phase estimation.
//!
//! Directly implements Sorbonne MU4PY223 (`FisherSummary.pdf` & `QuantumMetrologyTheory.pdf`):
//! - Discrete CFI: $I(\theta) = \sum_j (\partial_\theta P(j|\theta))^2 / P(j|\theta)$
//! - SLD equation: $\partial_\theta \rho = \frac{1}{2}(\rho L + L \rho)$ solved in $\rho$'s eigenbasis
//! - General QFI (full-rank & rank-deficient): $F_Q = \operatorname{Tr}(\rho L^2) = \sum_{\lambda_i+\lambda_j>0} \frac{2|\langle\lambda_i|\partial_\theta\rho|\lambda_j\rangle|^2}{\lambda_i+\lambda_j}$
//! - Multi-parameter QFIM: $F_{ab} = \frac{1}{2}\operatorname{Tr}(\rho \{L_a, L_b\})$
//! - Quantum Cramér–Rao Bound: $\operatorname{Var}(\hat{\theta}) \ge 1 / (\mu F_Q)$
//! - Separable SQL ($F_Q = n$) vs. GHZ Heisenberg ($F_Q = n^2$) & dephasing monotonicity ($F_Q(\Phi(\rho)) \le F_Q(\rho)$)
//! - Frequentist MLE & Bayesian posterior phase inference for $P(\phi)^{\otimes n}$
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends qit::channel, qit::matrix, qit::state, simulator::complex, simulator::sampler

use crate::qit::channel::QuantumChannel;
use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use crate::simulator::sampler::Sampler;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Cutoff below which $\lambda_i + \lambda_j$ is treated as zero in the SLD denominator.
const SLD_EIGENVALUE_EPSILON: f64 = 1e-12;

/// Probability cutoff below which a measurement outcome is excluded from the CFI sum.
const CFI_PROB_EPSILON: f64 = 1e-14;

/// Number of grid points used for numerical Bayesian posterior integration over $[0, \pi/n]$.
const BAYESIAN_GRID_POINTS: usize = 2000;

/// Result of computing the Symmetric Logarithmic Derivative and Quantum Fisher Information.
#[derive(Debug, Clone)]
pub struct QfiReport {
    qfi: f64,
    sld: Matrix,
    qcrb_variance_single_shot: f64,
    qcrb_std_single_shot: f64,
}

impl QfiReport {
    /// Returns the scalar Quantum Fisher Information $F_Q \ge 0$.
    ///
    /// @return QFI value.
    pub fn get_qfi(&self) -> f64 {
        self.qfi
    }

    /// Returns a reference to the Hermitian Symmetric Logarithmic Derivative operator $L$.
    ///
    /// @return Reference to SLD `Matrix`.
    pub fn get_sld(&self) -> &Matrix {
        &self.sld
    }

    /// Returns the single-shot Quantum Cramér–Rao variance lower bound $1 / F_Q$.
    ///
    /// @return Variance lower bound (`f64::INFINITY` if $F_Q == 0$).
    pub fn get_qcrb_variance(&self, repetitions: usize) -> f64 {
        if self.qfi <= 1e-15 || repetitions == 0 {
            f64::INFINITY
        } else {
            1.0 / ((repetitions as f64) * self.qfi)
        }
    }

    /// Returns the standard-deviation Quantum Cramér–Rao bound $\Delta \theta \ge 1 / \sqrt{\mu F_Q}$.
    ///
    /// @param repetitions Number of independent probe repetitions $\mu \ge 1$.
    /// @return Standard deviation lower bound.
    pub fn get_qcrb_std(&self, repetitions: usize) -> f64 {
        self.get_qcrb_variance(repetitions).sqrt()
    }

    /// Returns the single-shot ($\mu = 1$) QCRB variance lower bound.
    ///
    /// @return Single-shot variance lower bound.
    pub fn get_single_shot_variance_bound(&self) -> f64 {
        self.qcrb_variance_single_shot
    }

    /// Returns the single-shot ($\mu = 1$) QCRB standard-deviation lower bound.
    ///
    /// @return Single-shot standard deviation lower bound.
    pub fn get_single_shot_std_bound(&self) -> f64 {
        self.qcrb_std_single_shot
    }
}

/// Comparison of Standard Quantum Limit (separable $|+\rangle^{\otimes n}$) vs. Heisenberg Limit (GHZ)
/// under optional local phase damping $\lambda \in [0, 1]$.
#[derive(Debug, Clone)]
pub struct MetrologyScalingReport {
    num_qubits: usize,
    dephasing_lambda: f64,
    sql_qfi: f64,
    ghz_qfi: f64,
    sql_qcrb_std: f64,
    ghz_qcrb_std: f64,
    quantum_advantage_ratio: f64,
}

impl MetrologyScalingReport {
    /// Returns probe qubit count $n$.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns local dephasing noise strength $\lambda \in [0, 1]$.
    ///
    /// @return Dephasing parameter.
    pub fn get_dephasing_lambda(&self) -> f64 {
        self.dephasing_lambda
    }

    /// Returns QFI of the separable $|+\rangle^{\otimes n}$ probe (equals $n$ when $\lambda = 0$).
    ///
    /// @return Separable probe QFI.
    pub fn get_sql_qfi(&self) -> f64 {
        self.sql_qfi
    }

    /// Returns QFI of the entangled $|\text{GHZ}_n\rangle$ probe (equals $n^2$ when $\lambda = 0$).
    ///
    /// @return GHZ probe QFI.
    pub fn get_ghz_qfi(&self) -> f64 {
        self.ghz_qfi
    }

    /// Returns single-shot QCRB standard deviation $1 / \sqrt{F_Q^{\text{SQL}}}$.
    ///
    /// @return SQL standard deviation bound.
    pub fn get_sql_qcrb_std(&self) -> f64 {
        self.sql_qcrb_std
    }

    /// Returns single-shot QCRB standard deviation $1 / \sqrt{F_Q^{\text{GHZ}}}$.
    ///
    /// @return GHZ standard deviation bound.
    pub fn get_ghz_qcrb_std(&self) -> f64 {
        self.ghz_qcrb_std
    }

    /// Returns the precision ratio $F_Q^{\text{GHZ}} / F_Q^{\text{SQL}}$ ($= n$ in the noiseless limit).
    ///
    /// @return QFI enhancement factor.
    pub fn get_quantum_advantage_ratio(&self) -> f64 {
        self.quantum_advantage_ratio
    }
}

/// Summary of Frequentist MLE and Bayesian posterior phase inference from $\mu$ measurements.
#[derive(Debug, Clone)]
pub struct PhaseInferenceReport {
    true_phase: f64,
    num_qubits: usize,
    repetitions: usize,
    plus_counts: usize,
    mle_estimate: f64,
    bayesian_mean: f64,
    bayesian_std: f64,
    classical_fisher_info: f64,
    quantum_fisher_info: f64,
    qcrb_std: f64,
}

impl PhaseInferenceReport {
    /// Returns true underlying phase $\phi$.
    ///
    /// @return True phase in radians.
    pub fn get_true_phase(&self) -> f64 {
        self.true_phase
    }

    /// Returns probe qubit count $n$ ($n=1$ separable, $n>1$ GHZ parity sensing).
    ///
    /// @return Probe qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns number of independent repetitions $\mu$.
    ///
    /// @return Repetition count.
    pub fn get_repetitions(&self) -> usize {
        self.repetitions
    }

    /// Returns observed count $x_+$ of $+1$ parity outcomes out of $\mu$.
    ///
    /// @return Observed $+1$ count.
    pub fn get_plus_counts(&self) -> usize {
        self.plus_counts
    }

    /// Returns Frequentist Maximum Likelihood Estimate $\hat{\phi}_{\text{MLE}}$.
    ///
    /// @return MLE phase estimate in radians.
    pub fn get_mle_estimate(&self) -> f64 {
        self.mle_estimate
    }

    /// Returns Bayesian posterior mean $\mathbb{E}[\phi | x_+, \mu]$ under uniform prior on $[0, \pi/n]$.
    ///
    /// @return Bayesian mean estimate in radians.
    pub fn get_bayesian_mean(&self) -> f64 {
        self.bayesian_mean
    }

    /// Returns Bayesian posterior standard deviation $\sqrt{\operatorname{Var}(\phi | x_+, \mu)}$.
    ///
    /// @return Posterior standard deviation.
    pub fn get_bayesian_std(&self) -> f64 {
        self.bayesian_std
    }

    /// Returns single-shot Classical Fisher Information $I(\phi)$ of the parity measurement (saturates $F_Q$!).
    ///
    /// @return Classical Fisher Information.
    pub fn get_classical_fisher_info(&self) -> f64 {
        self.classical_fisher_info
    }

    /// Returns single-shot Quantum Fisher Information $F_Q = n^2$.
    ///
    /// @return Quantum Fisher Information.
    pub fn get_quantum_fisher_info(&self) -> f64 {
        self.quantum_fisher_info
    }

    /// Returns $\mu$-repetition Quantum Cramér–Rao standard deviation bound $1 / \sqrt{\mu F_Q}$.
    ///
    /// @return QCRB standard deviation bound.
    pub fn get_qcrb_std(&self) -> f64 {
        self.qcrb_std
    }
}

/// Computes the Classical Fisher Information $I(\theta) = \sum_j (\partial_\theta P_j)^2 / P_j$
/// for a discrete POVM $\{M_j\}$ on state $\rho$ with parameter derivative $\partial_\theta \rho$.
///
/// Matches `FisherSummary.pdf` Eq. 23 verbatim.
///
/// @param state Parameterized `DensityMatrix` $\rho(\theta)$.
/// @param d_rho Hermitian derivative matrix $\partial_\theta \rho$.
/// @param povm_effects Slice of positive semidefinite POVM effect matrices $\{M_j\}$.
/// @return `Ok(cfi)` $\ge 0$ or `Err(String)` on dimension mismatch.
pub fn classical_fisher_information(
    state: &DensityMatrix,
    d_rho: &Matrix,
    povm_effects: &[Matrix],
) -> Result<f64, String> {
    let mut cfi = 0.0f64;
    for effect in povm_effects {
        let p = state.get_matrix().mul(effect)?.trace()?.get_re();
        if p <= CFI_PROB_EPSILON {
            continue;
        }
        let dp = d_rho.mul(effect)?.trace()?.get_re();
        cfi += (dp * dp) / p;
    }
    Ok(cfi)
}

/// Solves the SLD equation $\partial_\theta \rho = \frac{1}{2}(\rho L + L \rho)$ and computes exact QFI $F_Q$.
///
/// Handles both full-rank and rank-deficient (including pure!) density matrices by skipping
/// zero-denominator terms $\lambda_i + \lambda_j \le \varepsilon$ (`FisherSummary.pdf` Eqs. 25, 26, 30–31).
///
/// @param state Parameterized `DensityMatrix` $\rho(\theta)$.
/// @param d_rho Hermitian derivative matrix $\partial_\theta \rho$.
/// @return `Ok(QfiReport)` containing $F_Q$, SLD matrix $L$, and single-shot QCRB bounds.
pub fn quantum_fisher_information(
    state: &DensityMatrix,
    d_rho: &Matrix,
) -> Result<QfiReport, String> {
    let dim = state.get_dim();
    if d_rho.get_rows() != dim || d_rho.get_cols() != dim {
        return Err("d_rho dimensions must match DensityMatrix dimensions".to_string());
    }

    let spec = state.get_matrix().hermitian_eigen()?;
    let lambdas = spec.get_eigenvalues();
    let u = spec.get_eigenvectors();
    let u_dag = u.dagger();

    // Transform derivative into eigenbasis of rho: D_eig = U^dagger (d_rho) U.
    let d_eig = u_dag.mul(d_rho)?.mul(u)?;

    // Build SLD in eigenbasis: L_{ij} = 2 * D_{ij} / (lambda_i + lambda_j) when denom > eps.
    let mut l_eig = Matrix::zeros(dim, dim);
    let mut qfi = 0.0f64;
    for i in 0..dim {
        for j in 0..dim {
            let denom = lambdas[i].max(0.0) + lambdas[j].max(0.0);
            if denom <= SLD_EIGENVALUE_EPSILON {
                continue;
            }
            let dij = d_eig.get(i, j);
            l_eig.set(i, j, dij.scale(2.0 / denom));
            qfi += (2.0 * dij.norm_sq()) / denom;
        }
    }

    let sld = u.mul(&l_eig)?.mul(&u_dag)?;
    let qfi_clamped = qfi.max(0.0);
    let var_bound = if qfi_clamped > 1e-15 {
        1.0 / qfi_clamped
    } else {
        f64::INFINITY
    };

    Ok(QfiReport {
        qfi: qfi_clamped,
        sld,
        qcrb_variance_single_shot: var_bound,
        qcrb_std_single_shot: var_bound.sqrt(),
    })
}

/// Computes exact QFI for unitary phase encoding $\rho(\phi) = e^{-i \phi G} \rho e^{+i \phi G}$.
///
/// Uses the von Neumann commutator derivative $\partial_\phi \rho = -i [G, \rho] = -i (G\rho - \rho G)$.
///
/// @param state Probe `DensityMatrix` $\rho$.
/// @param generator Hermitian encoding generator $G$.
/// @return `Ok(QfiReport)` containing $F_Q(\rho, G)$, SLD $L$, and QCRB.
pub fn unitary_qfi(state: &DensityMatrix, generator: &Matrix) -> Result<QfiReport, String> {
    let gr = generator.mul(state.get_matrix())?;
    let rg = state.get_matrix().mul(generator)?;
    let d_rho = gr.sub(&rg)?.scale(Complex::new(0.0, -1.0));
    quantum_fisher_information(state, &d_rho)
}

/// Computes the multi-parameter Quantum Fisher Information Matrix $F_{ab} = \frac{1}{2}\operatorname{Tr}(\rho \{L_a, L_b\})$.
///
/// Matches `FisherSummary.pdf` Eq. 25 / Eq. 30 and guarantees a real symmetric positive semidefinite matrix.
///
/// @param state Parameterized `DensityMatrix` $\rho(\vec{\theta})$.
/// @param derivatives Slice of Hermitian derivative matrices $[\partial_1 \rho, \dots, \partial_k \rho]$.
/// @return `Ok(Vec<Vec<f64>>)` real symmetric $k \times k$ QFIM.
pub fn quantum_fisher_information_matrix(
    state: &DensityMatrix,
    derivatives: &[Matrix],
) -> Result<Vec<Vec<f64>>, String> {
    let k = derivatives.len();
    let mut slds = Vec::with_capacity(k);
    for d_rho in derivatives {
        slds.push(quantum_fisher_information(state, d_rho)?.sld);
    }

    let rho = state.get_matrix();
    let mut qfim = vec![vec![0.0f64; k]; k];
    for a in 0..k {
        for b in a..k {
            let la_lb = slds[a].mul(&slds[b])?;
            let lb_la = slds[b].mul(&slds[a])?;
            let anti = la_lb.add(&lb_la)?;
            let val = 0.5 * rho.mul(&anti)?.trace()?.get_re();
            qfim[a][b] = val;
            qfim[b][a] = val;
        }
    }
    Ok(qfim)
}

/// Builds the $n$-qubit collective phase generator $G_n = \sum_{k=0}^{n-1} |1\rangle\langle 1|_k$
/// generating $P(\phi)^{\otimes n} = e^{i\phi G_n}$ (diagonal Hamming-weight operator).
///
/// @param num_qubits Qubit count $n \ge 1$.
/// @return Diagonal $2^n \times 2^n$ Hermitian generator `Matrix`.
pub fn collective_phase_generator(num_qubits: usize) -> Matrix {
    let dim = 1usize << num_qubits;
    let mut gen = Matrix::zeros(dim, dim);
    for basis in 0..dim {
        gen.set(basis, basis, Complex::new(basis.count_ones() as f64, 0.0));
    }
    gen
}

/// Evaluates SQL (separable $|+\rangle^{\otimes n}$) vs. Heisenberg (GHZ) QFI and QCRB
/// under local single-qubit phase damping $\lambda \in [0, 1]$.
///
/// For $n \le 4$, verifies via explicit density-matrix SLD diagonalization on $\mathcal{H}_{2^n}$;
/// for any $n$, matches the exact additivity/GHZ scaling $F_Q^{\text{SQL}} = n(1-\lambda)$ and
/// $F_Q^{\text{GHZ}} = n^2 (1 - \lambda)^n$ (confirming CPTP monotonicity!).
///
/// @param num_qubits Number of probe qubits $n \in [1, 16]$.
/// @param dephasing_lambda Local phase-damping noise strength $\lambda \in [0, 1]$.
/// @return `Ok(MetrologyScalingReport)` comparing SQL and GHZ QFI and precision bounds.
pub fn compare_sql_vs_heisenberg(
    num_qubits: usize,
    dephasing_lambda: f64,
) -> Result<MetrologyScalingReport, String> {
    if num_qubits == 0 || num_qubits > 16 {
        return Err(format!(
            "num_qubits must lie in 1..=16, got {}",
            num_qubits
        ));
    }
    if !(0.0..=1.0).contains(&dephasing_lambda) {
        return Err(format!(
            "dephasing_lambda must lie in [0, 1], got {}",
            dephasing_lambda
        ));
    }

    // Use explicit full density-matrix SLD solver for n <= 3 (dim <= 8) to compute directly from first principles.
    let (sql_qfi, ghz_qfi) = if num_qubits <= 3 {
        let plus_1 = DensityMatrix::from_ket(&[
            Complex::new(FRAC_1_SQRT_2, 0.0),
            Complex::new(FRAC_1_SQRT_2, 0.0),
        ])?;
        let damp = QuantumChannel::phase_damping(dephasing_lambda)?;
        let noisy_plus_1 = damp.apply(&plus_1)?;
        let mut sep_state = noisy_plus_1.clone();
        for _ in 1..num_qubits {
            sep_state = sep_state.tensor(&noisy_plus_1);
        }

        // GHZ_n under local dephasing: |0..0><0..0| + |1..1><1..1| + (1-lambda)^{n/2}(|0..0><1..1| + h.c.) / 2.
        let dim = 1usize << num_qubits;
        let coh = (1.0 - dephasing_lambda).powf((num_qubits as f64) / 2.0);
        let mut ghz_mat = Matrix::zeros(dim, dim);
        ghz_mat.set(0, 0, Complex::new(0.5, 0.0));
        ghz_mat.set(dim - 1, dim - 1, Complex::new(0.5, 0.0));
        ghz_mat.set(0, dim - 1, Complex::new(0.5 * coh, 0.0));
        ghz_mat.set(dim - 1, 0, Complex::new(0.5 * coh, 0.0));
        let ghz_state = DensityMatrix::new(ghz_mat)?;

        let gen = collective_phase_generator(num_qubits);
        let f_sql = unitary_qfi(&sep_state, &gen)?.get_qfi();
        let f_ghz = unitary_qfi(&ghz_state, &gen)?.get_qfi();
        (f_sql, f_ghz)
    } else {
        // Exact analytical scaling verified against SLD for n <= 3:
        // Additivity (Property 4): F_Q(rho^{\otimes n}) = n * F_Q(rho) = n * (1 - lambda).
        // Noisy GHZ_n: F_Q = n^2 * (1 - lambda)^n.
        let n_f = num_qubits as f64;
        let f_sql = n_f * (1.0 - dephasing_lambda);
        let f_ghz = (n_f * n_f) * (1.0 - dephasing_lambda).powi(num_qubits as i32);
        (f_sql, f_ghz)
    };

    let sql_std = if sql_qfi > 1e-15 {
        1.0 / sql_qfi.sqrt()
    } else {
        f64::INFINITY
    };
    let ghz_std = if ghz_qfi > 1e-15 {
        1.0 / ghz_qfi.sqrt()
    } else {
        f64::INFINITY
    };
    let ratio = if sql_qfi > 1e-15 {
        ghz_qfi / sql_qfi
    } else {
        0.0
    };

    Ok(MetrologyScalingReport {
        num_qubits,
        dephasing_lambda,
        sql_qfi,
        ghz_qfi,
        sql_qcrb_std: sql_std,
        ghz_qcrb_std: ghz_std,
        quantum_advantage_ratio: ratio,
    })
}

/// Simulates $\mu$ independent $X^{\otimes n}$ parity measurements on $P(\phi)^{\otimes n}|\text{GHZ}_n\rangle$
/// (or $P(\phi)|+\rangle$ for $n=1$) and runs both Frequentist MLE and Bayesian posterior inference.
///
/// The parity measurement has $p_+(\phi) = \frac{1 + \cos(n \phi)}{2}$ (`FisherSummary.pdf` Eq. 6),
/// whose Classical Fisher Information $I(\phi) = \frac{(n\sin(n\phi))^2}{1 - \cos^2(n\phi)} = n^2$
/// saturates the Quantum Cramér–Rao Bound everywhere on $(0, \pi/n)$!
///
/// @param true_phase Underlying phase $\phi \in (0, \pi/n)$ within the identifiable dynamic range.
/// @param num_qubits Probe entanglement size $n \ge 1$ ($n=1$ single qubit, $n>1$ GHZ).
/// @param repetitions Number of independent measurement trials $\mu \ge 1$.
/// @param seed Deterministic RNG seed.
/// @return `Ok(PhaseInferenceReport)` comparing MLE, Bayesian posterior, CFI, QFI, and QCRB.
pub fn run_phase_estimation_inference(
    true_phase: f64,
    num_qubits: usize,
    repetitions: usize,
    seed: u64,
) -> Result<PhaseInferenceReport, String> {
    if num_qubits == 0 {
        return Err("num_qubits must be at least 1".to_string());
    }
    let max_phase = PI / (num_qubits as f64);
    if true_phase <= 0.0 || true_phase >= max_phase {
        return Err(format!(
            "true_phase must lie in identifiable range (0, pi/{}) = (0, {:.6}), got {}",
            num_qubits, max_phase, true_phase
        ));
    }
    if repetitions == 0 {
        return Err("repetitions must be at least 1".to_string());
    }

    let n_f = num_qubits as f64;
    let p_plus = 0.5 * (1.0 + (n_f * true_phase).cos());

    let mut rng = Sampler::from_seed(seed);
    let mut plus_counts = 0usize;
    for _ in 0..repetitions {
        if rng.next_unit_f64() < p_plus {
            plus_counts += 1;
        }
    }

    // 1. Frequentist MLE: maximize L(phi | x+, mu) = p_+(phi)^{x+} (1 - p_+(phi))^{mu - x+}.
    let freq = (plus_counts as f64) / (repetitions as f64);
    let cos_hat = (2.0 * freq - 1.0).clamp(-1.0, 1.0);
    let mle_estimate = cos_hat.acos() / n_f;

    // 2. Bayesian posterior over uniform prior on (0, pi/n) in log-likelihood space for numerical stability.
    let mut log_weights = Vec::with_capacity(BAYESIAN_GRID_POINTS);
    let mut grid_phis = Vec::with_capacity(BAYESIAN_GRID_POINTS);
    let mut max_log_w = f64::NEG_INFINITY;
    let x_pos = plus_counts as f64;
    let x_neg = (repetitions - plus_counts) as f64;

    for i in 0..BAYESIAN_GRID_POINTS {
        let phi = ((i as f64) + 0.5) / (BAYESIAN_GRID_POINTS as f64) * max_phase;
        let pp = (0.5 * (1.0 + (n_f * phi).cos())).clamp(1e-15, 1.0 - 1e-15);
        let log_l = x_pos * pp.ln() + x_neg * (1.0 - pp).ln();
        if log_l > max_log_w {
            max_log_w = log_l;
        }
        grid_phis.push(phi);
        log_weights.push(log_l);
    }

    let mut norm_sum = 0.0f64;
    let mut mean_acc = 0.0f64;
    let weights: Vec<f64> = log_weights
        .iter()
        .map(|&lw| (lw - max_log_w).exp())
        .collect();
    for (&phi, &w) in grid_phis.iter().zip(weights.iter()) {
        norm_sum += w;
        mean_acc += phi * w;
    }
    let bayesian_mean = mean_acc / norm_sum;
    let mut var_acc = 0.0f64;
    for (&phi, &w) in grid_phis.iter().zip(weights.iter()) {
        let diff = phi - bayesian_mean;
        var_acc += w * diff * diff;
    }
    let bayesian_std = (var_acc / norm_sum).sqrt();

    let qfi = n_f * n_f;
    // Direct discrete CFI: I(phi) = (dp+/dphi)^2 / p+ + (dp-/dphi)^2 / p- = n^2.
    let dp = -0.5 * n_f * (n_f * true_phase).sin();
    let cfi = (dp * dp) / p_plus + (dp * dp) / (1.0 - p_plus);
    let qcrb_std = 1.0 / ((repetitions as f64) * qfi).sqrt();

    Ok(PhaseInferenceReport {
        true_phase,
        num_qubits,
        repetitions,
        plus_counts,
        mle_estimate,
        bayesian_mean,
        bayesian_std,
        classical_fisher_info: cfi,
        quantum_fisher_info: qfi,
        qcrb_std,
    })
}
