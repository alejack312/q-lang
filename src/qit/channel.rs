//! Quantum channels, Choi–Jamiołkowski isomorphism, Stinespring dilation, POVMs, and Lüders instruments.
//!
//! Directly implements the unified channel formalism from Sorbonne QIT (QM2) and QIOv (Lecture 4):
//! - Kraus form: $\Lambda(\rho) = \sum_i K_i \rho K_i^\dagger$ with $\sum_i K_i^\dagger K_i = I_I$
//! - Choi operator: $J(\Lambda) = \sum_{i,j} |i\rangle\langle j| \otimes \Lambda(|i\rangle\langle j|) \in \mathcal{L}(\mathcal{H}_I \otimes \mathcal{H}_O)$
//! - CP & TP verification via Choi eigenvalues ($J \ge 0$) and output partial trace ($\operatorname{Tr}_O(J) = I_I$)
//! - Minimal Stinespring dilation: isometry $V : \mathcal{H}_I \to \mathcal{H}_O \otimes \mathcal{H}_E$ such that $\Lambda(\rho) = \operatorname{Tr}_E(V \rho V^\dagger)$, plus complementary channel $\Lambda^c(\rho) = \operatorname{Tr}_O(V \rho V^\dagger)$
//! - Generalized measurements (POVMs), Lüders instruments ($\sqrt{M_i} \rho \sqrt{M_i}$), and measure-and-reprepare channels
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends qit::matrix, qit::state, simulator::complex

use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;

/// Tolerance for CPTP, isometry, and POVM completeness checks.
const CHANNEL_TOLERANCE: f64 = 1e-7;

/// Eigenvalue floor for extracting minimal canonical Kraus operators from a Choi matrix.
const KRAUS_RANK_EPSILON: f64 = 1e-12;

/// Linear superoperator $\Lambda : \mathcal{L}(\mathbb{C}^{d_I}) \to \mathcal{L}(\mathbb{C}^{d_O})$
/// represented internally by Kraus operators (or reconstructed from a Choi matrix).
#[derive(Debug, Clone)]
pub struct QuantumChannel {
    input_dim: usize,
    output_dim: usize,
    kraus_operators: Vec<Matrix>,
}

/// Stinespring dilation $V : \mathcal{H}_I \to \mathcal{H}_O \otimes \mathcal{H}_E$ of a quantum channel.
///
/// Satisfies $V^\dagger V = I_I$ and $\Lambda(\rho) = \operatorname{Tr}_E(V \rho V^\dagger)$.
#[derive(Debug, Clone)]
pub struct StinespringDilation {
    input_dim: usize,
    output_dim: usize,
    env_dim: usize,
    isometry: Matrix,
}

impl StinespringDilation {
    /// Returns the input Hilbert space dimension $d_I$.
    ///
    /// @return Input dimension.
    pub fn get_input_dim(&self) -> usize {
        self.input_dim
    }

    /// Returns the output Hilbert space dimension $d_O$.
    ///
    /// @return Output dimension.
    pub fn get_output_dim(&self) -> usize {
        self.output_dim
    }

    /// Returns the minimal Stinespring environment dimension $d_E$ (equal to Kraus rank).
    ///
    /// @return Environment dimension.
    pub fn get_env_dim(&self) -> usize {
        self.env_dim
    }

    /// Returns a shared reference to the $(d_O \cdot d_E) \times d_I$ Stinespring isometry $V$.
    ///
    /// @return Reference to isometry `Matrix`.
    pub fn get_isometry(&self) -> &Matrix {
        &self.isometry
    }

    /// Verifies the isometry condition $V^\dagger V = I_{d_I}$ within `CHANNEL_TOLERANCE`.
    ///
    /// @return `true` if $V$ is a valid isometry.
    pub fn is_valid_isometry(&self) -> bool {
        self.isometry
            .dagger()
            .mul(&self.isometry)
            .is_ok_and(|prod| prod.approx_eq(&Matrix::identity(self.input_dim), CHANNEL_TOLERANCE))
    }

    /// Evolves $\rho$ via $\operatorname{Tr}_E(V \rho V^\dagger)$, matching the original channel $\Lambda(\rho)$.
    ///
    /// @param state Input `DensityMatrix` on $\mathcal{H}_I$.
    /// @return Output `DensityMatrix` on $\mathcal{H}_O$.
    pub fn apply(&self, state: &DensityMatrix) -> Result<DensityMatrix, String> {
        let joint = self
            .isometry
            .mul(state.get_matrix())?
            .mul(&self.isometry.dagger())?;
        let reduced = joint.partial_trace_b(self.output_dim, self.env_dim)?;
        DensityMatrix::new(reduced)
    }

    /// Evaluates the complementary channel $\Lambda^c(\rho) = \operatorname{Tr}_O(V \rho V^\dagger)$ on the environment.
    ///
    /// @param state Input `DensityMatrix` on $\mathcal{H}_I$.
    /// @return Environment `DensityMatrix` on $\mathcal{H}_E$.
    pub fn apply_complementary(&self, state: &DensityMatrix) -> Result<DensityMatrix, String> {
        let joint = self
            .isometry
            .mul(state.get_matrix())?
            .mul(&self.isometry.dagger())?;
        let reduced = joint.partial_trace_a(self.output_dim, self.env_dim)?;
        DensityMatrix::new(reduced)
    }
}

impl QuantumChannel {
    /// Constructs a `QuantumChannel` from a non-empty list of $d_O \times d_I$ Kraus operators.
    ///
    /// Note: does not reject non-TP operator lists so callers can inspect `is_trace_preserving()`.
    ///
    /// @param kraus_operators Vector of Kraus operators $\{K_k\}$.
    /// @return `Ok(QuantumChannel)` or `Err(String)` if empty or shapes disagree.
    pub fn from_kraus(kraus_operators: Vec<Matrix>) -> Result<Self, String> {
        if kraus_operators.is_empty() {
            return Err("QuantumChannel requires at least one Kraus operator".to_string());
        }
        let output_dim = kraus_operators[0].get_rows();
        let input_dim = kraus_operators[0].get_cols();
        for op in &kraus_operators {
            if op.get_rows() != output_dim || op.get_cols() != input_dim {
                return Err("All Kraus operators must share identical (output_dim x input_dim) shape".to_string());
            }
        }
        Ok(Self {
            input_dim,
            output_dim,
            kraus_operators,
        })
    }

    /// Reconstructs a `QuantumChannel` from its Choi operator $J(\Lambda) \in \mathcal{L}(\mathcal{H}_I \otimes \mathcal{H}_O)$.
    ///
    /// Uses eigendecomposition $J(\Lambda) = \sum_k \lambda_k |v_k\rangle\langle v_k|$ to extract
    /// minimal canonical Kraus operators $K_k = \sqrt{\lambda_k}\,\operatorname{mat}(|v_k\rangle)$
    /// where entry `(out_row, in_col)` corresponds to index `in_col * output_dim + out_row` in $|v_k\rangle$.
    ///
    /// @param choi Hermitian positive semidefinite Choi matrix of shape `(d_I*d_O) x (d_I*d_O)`.
    /// @param input_dim Input Hilbert space dimension $d_I$.
    /// @param output_dim Output Hilbert space dimension $d_O$.
    /// @return `Ok(QuantumChannel)` or `Err(String)` if `choi` is not positive semidefinite (not CP).
    pub fn from_choi(choi: &Matrix, input_dim: usize, output_dim: usize) -> Result<Self, String> {
        let expected = input_dim * output_dim;
        if choi.get_rows() != expected || choi.get_cols() != expected {
            return Err(format!(
                "Choi matrix must be {}x{} for dims ({} -> {}), got {}x{}",
                expected,
                expected,
                input_dim,
                output_dim,
                choi.get_rows(),
                choi.get_cols()
            ));
        }
        let spec = choi.hermitian_eigen()?;
        if let Some(&min_ev) = spec.get_eigenvalues().last() {
            if min_ev < -CHANNEL_TOLERANCE {
                return Err(format!(
                    "Choi matrix is not positive semidefinite (min eigenvalue {:.6e}); map is not completely positive",
                    min_ev
                ));
            }
        }

        let mut kraus = Vec::new();
        for (idx, &lam) in spec.get_eigenvalues().iter().enumerate() {
            if lam <= KRAUS_RANK_EPSILON {
                continue;
            }
            let weight = lam.sqrt();
            let vec_k = spec.get_eigenvector_column(idx);
            let mut k_mat = Matrix::zeros(output_dim, input_dim);
            // Under J = sum_{ij} |i><j| \otimes K |i><j| K^dag = |vec(K)><vec(K)|,
            // element (i * d_O + o) of |vec(K)> is K_{o, i}.
            for in_col in 0..input_dim {
                for out_row in 0..output_dim {
                    k_mat.set(
                        out_row,
                        in_col,
                        vec_k[in_col * output_dim + out_row].scale(weight),
                    );
                }
            }
            kraus.push(k_mat);
        }
        if kraus.is_empty() {
            kraus.push(Matrix::zeros(output_dim, input_dim));
        }
        Self::from_kraus(kraus)
    }

    /// Constructs the unitary channel $\mathcal{U}(\rho) = U \rho U^\dagger$.
    ///
    /// @param unitary Unitary matrix $U$.
    /// @return Single-Kraus unitary `QuantumChannel`.
    pub fn unitary(unitary: Matrix) -> Result<Self, String> {
        Self::from_kraus(vec![unitary])
    }

    /// Constructs the single-qubit depolarizing channel $\mathcal{D}_p(\rho) = (1 - p)\rho + \frac{p}{3}(X\rho X + Y\rho Y + Z\rho Z)$.
    ///
    /// @param prob Depolarizing probability $p \in [0, 1]$.
    /// @return Depolarizing `QuantumChannel`.
    pub fn depolarizing(prob: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&prob) {
            return Err(format!("Depolarizing probability must lie in [0, 1], got {}", prob));
        }
        let k0 = Matrix::identity(2).scale(Complex::new((1.0 - prob).sqrt(), 0.0));
        let p3 = (prob / 3.0).sqrt();
        let kx = Matrix::from_entries(
            2,
            2,
            vec![Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
        )?
        .scale(Complex::new(p3, 0.0));
        let ky = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ZERO,
                Complex::new(0.0, -1.0),
                Complex::I,
                Complex::ZERO,
            ],
        )?
        .scale(Complex::new(p3, 0.0));
        let kz = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(-1.0, 0.0),
            ],
        )?
        .scale(Complex::new(p3, 0.0));
        Self::from_kraus(vec![k0, kx, ky, kz])
    }

    /// Constructs the single-qubit amplitude damping (energy relaxation) channel with parameter $\gamma \in [0, 1]$.
    ///
    /// Uses $K_0 = |0\rangle\langle 0| + \sqrt{1-\gamma}|1\rangle\langle 1|$ and $K_1 = \sqrt{\gamma}|0\rangle\langle 1|$
    /// matching Sorbonne QIT study note 03.
    ///
    /// @param gamma Decay probability $\gamma \in [0, 1]$.
    /// @return Amplitude damping `QuantumChannel`.
    pub fn amplitude_damping(gamma: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&gamma) {
            return Err(format!("Amplitude damping gamma must lie in [0, 1], got {}", gamma));
        }
        let k0 = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new((1.0 - gamma).sqrt(), 0.0),
            ],
        )?;
        let k1 = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ZERO,
                Complex::new(gamma.sqrt(), 0.0),
                Complex::ZERO,
                Complex::ZERO,
            ],
        )?;
        Self::from_kraus(vec![k0, k1])
    }

    /// Constructs the single-qubit phase damping (dephasing) channel with parameter $\lambda \in [0, 1]$.
    ///
    /// Uses $K_0 = |0\rangle\langle 0| + \sqrt{1-\lambda}|1\rangle\langle 1|$ and $K_1 = \sqrt{\lambda}|1\rangle\langle 1|$.
    ///
    /// @param lambda Dephasing parameter $\lambda \in [0, 1]$.
    /// @return Phase damping `QuantumChannel`.
    pub fn phase_damping(lambda: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&lambda) {
            return Err(format!("Phase damping lambda must lie in [0, 1], got {}", lambda));
        }
        let k0 = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new((1.0 - lambda).sqrt(), 0.0),
            ],
        )?;
        let k1 = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ZERO,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(lambda.sqrt(), 0.0),
            ],
        )?;
        Self::from_kraus(vec![k0, k1])
    }

    /// Constructs the single-qubit bit-flip channel $\mathcal{E}_p(\rho) = (1-p)\rho + p X\rho X$.
    ///
    /// @param prob Bit-flip probability $p \in [0, 1]$.
    /// @return Bit-flip `QuantumChannel`.
    pub fn bit_flip(prob: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&prob) {
            return Err(format!("Bit-flip probability must lie in [0, 1], got {}", prob));
        }
        let k0 = Matrix::identity(2).scale(Complex::new((1.0 - prob).sqrt(), 0.0));
        let k1 = Matrix::from_entries(
            2,
            2,
            vec![Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
        )?
        .scale(Complex::new(prob.sqrt(), 0.0));
        Self::from_kraus(vec![k0, k1])
    }

    /// Constructs the single-qubit phase-flip channel $\mathcal{Z}_p(\rho) = (1-p)\rho + p Z\rho Z$.
    ///
    /// @param prob Phase-flip probability $p \in [0, 1]$.
    /// @return Phase-flip `QuantumChannel`.
    pub fn phase_flip(prob: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&prob) {
            return Err(format!("Phase-flip probability must lie in [0, 1], got {}", prob));
        }
        let k0 = Matrix::identity(2).scale(Complex::new((1.0 - prob).sqrt(), 0.0));
        let k1 = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(-1.0, 0.0),
            ],
        )?
        .scale(Complex::new(prob.sqrt(), 0.0));
        Self::from_kraus(vec![k0, k1])
    }

    /// Constructs the completely dephasing channel $\Delta(\rho) = \sum_{i=0}^{d-1} |i\rangle\langle i|\rho|i\rangle\langle i|$.
    ///
    /// @param dim Hilbert space dimension $d \ge 1$.
    /// @return Completely dephasing (entanglement-breaking) `QuantumChannel`.
    pub fn completely_dephasing(dim: usize) -> Result<Self, String> {
        if dim == 0 {
            return Err("Dimension must be at least 1".to_string());
        }
        let mut kraus = Vec::with_capacity(dim);
        for i in 0..dim {
            let mut proj = Matrix::zeros(dim, dim);
            proj.set(i, i, Complex::ONE);
            kraus.push(proj);
        }
        Self::from_kraus(kraus)
    }

    /// Returns input dimension $d_I$.
    ///
    /// @return Input dimension.
    pub fn get_input_dim(&self) -> usize {
        self.input_dim
    }

    /// Returns output dimension $d_O$.
    ///
    /// @return Output dimension.
    pub fn get_output_dim(&self) -> usize {
        self.output_dim
    }

    /// Returns an immutable slice of this channel's Kraus operators.
    ///
    /// @return Slice of Kraus `Matrix` operators.
    pub fn get_kraus_operators(&self) -> &[Matrix] {
        &self.kraus_operators
    }

    /// Applies the channel $\Lambda(\rho) = \sum_k K_k \rho K_k^\dagger$ to an arbitrary matrix `op`.
    ///
    /// @param op Linear operator in $\mathcal{L}(\mathbb{C}^{d_I})$.
    /// @return Transformed matrix in $\mathcal{L}(\mathbb{C}^{d_O})$.
    pub fn apply_matrix(&self, op: &Matrix) -> Result<Matrix, String> {
        if op.get_rows() != self.input_dim || op.get_cols() != self.input_dim {
            return Err(format!(
                "Channel expects {}x{} input operator, got {}x{}",
                self.input_dim,
                self.input_dim,
                op.get_rows(),
                op.get_cols()
            ));
        }
        let mut acc = Matrix::zeros(self.output_dim, self.output_dim);
        for k in &self.kraus_operators {
            let term = k.mul(op)?.mul(&k.dagger())?;
            acc = acc.add(&term)?;
        }
        Ok(acc)
    }

    /// Applies this CPTP channel to a `DensityMatrix`, returning a validated output `DensityMatrix`.
    ///
    /// @param state Input `DensityMatrix`.
    /// @return Output `DensityMatrix`.
    pub fn apply(&self, state: &DensityMatrix) -> Result<DensityMatrix, String> {
        let out = self.apply_matrix(state.get_matrix())?;
        DensityMatrix::new(out)
    }

    /// Computes the Choi–Jamiołkowski operator $J(\Lambda) = \sum_{i,j} |i\rangle\langle j| \otimes \Lambda(|i\rangle\langle j|)$.
    ///
    /// Matches Quintino QIOv Lecture 4 Definition 14 (Eq. 53) exactly: a $(d_I d_O) \times (d_I d_O)$
    /// block matrix whose $(i, j)$ block of size $d_O \times d_O$ equals $\Lambda(|i\rangle\langle j|)$.
    ///
    /// @return Choi `Matrix` in $\mathcal{L}(\mathcal{H}_I \otimes \mathcal{H}_O)$.
    pub fn choi_matrix(&self) -> Result<Matrix, String> {
        let d_i = self.input_dim;
        let d_o = self.output_dim;
        let mut choi = Matrix::zeros(d_i * d_o, d_i * d_o);

        for i in 0..d_i {
            for j in 0..d_i {
                let mut e_ij = Matrix::zeros(d_i, d_i);
                e_ij.set(i, j, Complex::ONE);
                let block = self.apply_matrix(&e_ij)?;
                for r in 0..d_o {
                    for c in 0..d_o {
                        choi.set(i * d_o + r, j * d_o + c, block.get(r, c));
                    }
                }
            }
        }
        Ok(choi)
    }

    /// Checks complete positivity via the Choi theorem ($J(\Lambda) \ge 0$).
    ///
    /// @return `true` iff every eigenvalue of $J(\Lambda)$ is $\ge -\text{CHANNEL\_TOLERANCE}$.
    pub fn is_completely_positive(&self) -> Result<bool, String> {
        let choi = self.choi_matrix()?;
        let spec = choi.hermitian_eigen()?;
        let min_ev = spec.get_eigenvalues().last().copied().unwrap_or(0.0);
        Ok(min_ev >= -CHANNEL_TOLERANCE)
    }

    /// Checks trace preservation via the Choi partial-trace theorem ($\operatorname{Tr}_O(J(\Lambda)) = I_I$).
    ///
    /// @return `true` iff $\operatorname{Tr}_O(J(\Lambda)) = I_{d_I}$ within tolerance.
    pub fn is_trace_preserving(&self) -> Result<bool, String> {
        let choi = self.choi_matrix()?;
        let tr_o = choi.partial_trace_b(self.input_dim, self.output_dim)?;
        Ok(tr_o.approx_eq(&Matrix::identity(self.input_dim), CHANNEL_TOLERANCE))
    }

    /// Checks whether this map is both Completely Positive and Trace Preserving (CPTP).
    ///
    /// @return `true` iff valid quantum channel.
    pub fn is_cptp(&self) -> Result<bool, String> {
        Ok(self.is_completely_positive()? && self.is_trace_preserving()?)
    }

    /// Computes the minimal Kraus rank (rank of the Choi matrix $J(\Lambda)$).
    ///
    /// @return Number of strictly positive eigenvalues of $J(\Lambda)$.
    pub fn kraus_rank(&self) -> Result<usize, String> {
        let choi = self.choi_matrix()?;
        let spec = choi.hermitian_eigen()?;
        Ok(spec
            .get_eigenvalues()
            .iter()
            .filter(|&&ev| ev > KRAUS_RANK_EPSILON)
            .count())
    }

    /// Tests whether a qubit channel ($d_I = d_O = 2$) is entanglement-breaking via the Horodecki PPT criterion on $J(\Lambda)$.
    ///
    /// By the Horodecki–Shor–Ruskai theorem, a channel is entanglement-breaking iff its normalized
    /// Choi state $J(\Lambda)/d_I$ is separable; for $2 \times 2$ systems, separability is equivalent to PPT.
    ///
    /// @return `Ok(true)` if entanglement-breaking, `Ok(false)` if not, or `Err(String)` if dimensions exceed $2 \times 3$.
    pub fn is_entanglement_breaking(&self) -> Result<bool, String> {
        if self.input_dim * self.output_dim > 6 {
            return Err(
                "Exact PPT entanglement-breaking check is necessary & sufficient only for d_I * d_O <= 6"
                    .to_string(),
            );
        }
        let choi = self.choi_matrix()?;
        let normalized = choi.scale(Complex::new(1.0 / (self.input_dim as f64), 0.0));
        let choi_state = DensityMatrix::new(normalized)?;
        choi_state.is_ppt(self.input_dim, self.output_dim)
    }

    /// Constructs the minimal Stinespring dilation $V : \mathcal{H}_I \to \mathcal{H}_O \otimes \mathcal{H}_E$.
    ///
    /// Extracts minimal canonical Kraus operators $\{K_0, \dots, K_{r-1}\}$ from the Choi matrix
    /// and stacks $V = \sum_{k=0}^{r-1} K_k \otimes |k\rangle_E$ so $\operatorname{Tr}_E(V \rho V^\dagger) = \Lambda(\rho)$.
    ///
    /// @return `Ok(StinespringDilation)` with verified minimal environment dimension $r$.
    pub fn stinespring(&self) -> Result<StinespringDilation, String> {
        let choi = self.choi_matrix()?;
        let canonical = Self::from_choi(&choi, self.input_dim, self.output_dim)?;
        let env_dim = canonical.kraus_operators.len();
        let mut isometry = Matrix::zeros(self.output_dim * env_dim, self.input_dim);

        // V = sum_k K_k \otimes |k>_E maps |in> -> sum_{o, k} (K_k)_{o, in} |o, k>.
        for (k_idx, k_op) in canonical.kraus_operators.iter().enumerate() {
            for out_row in 0..self.output_dim {
                for in_col in 0..self.input_dim {
                    isometry.set(out_row * env_dim + k_idx, in_col, k_op.get(out_row, in_col));
                }
            }
        }

        Ok(StinespringDilation {
            input_dim: self.input_dim,
            output_dim: self.output_dim,
            env_dim,
            isometry,
        })
    }

    /// Composes two channels sequentially: `(after ∘ self)(ρ) = after(self(ρ))`.
    ///
    /// @param after Subsequent channel whose `input_dim == self.output_dim`.
    /// @return Composed `QuantumChannel`.
    pub fn compose(&self, after: &Self) -> Result<Self, String> {
        if self.output_dim != after.input_dim {
            return Err(format!(
                "Cannot compose channels: output dim {} != next input dim {}",
                self.output_dim, after.input_dim
            ));
        }
        let mut composed = Vec::with_capacity(self.kraus_operators.len() * after.kraus_operators.len());
        for k_after in &after.kraus_operators {
            for k_first in &self.kraus_operators {
                composed.push(k_after.mul(k_first)?);
            }
        }
        Self::from_kraus(composed)
    }

    /// Forms the parallel tensor product channel $\Lambda_1 \otimes \Lambda_2$.
    ///
    /// Kraus operators are $\{K_i \otimes L_j\}$ for all $K_i \in \Lambda_1$ and $L_j \in \Lambda_2$.
    ///
    /// @param other Right-hand `QuantumChannel`.
    /// @return Composite tensor-product `QuantumChannel`.
    pub fn tensor(&self, other: &Self) -> Result<Self, String> {
        let mut kraus = Vec::with_capacity(self.kraus_operators.len() * other.kraus_operators.len());
        for k_a in &self.kraus_operators {
            for k_b in &other.kraus_operators {
                kraus.push(k_a.tensor(k_b));
            }
        }
        Self::from_kraus(kraus)
    }
}

/// Outcome returned by applying a Lüders quantum instrument to a `DensityMatrix`.
#[derive(Debug, Clone)]
pub struct InstrumentOutcome {
    index: usize,
    probability: f64,
    post_state: Option<DensityMatrix>,
}

impl InstrumentOutcome {
    /// Returns the classical outcome index.
    ///
    /// @return Zero-based outcome index.
    pub fn get_index(&self) -> usize {
        self.index
    }

    /// Returns the Born-rule probability $p_i = \operatorname{Tr}(\rho M_i)$.
    ///
    /// @return Probability in `[0, 1]`.
    pub fn get_probability(&self) -> f64 {
        self.probability
    }

    /// Returns the normalized post-measurement state $\rho_i$ when $p_i > 0$.
    ///
    /// @return `Some(&DensityMatrix)` if outcome has non-zero probability, else `None`.
    pub fn get_post_state(&self) -> Option<&DensityMatrix> {
        self.post_state.as_ref()
    }
}

/// Generalized measurement (Positive Operator-Valued Measure) $\{M_i \ge 0, \sum_i M_i = I\}$.
#[derive(Debug, Clone)]
pub struct Povm {
    dim: usize,
    effects: Vec<Matrix>,
}

impl Povm {
    /// Constructs a validated `Povm` from a list of positive semidefinite effect operators summing to $I$.
    ///
    /// @param effects Vector of effect matrices $\{M_i\}$.
    /// @return `Ok(Povm)` or `Err(String)` if any effect is not PSD or $\sum_i M_i \ne I$.
    pub fn new(effects: Vec<Matrix>) -> Result<Self, String> {
        if effects.is_empty() {
            return Err("POVM must contain at least one effect operator".to_string());
        }
        let dim = effects[0].get_rows();
        let mut sum = Matrix::zeros(dim, dim);
        for (idx, eff) in effects.iter().enumerate() {
            if eff.get_rows() != dim || eff.get_cols() != dim {
                return Err(format!("POVM effect {} has mismatched shape", idx));
            }
            let spec = eff.hermitian_eigen()?;
            if let Some(&min_ev) = spec.get_eigenvalues().last() {
                if min_ev < -CHANNEL_TOLERANCE {
                    return Err(format!(
                        "POVM effect {} is not positive semidefinite (min eigenvalue {:.6e})",
                        idx, min_ev
                    ));
                }
            }
            sum = sum.add(eff)?;
        }
        if !sum.approx_eq(&Matrix::identity(dim), CHANNEL_TOLERANCE) {
            return Err("POVM effects do not sum to the identity operator".to_string());
        }
        Ok(Self { dim, effects })
    }

    /// Returns the Hilbert-space dimension $d$ acted on by this POVM.
    ///
    /// @return Dimension $d$.
    pub fn get_dim(&self) -> usize {
        self.dim
    }

    /// Returns an immutable slice of all positive semidefinite effect matrices $\{M_i\}$.
    ///
    /// @return Slice of effect `Matrix` operators.
    pub fn get_effects(&self) -> &[Matrix] {
        &self.effects
    }

    /// Constructs the $d$-outcome projective computational-basis POVM $\{|k\rangle\langle k|\}_{k=0}^{d-1}$.
    ///
    /// @param dim Hilbert-space dimension $d \ge 1$.
    /// @return Projective computational-basis `Povm`.
    pub fn computational(dim: usize) -> Result<Self, String> {
        if dim == 0 {
            return Err("POVM dimension must be at least 1".to_string());
        }
        let mut effects = Vec::with_capacity(dim);
        for k in 0..dim {
            let mut proj = Matrix::zeros(dim, dim);
            proj.set(k, k, Complex::ONE);
            effects.push(proj);
        }
        Self::new(effects)
    }

    /// Constructs the single-qubit Pauli-X projective POVM $\{|+\rangle\langle +|, |-\rangle\langle -|\}$.
    ///
    /// @return Two-outcome Pauli-X `Povm`.
    pub fn pauli_x() -> Result<Self, String> {
        let plus = [
            Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ];
        let minus = [
            Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex::new(-std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ];
        Self::new(vec![
            Matrix::outer_product(&plus, &plus),
            Matrix::outer_product(&minus, &minus),
        ])
    }

    /// Constructs the single-qubit Pauli-Y projective POVM $\{|+i\rangle\langle +i|, |-i\rangle\langle -i|\}$.
    ///
    /// @return Two-outcome Pauli-Y `Povm`.
    pub fn pauli_y() -> Result<Self, String> {
        let plus_i = [
            Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex::new(0.0, std::f64::consts::FRAC_1_SQRT_2),
        ];
        let minus_i = [
            Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex::new(0.0, -std::f64::consts::FRAC_1_SQRT_2),
        ];
        Self::new(vec![
            Matrix::outer_product(&plus_i, &plus_i),
            Matrix::outer_product(&minus_i, &minus_i),
        ])
    }

    /// Constructs the single-qubit Pauli-Z projective POVM $\{|0\rangle\langle 0|, |1\rangle\langle 1|\}$.
    ///
    /// @return Two-outcome Pauli-Z `Povm`.
    pub fn pauli_z() -> Result<Self, String> {
        Self::computational(2)
    }

    /// Constructs the 3-outcome optimal Unambiguous State Discrimination (USD) POVM for $|0\rangle$ vs $|+\rangle$.
    ///
    /// From Sorbonne QIT TD2: conclusively identifies $|0\rangle$ or $|+\rangle$ with zero false positives,
    /// achieving optimal inconclusive probability $p_? = |\langle 0 | + \rangle| = 1/\sqrt{2} \approx 0.7071$.
    ///
    /// @return Validated 3-effect USD `Povm` (`[E_0, E_+, E_?]`).
    pub fn usd_zero_vs_plus() -> Result<Self, String> {
        // Optimal Ivanovic-Dieks-Peres coefficient alpha = 1 / (1 + |<0|+>|) = 2 - sqrt(2).
        let alpha = 2.0 - 2.0f64.sqrt();
        // E_0 detects |0> by projecting onto |-> (orthogonal to |+>).
        let minus = [
            Complex::new(std::f64::consts::FRAC_1_SQRT_2, 0.0),
            Complex::new(-std::f64::consts::FRAC_1_SQRT_2, 0.0),
        ];
        // E_+ detects |+> by projecting onto |1> (orthogonal to |0>).
        let one = [Complex::ZERO, Complex::ONE];

        let e0 = Matrix::outer_product(&minus, &minus).scale(Complex::new(alpha, 0.0));
        let e1 = Matrix::outer_product(&one, &one).scale(Complex::new(alpha, 0.0));
        let e_inc = Matrix::identity(2).sub(&e0)?.sub(&e1)?;
        Self::new(vec![e0, e1, e_inc])
    }

    /// Computes Born-rule probabilities $p(i | \rho) = \operatorname{Tr}(\rho M_i)$ for every POVM effect.
    ///
    /// @param state Measured `DensityMatrix`.
    /// @return Vector of outcome probabilities summing to 1.0.
    pub fn probabilities(&self, state: &DensityMatrix) -> Result<Vec<f64>, String> {
        if state.get_dim() != self.dim {
            return Err("State dimension does not match POVM dimension".to_string());
        }
        let mut probs = Vec::with_capacity(self.effects.len());
        for eff in &self.effects {
            let p = state.get_matrix().mul(eff)?.trace()?.get_re().max(0.0);
            probs.push(p);
        }
        Ok(probs)
    }

    /// Applies the Lüders quantum instrument $\mathcal{L}_i(\rho) = \sqrt{M_i} \rho \sqrt{M_i}$ (Quintino Def. 17).
    ///
    /// @param state Input `DensityMatrix`.
    /// @return Vector of `InstrumentOutcome` containing probabilities and normalized post-measurement states.
    pub fn luders_instrument(&self, state: &DensityMatrix) -> Result<Vec<InstrumentOutcome>, String> {
        if state.get_dim() != self.dim {
            return Err("State dimension does not match POVM dimension".to_string());
        }
        let mut outcomes = Vec::with_capacity(self.effects.len());
        for (index, eff) in self.effects.iter().enumerate() {
            let sqrt_m = eff.psd_sqrt()?;
            let unnorm = sqrt_m.mul(state.get_matrix())?.mul(&sqrt_m)?;
            let prob = unnorm.trace()?.get_re().max(0.0);
            let post_state = if prob > 1e-12 {
                let normalized = unnorm.scale(Complex::new(1.0 / prob, 0.0));
                Some(DensityMatrix::new(normalized)?)
            } else {
                None
            };
            outcomes.push(InstrumentOutcome {
                index,
                probability: prob,
                post_state,
            });
        }
        Ok(outcomes)
    }

    /// Converts this POVM into a quantum-to-classical channel $\mathcal{C}(\rho) = \sum_i \operatorname{Tr}(\rho M_i)|i\rangle\langle i|$ (Quintino Eq. 73).
    ///
    /// @return Equivalent quantum-to-classical `QuantumChannel` of shape $d \to N$.
    pub fn as_quantum_channel(&self) -> Result<QuantumChannel, String> {
        let num_outcomes = self.effects.len();
        let mut kraus = Vec::new();
        for (outcome_idx, eff) in self.effects.iter().enumerate() {
            let spec = eff.hermitian_eigen()?;
            for (eig_idx, &lam) in spec.get_eigenvalues().iter().enumerate() {
                if lam <= KRAUS_RANK_EPSILON {
                    continue;
                }
                let weight = lam.sqrt();
                let vec_v = spec.get_eigenvector_column(eig_idx);
                // Kraus op |outcome_idx> <v| * sqrt(lam)
                let mut k_mat = Matrix::zeros(num_outcomes, self.dim);
                for col in 0..self.dim {
                    k_mat.set(outcome_idx, col, vec_v[col].conj().scale(weight));
                }
                kraus.push(k_mat);
            }
        }
        QuantumChannel::from_kraus(kraus)
    }
}
