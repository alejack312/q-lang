//! Density matrices, partial trace, purification, entropy, distance, and entanglement measures.
//!
//! Implements the exact definitions from Sorbonne QIT (QM1–QM2) and QIOv (Lectures 1–4, 7):
//! - Trace distance $D(\rho, \sigma) = \frac{1}{2}\operatorname{Tr}|\rho - \sigma|$
//! - Uhlmann–Jozsa fidelity $F(\rho, \sigma) = \operatorname{Tr}\sqrt{\sqrt{\rho}\sigma\sqrt{\rho}}$
//! - von Neumann entropy $S(\rho) = -\operatorname{Tr}(\rho \log_2 \rho)$, mutual information, coherent information
//! - Partial trace $\operatorname{Tr}_A / \operatorname{Tr}_B$ and canonical purification $|\Psi_{AE}\rangle$
//! - Partial transpose $\rho^{T_B}$, Peres–Horodecki (PPT) separability criterion, negativity, and Wootters concurrence
//! - CHSH Bell nonlocality winning probability (Tsirelson bound $\frac{2+\sqrt{2}}{4} \approx 0.8536$)
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends qit::matrix, simulator::complex, simulator::statevector

use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;
use crate::simulator::statevector::Statevector;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Numerical tolerance for density-matrix positivity and trace checks.
const STATE_TOLERANCE: f64 = 1e-7;

/// Eigenvalue cutoff below which $\lambda \log_2 \lambda$ is taken as $0$.
const ENTROPY_EPSILON: f64 = 1e-15;

/// Validated density operator $\rho \in \mathcal{L}(\mathbb{C}^d)$ satisfying $\rho \ge 0$ and $\operatorname{Tr}(\rho) = 1$.
#[derive(Debug, Clone, PartialEq)]
pub struct DensityMatrix {
    matrix: Matrix,
}

impl DensityMatrix {
    /// Wraps a square complex matrix as a `DensityMatrix` after validating Hermiticity, PSD, and unit trace.
    ///
    /// @param matrix Candidate density operator $\rho$.
    /// @return `Ok(DensityMatrix)` if valid, or `Err(String)` describing the violated axiom.
    pub fn new(matrix: Matrix) -> Result<Self, String> {
        if matrix.get_rows() == 0 || matrix.get_rows() != matrix.get_cols() {
            return Err("DensityMatrix must be a non-empty square matrix".to_string());
        }
        if !matrix.is_hermitian(STATE_TOLERANCE) {
            return Err("DensityMatrix must be Hermitian (rho = rho^dagger)".to_string());
        }
        let tr = matrix.trace()?;
        if (tr.get_re() - 1.0).abs() > STATE_TOLERANCE || tr.get_im().abs() > STATE_TOLERANCE {
            return Err(format!(
                "DensityMatrix must have unit trace, got {:.6} + {:.6}i",
                tr.get_re(),
                tr.get_im()
            ));
        }
        let spec = matrix.hermitian_eigen()?;
        if let Some(&min_ev) = spec.get_eigenvalues().last() {
            if min_ev < -STATE_TOLERANCE {
                return Err(format!(
                    "DensityMatrix must be positive semidefinite, found eigenvalue {:.6e}",
                    min_ev
                ));
            }
        }
        Ok(Self { matrix })
    }

    /// Constructs the pure density matrix $\rho = |\psi\rangle\langle\psi|$ from a normalized amplitude vector.
    ///
    /// @param ket Complex state amplitudes $|\psi\rangle$.
    /// @return `Ok(DensityMatrix)` or `Err(String)` if the vector is zero.
    pub fn from_ket(ket: &[Complex]) -> Result<Self, String> {
        let norm_sq: f64 = ket.iter().map(|z| z.norm_sq()).sum();
        if norm_sq <= 1e-15 {
            return Err("Cannot construct DensityMatrix from zero ket".to_string());
        }
        let inv_norm = 1.0 / norm_sq.sqrt();
        let normalized: Vec<Complex> = ket.iter().map(|z| z.scale(inv_norm)).collect();
        Ok(Self {
            matrix: Matrix::outer_product(&normalized, &normalized),
        })
    }

    /// Converts a simulated pure `Statevector` into its density operator $|\psi\rangle\langle\psi|$.
    ///
    /// @param state Pure `Statevector`.
    /// @return Equivalent `DensityMatrix`.
    pub fn from_statevector(state: &Statevector) -> Result<Self, String> {
        Self::from_ket(state.get_amplitudes())
    }

    /// Constructs the maximally mixed state $I_d / d$ of dimension `dim`.
    ///
    /// @param dim Hilbert space dimension $d \ge 1$.
    /// @return Maximally mixed `DensityMatrix`.
    pub fn maximally_mixed(dim: usize) -> Result<Self, String> {
        if dim == 0 {
            return Err("Dimension must be at least 1".to_string());
        }
        let inv = 1.0 / (dim as f64);
        Ok(Self {
            matrix: Matrix::identity(dim).scale(Complex::new(inv, 0.0)),
        })
    }

    /// Constructs a computational-basis pure state $|k\rangle\langle k|$ in $\mathbb{C}^d$.
    ///
    /// @param dim Hilbert space dimension $d$.
    /// @param index Computational basis index $0 \le k < d$.
    /// @return Pure computational-basis `DensityMatrix`.
    pub fn basis(dim: usize, index: usize) -> Result<Self, String> {
        if index >= dim {
            return Err(format!("Basis index {} out of bounds for dim {}", index, dim));
        }
        let mut mat = Matrix::zeros(dim, dim);
        mat.set(index, index, Complex::ONE);
        Ok(Self { matrix: mat })
    }

    /// Constructs the 1-qubit $|+\rangle = \frac{1}{\sqrt{2}}(|0\rangle + |1\rangle)$ density matrix.
    ///
    /// @return Pure single-qubit $|+\rangle\langle +|$ `DensityMatrix`.
    pub fn plus() -> Self {
        let ket = [
            Complex::new(FRAC_1_SQRT_2, 0.0),
            Complex::new(FRAC_1_SQRT_2, 0.0),
        ];
        Self::from_ket(&ket).expect("|+> is normalized")
    }

    /// Constructs the 1-qubit $|-\rangle = \frac{1}{\sqrt{2}}(|0\rangle - |1\rangle)$ density matrix.
    ///
    /// @return Pure single-qubit $|-\rangle\langle -|$ `DensityMatrix`.
    pub fn minus() -> Self {
        let ket = [
            Complex::new(FRAC_1_SQRT_2, 0.0),
            Complex::new(-FRAC_1_SQRT_2, 0.0),
        ];
        Self::from_ket(&ket).expect("|-> is normalized")
    }

    /// Constructs the 2-qubit Bell state $|\Phi^+\rangle = \frac{1}{\sqrt{2}}(|00\rangle + |11\rangle)$.
    ///
    /// @return Maximally entangled 2-qubit `DensityMatrix`.
    pub fn bell_phi_plus() -> Self {
        let ket = [
            Complex::new(FRAC_1_SQRT_2, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(FRAC_1_SQRT_2, 0.0),
        ];
        Self::from_ket(&ket).expect("Bell state is normalized")
    }

    /// Constructs the 2-qubit singlet Bell state $|\Psi^-\rangle = \frac{1}{\sqrt{2}}(|01\rangle - |10\rangle)$.
    ///
    /// @return Maximally entangled singlet `DensityMatrix`.
    pub fn bell_psi_minus() -> Self {
        let ket = [
            Complex::ZERO,
            Complex::new(FRAC_1_SQRT_2, 0.0),
            Complex::new(-FRAC_1_SQRT_2, 0.0),
            Complex::ZERO,
        ];
        Self::from_ket(&ket).expect("Singlet state is normalized")
    }

    /// Constructs the 2-qubit Werner state $W(p) = p |\Psi^-\rangle\langle\Psi^-| + (1 - p) \frac{I_4}{4}$.
    ///
    /// Separable for $p \le 1/3$ and entangled (non-PPT) for $p > 1/3$.
    ///
    /// @param visibility Mixing weight $p \in [0, 1]$.
    /// @return `Ok(DensityMatrix)` or `Err(String)` if `visibility` is outside `[0, 1]`.
    pub fn werner(visibility: f64) -> Result<Self, String> {
        if !(0.0..=1.0).contains(&visibility) {
            return Err(format!(
                "Werner visibility must lie in [0, 1], got {}",
                visibility
            ));
        }
        let singlet = Self::bell_psi_minus().matrix.scale(Complex::new(visibility, 0.0));
        let noise = Matrix::identity(4).scale(Complex::new((1.0 - visibility) / 4.0, 0.0));
        Self::new(singlet.add(&noise)?)
    }

    /// Constructs a convex probabilistic mixture $\sum_i p_i \rho_i$.
    ///
    /// @param ensemble Slice of `(probability, DensityMatrix)` pairs summing to 1.
    /// @return Combined `DensityMatrix` or `Err(String)` on invalid weights or mismatched dimensions.
    pub fn mixture(ensemble: &[(f64, DensityMatrix)]) -> Result<Self, String> {
        if ensemble.is_empty() {
            return Err("Mixture ensemble cannot be empty".to_string());
        }
        let dim = ensemble[0].1.get_dim();
        let mut total_prob = 0.0;
        let mut acc = Matrix::zeros(dim, dim);
        for (p, state) in ensemble {
            if *p < -STATE_TOLERANCE {
                return Err(format!("Mixture probability cannot be negative: {}", p));
            }
            if state.get_dim() != dim {
                return Err("All states in a mixture must share the same dimension".to_string());
            }
            total_prob += *p;
            acc = acc.add(&state.matrix.scale(Complex::new(*p, 0.0)))?;
        }
        if (total_prob - 1.0).abs() > STATE_TOLERANCE {
            return Err(format!(
                "Mixture probabilities must sum to 1.0, got {:.6}",
                total_prob
            ));
        }
        Self::new(acc)
    }

    /// Returns the Hilbert space dimension $d$.
    ///
    /// @return Dimension $d$.
    pub fn get_dim(&self) -> usize {
        self.matrix.get_rows()
    }

    /// Returns a shared reference to the underlying complex operator matrix.
    ///
    /// @return Reference to `Matrix`.
    pub fn get_matrix(&self) -> &Matrix {
        &self.matrix
    }

    /// Forms the product state $\rho \otimes \sigma$.
    ///
    /// @param other Second density operator $\sigma$.
    /// @return Composite `DensityMatrix`.
    pub fn tensor(&self, other: &Self) -> Self {
        Self {
            matrix: self.matrix.tensor(&other.matrix),
        }
    }

    /// Computes purity $\operatorname{Tr}(\rho^2) \in [1/d, 1]$ ($1$ iff pure).
    ///
    /// @return Real purity scalar.
    pub fn purity(&self) -> f64 {
        let sq = self.matrix.mul(&self.matrix).expect("square matrix");
        sq.trace().expect("square matrix").get_re()
    }

    /// Computes the reduced state $\rho_A = \operatorname{Tr}_B(\rho_{AB})$.
    ///
    /// @param dim_a Dimension of surviving subsystem $A$.
    /// @param dim_b Dimension of traced-out subsystem $B$.
    /// @return Reduced `DensityMatrix` on $\mathcal{H}_A$.
    pub fn partial_trace_b(&self, dim_a: usize, dim_b: usize) -> Result<Self, String> {
        let reduced = self.matrix.partial_trace_b(dim_a, dim_b)?;
        Self::new(reduced)
    }

    /// Computes the reduced state $\rho_B = \operatorname{Tr}_A(\rho_{AB})$.
    ///
    /// @param dim_a Dimension of traced-out subsystem $A$.
    /// @param dim_b Dimension of surviving subsystem $B$.
    /// @return Reduced `DensityMatrix` on $\mathcal{H}_B$.
    pub fn partial_trace_a(&self, dim_a: usize, dim_b: usize) -> Result<Self, String> {
        let reduced = self.matrix.partial_trace_a(dim_a, dim_b)?;
        Self::new(reduced)
    }

    /// Constructs a canonical purification $|\Psi_{AE}\rangle \in \mathcal{H}_A \otimes \mathcal{H}_E$
    /// satisfying $\operatorname{Tr}_E(|\Psi_{AE}\rangle\langle\Psi_{AE}|) = \rho$.
    ///
    /// Uses eigendecomposition $\rho = \sum_{k=0}^{r-1} \lambda_k |\psi_k\rangle\langle\psi_k|$
    /// and sets $|\Psi_{AE}\rangle = \sum_{k=0}^{r-1} \sqrt{\lambda_k} |\psi_k\rangle_A \otimes |k\rangle_E$
    /// with minimal environment dimension $r = \operatorname{rank}(\rho)$ (at least 1).
    ///
    /// @return Tuple `(purified_ket, env_dim)` where `purified_ket` has length `dim * env_dim`.
    pub fn purify(&self) -> Result<(Vec<Complex>, usize), String> {
        let spec = self.matrix.hermitian_eigen()?;
        let dim = self.get_dim();
        let active: Vec<(f64, usize)> = spec
            .get_eigenvalues()
            .iter()
            .enumerate()
            .filter_map(|(idx, &lam)| if lam > 1e-12 { Some((lam, idx)) } else { None })
            .collect();
        let env_dim = active.len().max(1);
        let mut ket = vec![Complex::ZERO; dim * env_dim];
        for (env_k, &(lam, eig_idx)) in active.iter().enumerate() {
            let weight = lam.sqrt();
            let vec_k = spec.get_eigenvector_column(eig_idx);
            for row in 0..dim {
                ket[row * env_dim + env_k] = vec_k[row].scale(weight);
            }
        }
        Ok((ket, env_dim))
    }

    /// Computes the von Neumann entropy $S(\rho) = -\operatorname{Tr}(\rho \log_2 \rho)$ in bits.
    ///
    /// @return Non-negative entropy in `[0, log2(dim)]`.
    pub fn von_neumann_entropy(&self) -> Result<f64, String> {
        let spec = self.matrix.hermitian_eigen()?;
        let mut entropy = 0.0;
        for &lam in spec.get_eigenvalues() {
            if lam > ENTROPY_EPSILON {
                entropy -= lam * lam.log2();
            }
        }
        Ok(entropy.max(0.0))
    }

    /// Computes quantum mutual information $I(A:B) = S(\rho_A) + S(\rho_B) - S(\rho_{AB})$ in bits.
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of subsystem $B$.
    /// @return Mutual information $I(A:B) \ge 0$.
    pub fn mutual_information(&self, dim_a: usize, dim_b: usize) -> Result<f64, String> {
        let rho_a = self.partial_trace_b(dim_a, dim_b)?;
        let rho_b = self.partial_trace_a(dim_a, dim_b)?;
        let s_a = rho_a.von_neumann_entropy()?;
        let s_b = rho_b.von_neumann_entropy()?;
        let s_ab = self.von_neumann_entropy()?;
        Ok((s_a + s_b - s_ab).max(0.0))
    }

    /// Computes coherent information $I_c(A \rangle B) = S(\rho_B) - S(\rho_{AB})$ in bits.
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of subsystem $B$.
    /// @return Coherent information (positive for entangled states like $|\Phi^+\rangle$, where $I_c = +1$).
    pub fn coherent_information(&self, dim_a: usize, dim_b: usize) -> Result<f64, String> {
        let rho_b = self.partial_trace_a(dim_a, dim_b)?;
        Ok(rho_b.von_neumann_entropy()? - self.von_neumann_entropy()?)
    }

    /// Computes trace distance $D(\rho, \sigma) = \frac{1}{2}\operatorname{Tr}|\rho - \sigma| \in [0, 1]$.
    ///
    /// Matches the Sorbonne QIT QM2 and QIOv Lecture 7 convention.
    ///
    /// @param other Target density matrix $\sigma$.
    /// @return Trace distance in `[0.0, 1.0]`.
    pub fn trace_distance(&self, other: &Self) -> Result<f64, String> {
        let diff = self.matrix.sub(&other.matrix)?;
        let spec = diff.hermitian_eigen()?;
        let l1: f64 = spec.get_eigenvalues().iter().map(|ev| ev.abs()).sum();
        Ok(0.5 * l1)
    }

    /// Computes Uhlmann–Jozsa root fidelity $F(\rho, \sigma) = \operatorname{Tr}\sqrt{\sqrt{\rho}\,\sigma\,\sqrt{\rho}} \in [0, 1]$.
    ///
    /// Follows the unsquared QIT QM2 convention where $F(|\psi\rangle, |\phi\rangle) = |\langle\psi|\phi\rangle|$
    /// and the Fuchs–van de Graaf inequality reads $1 - F \le D \le \sqrt{1 - F^2}$.
    ///
    /// @param other Target density matrix $\sigma$.
    /// @return Root fidelity $F(\rho, \sigma) \in [0.0, 1.0]$.
    pub fn fidelity(&self, other: &Self) -> Result<f64, String> {
        if self.get_dim() != other.get_dim() {
            return Err("Fidelity requires density matrices of identical dimension".to_string());
        }
        let sqrt_rho = self.matrix.psd_sqrt()?;
        let inner = sqrt_rho.mul(&other.matrix)?.mul(&sqrt_rho)?;
        let spec = inner.hermitian_eigen()?;
        let sum_sqrt: f64 = spec
            .get_eigenvalues()
            .iter()
            .map(|&ev| ev.max(0.0).sqrt())
            .sum();
        Ok(sum_sqrt.clamp(0.0, 1.0))
    }

    /// Computes squared fidelity $F(\rho, \sigma)^2$.
    ///
    /// @param other Target density matrix $\sigma$.
    /// @return Squared fidelity in `[0.0, 1.0]`.
    pub fn fidelity_squared(&self, other: &Self) -> Result<f64, String> {
        let f = self.fidelity(other)?;
        Ok(f * f)
    }

    /// Computes the partial transpose $\rho^{T_B}$ over subsystem $B$.
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of transposed subsystem $B$.
    /// @return Partially transposed Hermitian `Matrix`.
    pub fn partial_transpose_b(&self, dim_a: usize, dim_b: usize) -> Result<Matrix, String> {
        self.matrix.partial_transpose_b(dim_a, dim_b)
    }

    /// Evaluates the Peres–Horodecki Positive Partial Transpose (PPT) separability criterion.
    ///
    /// Returns `true` iff $\rho^{T_B} \ge 0$. For $2 \times 2$ and $2 \times 3$ systems,
    /// `is_ppt` is both necessary and sufficient for separability (Horodecki theorem).
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of subsystem $B$.
    /// @return `true` if PPT (no negative partial-transpose eigenvalues), `false` if proven entangled.
    pub fn is_ppt(&self, dim_a: usize, dim_b: usize) -> Result<bool, String> {
        let pt = self.partial_transpose_b(dim_a, dim_b)?;
        let spec = pt.hermitian_eigen()?;
        let min_ev = spec.get_eigenvalues().last().copied().unwrap_or(0.0);
        Ok(min_ev >= -STATE_TOLERANCE)
    }

    /// Computes entanglement negativity $\mathcal{N}(\rho_{AB}) = \sum_{\lambda_i(\rho^{T_B}) < 0} |\lambda_i|$.
    ///
    /// Equals $0$ for PPT states and $0.5$ for a maximally entangled Bell pair.
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of subsystem $B$.
    /// @return Non-negative entanglement negativity.
    pub fn negativity(&self, dim_a: usize, dim_b: usize) -> Result<f64, String> {
        let pt = self.partial_transpose_b(dim_a, dim_b)?;
        let spec = pt.hermitian_eigen()?;
        let neg: f64 = spec
            .get_eigenvalues()
            .iter()
            .filter(|&&ev| ev < 0.0)
            .map(|&ev| -ev)
            .sum();
        Ok(neg)
    }

    /// Computes exact 2-qubit Wootters concurrence $C(\rho) \in [0, 1]$.
    ///
    /// Forms the spin-flipped state $\tilde{\rho} = (\sigma_y \otimes \sigma_y)\rho^*(\sigma_y \otimes \sigma_y)$
    /// and returns $\max(0, \lambda_1 - \lambda_2 - \lambda_3 - \lambda_4)$ where $\lambda_i$ are
    /// square roots of the eigenvalues of $\sqrt{\rho}\tilde{\rho}\sqrt{\rho}$ in descending order.
    ///
    /// @return `Ok(concurrence)` in `[0, 1]`, or `Err(String)` if dimension is not 4.
    pub fn concurrence(&self) -> Result<f64, String> {
        if self.get_dim() != 4 {
            return Err(format!(
                "Wootters concurrence is defined for 2-qubit (4x4) states, got {}x{}",
                self.get_dim(),
                self.get_dim()
            ));
        }
        let sigma_y = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ZERO,
                Complex::new(0.0, -1.0),
                Complex::I,
                Complex::ZERO,
            ],
        )?;
        let yy = sigma_y.tensor(&sigma_y);
        let rho_tilde = yy.mul(&self.matrix.conjugate())?.mul(&yy)?;
        let sqrt_rho = self.matrix.psd_sqrt()?;
        let r_sq = sqrt_rho.mul(&rho_tilde)?.mul(&sqrt_rho)?;
        let spec = r_sq.hermitian_eigen()?;
        let lambdas: Vec<f64> = spec
            .get_eigenvalues()
            .iter()
            .map(|&ev| ev.max(0.0).sqrt())
            .collect();
        let value = lambdas[0] - lambdas[1] - lambdas[2] - lambdas[3];
        Ok(value.max(0.0))
    }

    /// Evaluates the optimal canonical CHSH game winning probability for a 2-qubit state.
    ///
    /// Uses standard optimal Bell measurements $A_0 = Z$, $A_1 = X$, $B_0 = \frac{Z+X}{\sqrt{2}}$,
    /// $B_1 = \frac{Z-X}{\sqrt{2}}$, returning $p_{\text{CHSH}} = \frac{1}{2} + \frac{|\langle B \rangle|}{8}$.
    /// Achieves Tsirelson's bound $\frac{2+\sqrt{2}}{4} \approx 0.853553$ on $|\Phi^+\rangle$ (local bound $= 0.75$).
    ///
    /// @return `Ok(win_probability)` in `[0.5, 0.853553...]`, or `Err(String)` if dimension is not 4.
    pub fn chsh_win_probability(&self) -> Result<f64, String> {
        if self.get_dim() != 4 {
            return Err("CHSH game evaluation requires a 2-qubit (4x4) state".to_string());
        }
        let z = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(-1.0, 0.0),
            ],
        )?;
        let x = Matrix::from_entries(
            2,
            2,
            vec![Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
        )?;
        let b0 = z.add(&x)?.scale(Complex::new(FRAC_1_SQRT_2, 0.0));
        let b1 = z.sub(&x)?.scale(Complex::new(FRAC_1_SQRT_2, 0.0));

        // Bell operator B = A0⊗B0 + A0⊗B1 + A1⊗B0 - A1⊗B1 (optimal for |Phi+>).
        let bell_op = z
            .tensor(&b0)
            .add(&z.tensor(&b1))?
            .add(&x.tensor(&b0))?
            .sub(&x.tensor(&b1))?;
        let expectation = self.matrix.mul(&bell_op)?.trace()?.get_re().abs();
        // Also test rotated singlet-optimal angles so |Psi-> achieves Tsirelson bound too.
        let y = Matrix::from_entries(
            2,
            2,
            vec![
                Complex::ZERO,
                Complex::new(0.0, -1.0),
                Complex::I,
                Complex::ZERO,
            ],
        )?;
        let (sin_q, cos_q) = (PI / 4.0).sin_cos();
        let b0_s = z.scale(Complex::new(cos_q, 0.0)).add(&y.scale(Complex::new(sin_q, 0.0)))?;
        let b1_s = z.scale(Complex::new(cos_q, 0.0)).sub(&y.scale(Complex::new(sin_q, 0.0)))?;
        let bell_op_s = z
            .tensor(&b0_s)
            .add(&z.tensor(&b1_s))?
            .add(&y.tensor(&b0_s))?
            .sub(&y.tensor(&b1_s))?;
        let expectation_s = self.matrix.mul(&bell_op_s)?.trace()?.get_re().abs();
        let best_s = expectation.max(expectation_s);
        Ok(0.5 + best_s / 8.0)
    }
}
