//! Translation-invariant 1D Matrix Product State (MPS) theory, transfer-matrix spectral
//! analysis, Condition C1 injectivity, canonical parent Hamiltonians, and SPT phase
//! classification via projective representations $H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1))$.
//!
//! Implements:
//! - General non-Hermitian complex Hessenberg QR eigensolver with Wilkinson shifts
//! - Exact transfer matrix $\mathbb{E} = \sum_s A^s \otimes \bar{A}^s$ spectrum and correlation length $\xi$
//! - Condition C1 injectivity checker via numerical rank of $\Gamma_L: M_D(\mathbb{C}) \to (\mathbb{C}^d)^{\otimes L}$
//! - Canonical orthogonal-complement parent Hamiltonian $h = I_{d^L} - \Pi_{S_L}$ and exact AKLT spin-2 projector
//! - Exact finite-chain periodic vs. open boundary ground-space diagnostics (uniqueness, Haldane gap, edge modes)
//! - Fundamental Theorem of MPS symmetry verification, 2-cocycle invariant $\chi(g, h) \in \{+1, -1\}$,
//!   string order parameter $O^z_{\text{string}}(r)$, and entanglement-spectrum degeneracy detection
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends qit::matrix, simulator::complex, simulator::mps

use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;
use crate::simulator::mps::thin_svd;
use std::f64::consts::FRAC_1_SQRT_2;

/// Maximum local block dimension $d^L$ permitted in Condition C1 / parent-Hamiltonian analysis.
pub const MAX_BLOCK_HILBERT_DIM: usize = 1024;

/// Maximum full-chain Hilbert dimension $d^N$ permitted in exact-diagonalization chain checks.
pub const MAX_CHAIN_EXACT_DIM: usize = 256;

/// Tolerance used to separate dominant from subleading transfer-matrix eigenvalues.
const DOMINANT_GAP_TOL: f64 = 1e-8;

/// Tolerance for zero singular values relative to the leading singular value.
const RANK_REL_TOL: f64 = 1e-9;

/// Tolerance for Hermitian/projector/symmetry verification checks.
const VERIFY_TOL: f64 = 1e-8;

/// Translation-invariant 1D Matrix Product State specified by $d$ square $D \times D$ matrices
/// $\{A^0, A^1, \dots, A^{d-1}\}$.
#[derive(Debug, Clone)]
pub struct TranslationInvariantMps {
    name: String,
    physical_dim: usize,
    bond_dim: usize,
    tensors: Vec<Matrix>,
}

/// Transfer-matrix spectral summary for a translation-invariant MPS.
#[derive(Debug, Clone)]
pub struct TransferMatrixAnalysis {
    eigenvalues: Vec<Complex>,
    dominant_modulus: f64,
    second_modulus: f64,
    spectral_gap: f64,
    has_unique_dominant: bool,
    correlation_length: Option<f64>,
}

/// Condition C1 injectivity analysis across block lengths $L = 1 \dots L_{\max}$.
#[derive(Debug, Clone)]
pub struct InjectivityAnalysis {
    is_injective: bool,
    injectivity_length: Option<usize>,
    target_rank: usize,
    rank_by_block_length: Vec<(usize, usize)>,
}

/// Diagnostic report for a canonical parent Hamiltonian $h = I_{d^L} - \Pi_{S_L}$
/// evaluated on both periodic and open finite chains of length $N$.
#[derive(Debug, Clone)]
pub struct ParentHamiltonianReport {
    model: String,
    block_length: usize,
    num_sites: usize,
    local_hilbert_dim: usize,
    support_dim: usize,
    kernel_projector_rank: usize,
    is_hermitian: bool,
    is_projector: bool,
    is_frustration_free: bool,
    periodic_ground_energy: f64,
    periodic_ground_degeneracy: usize,
    periodic_spectral_gap: f64,
    open_ground_energy: f64,
    open_ground_degeneracy: usize,
}

/// Symmetry-Protected Topological (SPT) phase diagnostic report including projective
/// representation verification, $H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1))$ 2-cocycle
/// invariant $\chi$, local vs. string order parameters, and entanglement-spectrum degeneracy.
#[derive(Debug, Clone)]
pub struct SptPhaseReport {
    model: String,
    symmetry_group: String,
    symmetry_verified: bool,
    max_gauge_residual: f64,
    cocycle_invariant: f64,
    cohomology_class: u8,
    is_nontrivial_spt: bool,
    local_correlator: Vec<(usize, f64)>,
    string_order: Vec<(usize, f64)>,
    entanglement_spectrum: Vec<f64>,
    entanglement_entropy: f64,
    is_entanglement_spectrum_degenerate: bool,
}

impl TranslationInvariantMps {
    /// Constructs a `TranslationInvariantMps` from a non-empty list of uniform square $D \times D$ matrices.
    ///
    /// @param name Human-readable model identifier.
    /// @param tensors Physical-index matrices `[A^0, ..., A^{d-1}]`, each $D \times D$ with $D \ge 1$.
    /// @return `Ok(TranslationInvariantMps)` or `Err(String)` on empty or mismatched tensor shapes.
    pub fn from_tensors(
        name: impl Into<String>,
        tensors: Vec<Matrix>,
    ) -> Result<Self, String> {
        if tensors.is_empty() {
            return Err("TranslationInvariantMps requires at least one physical tensor".to_string());
        }
        let bond_dim = tensors[0].get_rows();
        if bond_dim == 0 || tensors[0].get_cols() != bond_dim {
            return Err(format!(
                "MPS tensors must be non-empty square matrices, got {}x{}",
                tensors[0].get_rows(),
                tensors[0].get_cols()
            ));
        }
        for (s, mat) in tensors.iter().enumerate() {
            if mat.get_rows() != bond_dim || mat.get_cols() != bond_dim {
                return Err(format!(
                    "MPS tensor A^{} has shape {}x{}, expected {}x{}",
                    s,
                    mat.get_rows(),
                    mat.get_cols(),
                    bond_dim,
                    bond_dim
                ));
            }
        }
        let physical_dim = tensors.len();
        Ok(Self {
            name: name.into(),
            physical_dim,
            bond_dim,
            tensors,
        })
    }

    /// Constructs the canonical spin-1 ($d = 3, D = 2$) AKLT valence-bond solid MPS.
    ///
    /// Basis ordering is $\{|+1\rangle, |0\rangle, |-1\rangle\}$:
    /// - $A^{+1} = \sqrt{2/3}\,\sigma^+$
    /// - $A^{0} = -\sqrt{1/3}\,\sigma^z$
    /// - $A^{-1} = -\sqrt{2/3}\,\sigma^-$
    ///
    /// Satisfies exact left- and right-canonical normalization $\sum_s (A^s)^\dagger A^s = \sum_s A^s (A^s)^\dagger = I_2$.
    ///
    /// @return Canonical AKLT `TranslationInvariantMps`.
    pub fn aklt() -> Self {
        let s23 = (2.0f64 / 3.0f64).sqrt();
        let s13 = (1.0f64 / 3.0f64).sqrt();

        let mut a_plus = Matrix::zeros(2, 2);
        a_plus.set(0, 1, Complex::new(s23, 0.0));

        let mut a_zero = Matrix::zeros(2, 2);
        a_zero.set(0, 0, Complex::new(-s13, 0.0));
        a_zero.set(1, 1, Complex::new(s13, 0.0));

        let mut a_minus = Matrix::zeros(2, 2);
        a_minus.set(1, 0, Complex::new(-s23, 0.0));

        Self {
            name: "aklt".to_string(),
            physical_dim: 3,
            bond_dim: 2,
            tensors: vec![a_plus, a_zero, a_minus],
        }
    }

    /// Constructs the non-injective $D = 2$ GHZ cat-state MPS with physical dimension `physical_dim` ($\ge 2$).
    ///
    /// Uses $A^0 = |0\rangle\langle 0|$, $A^1 = |1\rangle\langle 1|$, and $A^s = 0$ for $s \ge 2$.
    ///
    /// @param physical_dim Local physical dimension $d$ (clamped to $\ge 2$).
    /// @return Non-injective GHZ `TranslationInvariantMps`.
    pub fn ghz(physical_dim: usize) -> Self {
        let d = physical_dim.max(2);
        let mut a0 = Matrix::zeros(2, 2);
        a0.set(0, 0, Complex::ONE);

        let mut a1 = Matrix::zeros(2, 2);
        a1.set(1, 1, Complex::ONE);

        let mut tensors = Vec::with_capacity(d);
        tensors.push(a0);
        tensors.push(a1);
        for _ in 2..d {
            tensors.push(Matrix::zeros(2, 2));
        }

        Self {
            name: "ghz".to_string(),
            physical_dim: d,
            bond_dim: 2,
            tensors,
        }
    }

    /// Constructs the spin-$\frac{1}{2}$ 1D cluster-state MPS ($d = 2, D = 2$), a nontrivial
    /// $\mathbb{Z}_2 \times \mathbb{Z}_2$ SPT state with zero correlation length.
    ///
    /// Uses $A^0 = \frac{1}{\sqrt{2}}\begin{pmatrix} 1 & 1 \\ 0 & 0 \end{pmatrix}$ and
    /// $A^1 = \frac{1}{\sqrt{2}}\begin{pmatrix} 0 & 0 \\ 1 & -1 \end{pmatrix}$, satisfying
    /// $\sum_s A^s (A^s)^\dagger = I_2$.
    ///
    /// @return 1D cluster-state `TranslationInvariantMps`.
    pub fn cluster_1d() -> Self {
        let inv_s2 = Complex::new(FRAC_1_SQRT_2, 0.0);

        let mut a0 = Matrix::zeros(2, 2);
        a0.set(0, 0, inv_s2);
        a0.set(0, 1, inv_s2);

        let mut a1 = Matrix::zeros(2, 2);
        a1.set(1, 0, inv_s2);
        a1.set(1, 1, inv_s2.scale(-1.0));

        Self {
            name: "cluster".to_string(),
            physical_dim: 2,
            bond_dim: 2,
            tensors: vec![a0, a1],
        }
    }

    /// Constructs the trivial $d = 3, D = 1$ spin-1 product paramagnet $|0\rangle^{\otimes N}$.
    ///
    /// Serves as the trivial SPT phase contrast ($0 \in H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1))$)
    /// against the nontrivial Haldane-phase AKLT state.
    ///
    /// @return Spin-1 product paramagnet `TranslationInvariantMps`.
    pub fn product_spin1() -> Self {
        let a_plus = Matrix::zeros(1, 1);
        let mut a_zero = Matrix::zeros(1, 1);
        a_zero.set(0, 0, Complex::ONE);
        let a_minus = Matrix::zeros(1, 1);

        Self {
            name: "product".to_string(),
            physical_dim: 3,
            bond_dim: 1,
            tensors: vec![a_plus, a_zero, a_minus],
        }
    }

    /// Returns the model name.
    ///
    /// @return Model name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the local physical Hilbert-space dimension $d$.
    ///
    /// @return Physical dimension $d$.
    pub fn get_physical_dim(&self) -> usize {
        self.physical_dim
    }

    /// Returns the virtual bond dimension $D$.
    ///
    /// @return Bond dimension $D$.
    pub fn get_bond_dim(&self) -> usize {
        self.bond_dim
    }

    /// Returns the slice of $d$ square $D \times D$ site tensors $[A^0, \dots, A^{d-1}]$.
    ///
    /// @return Reference to tensor slice.
    pub fn get_tensors(&self) -> &[Matrix] {
        &self.tensors
    }

    /// Groups `block_len` consecutive sites into a single blocked MPS with physical dimension $d^L$.
    ///
    /// The blocked tensor indexed by $(i_0, \dots, i_{L-1})$ is the matrix product $A^{i_0} \cdots A^{i_{L-1}}$.
    ///
    /// @param block_len Number of sites $L \ge 1$ to block.
    /// @return `Ok(TranslationInvariantMps)` or `Err(String)` if $L = 0$ or $d^L > \text{MAX\_BLOCK\_HILBERT\_DIM}$.
    pub fn block_sites(&self, block_len: usize) -> Result<Self, String> {
        if block_len == 0 {
            return Err("block_sites requires block_len >= 1".to_string());
        }
        let products = self.compute_block_products(block_len)?;
        Self::from_tensors(format!("{}_block{}", self.name, block_len), products)
    }

    /// Constructs the exact $D^2 \times D^2$ transfer matrix $\mathbb{E} = \sum_{s=0}^{d-1} A^s \otimes \bar{A}^s$.
    ///
    /// @return $D^2 \times D^2$ complex transfer `Matrix`.
    pub fn transfer_matrix(&self) -> Matrix {
        let d2 = self.bond_dim * self.bond_dim;
        let mut total = Matrix::zeros(d2, d2);
        for a in &self.tensors {
            let term = a.tensor(&a.conjugate());
            total = total.add(&term).expect("transfer matrix dimensions match");
        }
        total
    }

    /// Constructs the generalized $D^2 \times D^2$ transfer matrix
    /// $\mathbb{E}_O = \sum_{i, j=0}^{d-1} O_{i, j} (A^j \otimes \bar{A}^i)$ for a local operator $O$.
    ///
    /// @param operator Local $d \times d$ operator matrix $O$ (bra index $i$, ket index $j$).
    /// @return `Ok(Matrix)` of shape $D^2 \times D^2$ or `Err(String)` on dimension mismatch.
    pub fn generalized_transfer_matrix(&self, operator: &Matrix) -> Result<Matrix, String> {
        if operator.get_rows() != self.physical_dim || operator.get_cols() != self.physical_dim {
            return Err(format!(
                "Local operator must be {}x{}, got {}x{}",
                self.physical_dim,
                self.physical_dim,
                operator.get_rows(),
                operator.get_cols()
            ));
        }
        let d2 = self.bond_dim * self.bond_dim;
        let mut total = Matrix::zeros(d2, d2);
        for i in 0..self.physical_dim {
            let a_i_conj = self.tensors[i].conjugate();
            for j in 0..self.physical_dim {
                let coeff = operator.get(i, j);
                if coeff.norm_sq() == 0.0 {
                    continue;
                }
                let term = self.tensors[j].tensor(&a_i_conj).scale(coeff);
                total = total.add(&term)?;
            }
        }
        Ok(total)
    }

    /// Diagonalizes the transfer matrix $\mathbb{E}$ and computes its spectral gap, uniqueness of
    /// the dominant eigenvalue, and thermodynamic correlation length $\xi = 1 / \ln(|\lambda_1|/|\lambda_2|)$.
    ///
    /// @return `Ok(TransferMatrixAnalysis)` or `Err(String)` if eigenvalue extraction fails.
    pub fn analyze_transfer_matrix(&self) -> Result<TransferMatrixAnalysis, String> {
        let tm = self.transfer_matrix();
        let eigenvalues = complex_eigenvalues(&tm)?;
        let dominant_modulus = eigenvalues
            .first()
            .map(|z| z.norm_sq().sqrt())
            .unwrap_or(0.0);
        let second_modulus = eigenvalues
            .get(1)
            .map(|z| z.norm_sq().sqrt())
            .unwrap_or(0.0);

        let has_unique_dominant = if eigenvalues.len() <= 1 {
            dominant_modulus > DOMINANT_GAP_TOL
        } else {
            dominant_modulus > DOMINANT_GAP_TOL
                && second_modulus < dominant_modulus - DOMINANT_GAP_TOL
        };

        let spectral_gap = if dominant_modulus > 1e-15 {
            (1.0 - second_modulus / dominant_modulus).max(0.0)
        } else {
            0.0
        };

        let correlation_length = if !has_unique_dominant {
            None
        } else if second_modulus <= 1e-12 * dominant_modulus {
            Some(0.0)
        } else {
            Some(1.0 / (dominant_modulus / second_modulus).ln())
        };

        Ok(TransferMatrixAnalysis {
            eigenvalues,
            dominant_modulus,
            second_modulus,
            spectral_gap,
            has_unique_dominant,
            correlation_length,
        })
    }

    /// Checks Condition C1 (injectivity) by computing the numerical rank of the linear map
    /// $\Gamma_L: M_D(\mathbb{C}) \to (\mathbb{C}^d)^{\otimes L}$ for $L = 1 \dots \text{max\_block\_len}$.
    ///
    /// Stops incrementing $L$ once $d^L > \text{MAX\_BLOCK\_HILBERT\_DIM}$ (1024).
    ///
    /// @param max_block_len Maximum block length $L_{\max} \ge 1$ to inspect.
    /// @return `Ok(InjectivityAnalysis)` or `Err(String)` if `max_block_len == 0`.
    pub fn check_injectivity(&self, max_block_len: usize) -> Result<InjectivityAnalysis, String> {
        if max_block_len == 0 {
            return Err("check_injectivity requires max_block_len >= 1".to_string());
        }
        let target_rank = self.bond_dim * self.bond_dim;
        let mut rank_by_block_length = Vec::new();
        let mut injectivity_length = None;

        let mut current_products: Vec<Matrix> = self.tensors.clone();
        for block_len in 1..=max_block_len {
            if block_len > 1 {
                let next_dim = current_products.len().saturating_mul(self.physical_dim);
                if next_dim > MAX_BLOCK_HILBERT_DIM {
                    break;
                }
                current_products = self.extend_block_products(&current_products);
            }
            let gamma = build_gamma_matrix(&current_products, self.bond_dim);
            let svd = thin_svd(&gamma, current_products.len(), target_rank)?;
            let rank = numerical_rank(svd.get_singular_values());
            rank_by_block_length.push((block_len, rank));
            if rank == target_rank && injectivity_length.is_none() {
                injectivity_length = Some(block_len);
            }
        }

        Ok(InjectivityAnalysis {
            is_injective: injectivity_length.is_some(),
            injectivity_length,
            target_rank,
            rank_by_block_length,
        })
    }

    /// Constructs the canonical orthogonal-complement parent Hamiltonian interaction
    /// $h = I_{d^L} - U_{\text{supp}} U_{\text{supp}}^\dagger = \Pi_{S_L^\perp}$ on a block of `block_len` sites.
    ///
    /// @param block_len Interaction range $L \ge 1$ (with $d^L \le 1024$).
    /// @return `Ok(Matrix)` of shape $d^L \times d^L$, or `Err(String)` on invalid block length.
    pub fn build_parent_hamiltonian(&self, block_len: usize) -> Result<Matrix, String> {
        let (h, _, _) = self.build_parent_hamiltonian_with_dims(block_len)?;
        Ok(h)
    }

    /// Builds the canonical parent Hamiltonian on `block_len` sites and evaluates its full
    /// periodic and open finite-chain ground-state diagnostics on `num_sites` sites.
    ///
    /// @param block_len Local interaction range $L \ge 1$.
    /// @param num_sites Finite chain length $N \ge L$ (capped so $d^N \le \text{MAX\_CHAIN\_EXACT\_DIM}$).
    /// @return `Ok(ParentHamiltonianReport)` or `Err(String)` if dimensions exceed exact-ED limits.
    pub fn analyze_parent_hamiltonian(
        &self,
        block_len: usize,
        num_sites: usize,
    ) -> Result<ParentHamiltonianReport, String> {
        let (h, local_hilbert_dim, support_dim) =
            self.build_parent_hamiltonian_with_dims(block_len)?;
        let kernel_projector_rank = local_hilbert_dim.saturating_sub(support_dim);
        let is_hermitian = h.is_hermitian(VERIFY_TOL);
        let h_sq = h.mul(&h)?;
        let is_projector = h_sq.approx_eq(&h, VERIFY_TOL);

        let h_pbc = build_chain_hamiltonian(&h, self.physical_dim, block_len, num_sites, true)?;
        let pbc_spec = h_pbc.hermitian_eigen()?;
        let (periodic_ground_energy, periodic_ground_degeneracy, periodic_spectral_gap) =
            extract_ground_spectral_metrics(pbc_spec.get_eigenvalues());

        let h_obc = build_chain_hamiltonian(&h, self.physical_dim, block_len, num_sites, false)?;
        let obc_spec = h_obc.hermitian_eigen()?;
        let (open_ground_energy, open_ground_degeneracy, _) =
            extract_ground_spectral_metrics(obc_spec.get_eigenvalues());

        let is_frustration_free =
            periodic_ground_energy.abs() < 1e-7 && open_ground_energy.abs() < 1e-7;

        Ok(ParentHamiltonianReport {
            model: self.name.clone(),
            block_length: block_len,
            num_sites,
            local_hilbert_dim,
            support_dim,
            kernel_projector_rank,
            is_hermitian,
            is_projector,
            is_frustration_free,
            periodic_ground_energy,
            periodic_ground_degeneracy,
            periodic_spectral_gap,
            open_ground_energy,
            open_ground_degeneracy,
        })
    }

    /// Computes the infinite-chain bipartite Schmidt entanglement spectrum across a single virtual bond.
    ///
    /// Extracts the positive semidefinite left and right fixed points $\rho_L, \rho_R$ of the CP
    /// transfer channels $\mathcal{E}_L, \mathcal{E}_R$, normalizes $\operatorname{Tr}(\rho_L \rho_R) = 1$,
    /// and takes square roots of the eigenvalues of $\sqrt{\rho_L} \rho_R \sqrt{\rho_L}$.
    ///
    /// @return `Ok(Vec<f64>)` descending Schmidt values $\lambda_0 \ge \dots \ge \lambda_{D-1} \ge 0$.
    pub fn entanglement_spectrum(&self) -> Result<Vec<f64>, String> {
        let (rho_l, rho_r) = self.fixed_point_density_matrices()?;
        let sqrt_l = rho_l.psd_sqrt()?;
        let prod = sqrt_l.mul(&rho_r)?.mul(&sqrt_l)?;
        let spec = prod.hermitian_eigen()?;
        let mut schmidt: Vec<f64> = spec
            .get_eigenvalues()
            .iter()
            .map(|&lam| lam.max(0.0).sqrt())
            .collect();
        let norm = schmidt.iter().map(|&s| s * s).sum::<f64>().sqrt();
        if norm > 1e-15 {
            for s in &mut schmidt {
                *s /= norm;
            }
        }
        Ok(schmidt)
    }

    /// Computes normalized positive-semidefinite left and right fixed points $(\rho_L, \rho_R)$
    /// of the transfer channels $\mathcal{E}_L(X) = \sum_s (A^s)^\dagger X A^s$ and
    /// $\mathcal{E}_R(X) = \sum_s A^s X (A^s)^\dagger$.
    ///
    /// @return `Ok((rho_l, rho_r))` with $\operatorname{Tr}(\rho_L \rho_R) = 1$.
    fn fixed_point_density_matrices(&self) -> Result<(Matrix, Matrix), String> {
        let d_b = self.bond_dim;
        let mut rho_r = Matrix::identity(d_b).scale(Complex::new(1.0 / (d_b as f64), 0.0));
        let mut rho_l = Matrix::identity(d_b).scale(Complex::new(1.0 / (d_b as f64), 0.0));

        for _ in 0..200 {
            let mut next_r = Matrix::zeros(d_b, d_b);
            let mut next_l = Matrix::zeros(d_b, d_b);
            for a in &self.tensors {
                let a_dag = a.dagger();
                next_r = next_r.add(&a.mul(&rho_r)?.mul(&a_dag)?)?;
                next_l = next_l.add(&a_dag.mul(&rho_l)?.mul(a)?)?;
            }
            let tr_r = next_r.trace()?.get_re();
            let tr_l = next_l.trace()?.get_re();
            if tr_r <= 1e-15 || tr_l <= 1e-15 {
                break;
            }
            next_r = next_r.scale(Complex::new(1.0 / tr_r, 0.0));
            next_l = next_l.scale(Complex::new(1.0 / tr_l, 0.0));
            let diff_r = next_r.sub(&rho_r)?.frobenius_norm();
            let diff_l = next_l.sub(&rho_l)?.frobenius_norm();
            rho_r = next_r;
            rho_l = next_l;
            if diff_r < 1e-13 && diff_l < 1e-13 {
                break;
            }
        }

        // Enforce exact Hermiticity and trace normalization Tr(rho_l * rho_r) = 1.
        rho_r = rho_r.add(&rho_r.dagger())?.scale(Complex::new(0.5, 0.0));
        rho_l = rho_l.add(&rho_l.dagger())?.scale(Complex::new(0.5, 0.0));
        let overlap = rho_l.mul(&rho_r)?.trace()?.get_re();
        if overlap.abs() > 1e-15 {
            rho_r = rho_r.scale(Complex::new(1.0 / overlap, 0.0));
        }
        Ok((rho_l, rho_r))
    }

    /// Helper computing `(parent_projector, local_hilbert_dim, support_dim)` for `block_len` sites.
    ///
    /// @param block_len Number of consecutive sites $L \ge 1$.
    /// @return `Ok((h, d^L, dim(S_L)))` or `Err(String)`.
    fn build_parent_hamiltonian_with_dims(
        &self,
        block_len: usize,
    ) -> Result<(Matrix, usize, usize), String> {
        let products = self.compute_block_products(block_len)?;
        let local_dim = products.len();
        let d_sq = self.bond_dim * self.bond_dim;
        let gamma = build_gamma_matrix(&products, self.bond_dim);
        let svd = thin_svd(&gamma, local_dim, d_sq)?;
        let support_dim = numerical_rank(svd.get_singular_values());
        let thin_rank = svd.get_rank();
        let u_full = svd.get_u();

        // Build h = I_{d^L} - U_supp * U_supp^dagger.
        let mut h = Matrix::identity(local_dim);
        for r in 0..local_dim {
            for c in 0..local_dim {
                let mut proj = Complex::ZERO;
                for k in 0..support_dim {
                    proj += u_full[r * thin_rank + k] * u_full[c * thin_rank + k].conj();
                }
                let val = h.get(r, c) - proj;
                h.set(r, c, val);
            }
        }
        // Symmetrize for exact Hermiticity.
        let h_sym = h.add(&h.dagger())?.scale(Complex::new(0.5, 0.0));
        Ok((h_sym, local_dim, support_dim))
    }

    /// Computes all $d^L$ matrix products $A^{i_0} A^{i_1} \cdots A^{i_{L-1}}$ in big-endian order.
    ///
    /// @param block_len Block length $L \ge 1$.
    /// @return `Ok(Vec<Matrix>)` of length $d^L$, or `Err(String)` if $L = 0$ or $d^L > 1024$.
    fn compute_block_products(&self, block_len: usize) -> Result<Vec<Matrix>, String> {
        if block_len == 0 {
            return Err("Block length must be at least 1".to_string());
        }
        let mut products = self.tensors.clone();
        for _ in 1..block_len {
            let next_dim = products.len().saturating_mul(self.physical_dim);
            if next_dim > MAX_BLOCK_HILBERT_DIM {
                return Err(format!(
                    "Block Hilbert dimension {} exceeds safety cap {}",
                    next_dim, MAX_BLOCK_HILBERT_DIM
                ));
            }
            products = self.extend_block_products(&products);
        }
        Ok(products)
    }

    /// Multiplies each existing prefix product on the right by each $A^s$, expanding $d^{L-1} \to d^L$.
    ///
    /// @param prefixes Length-$d^{L-1}$ list of matrix products.
    /// @return Length-$d^L$ list of extended products.
    fn extend_block_products(&self, prefixes: &[Matrix]) -> Vec<Matrix> {
        let mut out = Vec::with_capacity(prefixes.len() * self.physical_dim);
        for prefix in prefixes {
            for a in &self.tensors {
                out.push(prefix.mul(a).expect("bond dimensions match"));
            }
        }
        out
    }
}

impl TransferMatrixAnalysis {
    /// Returns all complex eigenvalues sorted descending by modulus $|\lambda_0| \ge |\lambda_1| \ge \dots$.
    ///
    /// @return Slice of complex eigenvalues.
    pub fn get_eigenvalues(&self) -> &[Complex] {
        &self.eigenvalues
    }

    /// Returns the dominant eigenvalue modulus $|\lambda_1|$.
    ///
    /// @return Dominant modulus.
    pub fn get_dominant_modulus(&self) -> f64 {
        self.dominant_modulus
    }

    /// Returns the second-largest eigenvalue modulus $|\lambda_2|$ (or `0.0` for $D = 1$).
    ///
    /// @return Second-largest modulus.
    pub fn get_second_modulus(&self) -> f64 {
        self.second_modulus
    }

    /// Returns the normalized transfer-matrix spectral gap $1 - |\lambda_2 / \lambda_1|$.
    ///
    /// @return Spectral gap in `[0.0, 1.0]`.
    pub fn get_spectral_gap(&self) -> f64 {
        self.spectral_gap
    }

    /// Returns `true` when $|\lambda_2| < |\lambda_1| - 10^{-8}$.
    ///
    /// @return Whether the dominant eigenvalue is strictly unique.
    pub fn has_unique_dominant(&self) -> bool {
        self.has_unique_dominant
    }

    /// Returns the thermodynamic correlation length $\xi = 1 / \ln(|\lambda_1|/|\lambda_2|)$,
    /// `Some(0.0)` for zero-correlation states, or `None` when $|\lambda_1| \approx |\lambda_2|$.
    ///
    /// @return Optional correlation length $\xi$.
    pub fn get_correlation_length(&self) -> Option<f64> {
        self.correlation_length
    }

    /// Serializes this transfer-matrix analysis to JSON.
    ///
    /// @return Compact JSON string.
    pub fn to_json(&self) -> String {
        let evals: Vec<String> = self
            .eigenvalues
            .iter()
            .map(|z| {
                format!(
                    "{{\"re\":{:.10},\"im\":{:.10},\"abs\":{:.10}}}",
                    z.get_re(),
                    z.get_im(),
                    z.norm_sq().sqrt()
                )
            })
            .collect();
        let xi_json = match self.correlation_length {
            Some(xi) => format!("{:.10}", xi),
            None => "null".to_string(),
        };
        format!(
            "{{\"eigenvalues\":[{}],\"dominantModulus\":{:.10},\"secondModulus\":{:.10},\"spectralGap\":{:.10},\"hasUniqueDominant\":{},\"correlationLength\":{}}}",
            evals.join(","),
            self.dominant_modulus,
            self.second_modulus,
            self.spectral_gap,
            self.has_unique_dominant,
            xi_json
        )
    }
}

impl InjectivityAnalysis {
    /// Returns `true` if $\operatorname{rank}(\Gamma_L) = D^2$ for some inspected block length $L$.
    ///
    /// @return Whether Condition C1 holds.
    pub fn is_injective(&self) -> bool {
        self.is_injective
    }

    /// Returns the minimal injectivity length $L_0$ achieving $\operatorname{rank}(\Gamma_{L_0}) = D^2$.
    ///
    /// @return `Some(L_0)` if injective, else `None`.
    pub fn get_injectivity_length(&self) -> Option<usize> {
        self.injectivity_length
    }

    /// Returns the target full operator-space rank $D^2$.
    ///
    /// @return Target rank $D^2$.
    pub fn get_target_rank(&self) -> usize {
        self.target_rank
    }

    /// Returns `(block_len, rank)` pairs measured for $L = 1 \dots L_{\max}$.
    ///
    /// @return Slice of `(L, rank(Gamma_L))` tuples.
    pub fn get_rank_by_block_length(&self) -> &[(usize, usize)] {
        &self.rank_by_block_length
    }

    /// Serializes this Condition C1 injectivity report to JSON.
    ///
    /// @return Compact JSON string.
    pub fn to_json(&self) -> String {
        let len_json = match self.injectivity_length {
            Some(l) => l.to_string(),
            None => "null".to_string(),
        };
        let ranks_json: Vec<String> = self
            .rank_by_block_length
            .iter()
            .map(|&(l, r)| format!("{{\"blockLength\":{},\"rank\":{}}}", l, r))
            .collect();
        format!(
            "{{\"isInjective\":{},\"injectivityLength\":{},\"targetRank\":{},\"rankByBlockLength\":[{}]}}",
            self.is_injective,
            len_json,
            self.target_rank,
            ranks_json.join(",")
        )
    }
}

impl ParentHamiltonianReport {
    /// Returns the model name.
    ///
    /// @return Model identifier slice.
    pub fn get_model(&self) -> &str {
        &self.model
    }

    /// Returns the local interaction range $L$.
    ///
    /// @return Block length $L$.
    pub fn get_block_length(&self) -> usize {
        self.block_length
    }

    /// Returns the finite chain size $N$ evaluated by exact diagonalization.
    ///
    /// @return Chain site count $N$.
    pub fn get_num_sites(&self) -> usize {
        self.num_sites
    }

    /// Returns the local block Hilbert dimension $d^L$.
    ///
    /// @return Local dimension $d^L$.
    pub fn get_local_hilbert_dim(&self) -> usize {
        self.local_hilbert_dim
    }

    /// Returns the MPS support dimension $\dim S_L = \operatorname{rank}(\Gamma_L)$.
    ///
    /// @return Support subspace dimension.
    pub fn get_support_dim(&self) -> usize {
        self.support_dim
    }

    /// Returns the parent projector rank $d^L - \dim S_L$.
    ///
    /// @return Orthogonal-complement rank.
    pub fn get_kernel_projector_rank(&self) -> usize {
        self.kernel_projector_rank
    }

    /// Returns whether the local interaction $h$ is Hermitian.
    ///
    /// @return Hermiticity verification flag.
    pub fn is_hermitian(&self) -> bool {
        self.is_hermitian
    }

    /// Returns whether $h^2 = h$ within numerical tolerance.
    ///
    /// @return Orthogonal projector verification flag.
    pub fn is_projector(&self) -> bool {
        self.is_projector
    }

    /// Returns whether both periodic and open chains attain zero frustration-free ground energy.
    ///
    /// @return Frustration-free verification flag.
    pub fn is_frustration_free(&self) -> bool {
        self.is_frustration_free
    }

    /// Returns the periodic-boundary ground-state energy.
    ///
    /// @return Ground energy $E_0^{\text{PBC}}$.
    pub fn get_periodic_ground_energy(&self) -> f64 {
        self.periodic_ground_energy
    }

    /// Returns the periodic-boundary ground-state degeneracy.
    ///
    /// @return Degeneracy count on the periodic ring.
    pub fn get_periodic_ground_degeneracy(&self) -> usize {
        self.periodic_ground_degeneracy
    }

    /// Returns the periodic-boundary energy gap above the ground subspace.
    ///
    /// @return Spectral gap $\Delta_{\text{PBC}} \ge 0$.
    pub fn get_periodic_spectral_gap(&self) -> f64 {
        self.periodic_spectral_gap
    }

    /// Returns the open-boundary ground-state energy.
    ///
    /// @return Ground energy $E_0^{\text{OBC}}$.
    pub fn get_open_ground_energy(&self) -> f64 {
        self.open_ground_energy
    }

    /// Returns the open-boundary ground-state degeneracy (revealing fractionalized edge modes).
    ///
    /// @return Degeneracy count on the open chain.
    pub fn get_open_ground_degeneracy(&self) -> usize {
        self.open_ground_degeneracy
    }

    /// Serializes this parent-Hamiltonian report to JSON.
    ///
    /// @return Compact JSON string.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"model\":\"{}\",\"blockLength\":{},\"numSites\":{},\"localHilbertDim\":{},\"supportDim\":{},\"kernelProjectorRank\":{},\"isHermitian\":{},\"isProjector\":{},\"isFrustrationFree\":{},\"periodicGroundEnergy\":{:.10},\"periodicGroundDegeneracy\":{},\"periodicSpectralGap\":{:.10},\"openGroundEnergy\":{:.10},\"openGroundDegeneracy\":{}}}",
            escape_json(&self.model),
            self.block_length,
            self.num_sites,
            self.local_hilbert_dim,
            self.support_dim,
            self.kernel_projector_rank,
            self.is_hermitian,
            self.is_projector,
            self.is_frustration_free,
            self.periodic_ground_energy,
            self.periodic_ground_degeneracy,
            self.periodic_spectral_gap,
            self.open_ground_energy,
            self.open_ground_degeneracy
        )
    }
}

impl SptPhaseReport {
    /// Returns the model name.
    ///
    /// @return Model name slice.
    pub fn get_model(&self) -> &str {
        &self.model
    }

    /// Returns the symmetry group label (e.g., `"Z2 x Z2"`).
    ///
    /// @return Symmetry group name slice.
    pub fn get_symmetry_group(&self) -> &str {
        &self.symmetry_group
    }

    /// Returns whether both symmetry generators satisfy the MPS Fundamental Theorem gauge relation.
    ///
    /// @return Symmetry verification flag.
    pub fn is_symmetry_verified(&self) -> bool {
        self.symmetry_verified
    }

    /// Returns the worst-case Frobenius residual across symmetry gauge checks.
    ///
    /// @return Maximum gauge residual $\max_g \|\sum_j (u_g)_{ij} A^j - e^{i\theta_g} V_g A^i V_g^\dagger\|_F$.
    pub fn get_max_gauge_residual(&self) -> f64 {
        self.max_gauge_residual
    }

    /// Returns the gauge-invariant 2-cocycle commutator $\chi(g, h) = \frac{1}{D}\operatorname{Tr}(V_g V_h V_g^\dagger V_h^\dagger)$.
    ///
    /// Equals `-1.0` for nontrivial SPT phases and `+1.0` for trivial phases.
    ///
    /// @return Real cocycle invariant $\chi \in \{-1, +1\}$.
    pub fn get_cocycle_invariant(&self) -> f64 {
        self.cocycle_invariant
    }

    /// Returns the cohomology class in $H^2(\mathbb{Z}_2 \times \mathbb{Z}_2, U(1)) \cong \mathbb{Z}_2$ (`0` trivial, `1` nontrivial).
    ///
    /// @return Class index `0` or `1`.
    pub fn get_cohomology_class(&self) -> u8 {
        self.cohomology_class
    }

    /// Returns `true` when `cohomology_class == 1` ($\chi = -1$).
    ///
    /// @return Nontrivial SPT flag.
    pub fn is_nontrivial_spt(&self) -> bool {
        self.is_nontrivial_spt
    }

    /// Returns `(distance, value)` pairs of the local two-point spin correlator $\langle S^z_0 S^z_r \rangle$.
    ///
    /// @return Slice of `(r, correlator)` pairs.
    pub fn get_local_correlator(&self) -> &[(usize, f64)] {
        &self.local_correlator
    }

    /// Returns `(distance, value)` pairs of the nonlocal string order parameter $O^z_{\text{string}}(r)$.
    ///
    /// @return Slice of `(r, string_order)` pairs.
    pub fn get_string_order(&self) -> &[(usize, f64)] {
        &self.string_order
    }

    /// Returns the infinite-chain bipartite Schmidt entanglement spectrum.
    ///
    /// @return Slice of descending Schmidt values.
    pub fn get_entanglement_spectrum(&self) -> &[f64] {
        &self.entanglement_spectrum
    }

    /// Returns the bipartite entanglement entropy $S = -\sum_k \lambda_k^2 \ln(\lambda_k^2)$ in nats.
    ///
    /// @return Entanglement entropy in nats.
    pub fn get_entanglement_entropy(&self) -> f64 {
        self.entanglement_entropy
    }

    /// Returns `true` if every significant Schmidt value appears with even degeneracy.
    ///
    /// @return Entanglement-spectrum degeneracy flag.
    pub fn is_entanglement_spectrum_degenerate(&self) -> bool {
        self.is_entanglement_spectrum_degenerate
    }

    /// Serializes this SPT phase diagnostic report to JSON.
    ///
    /// @return Compact JSON string.
    pub fn to_json(&self) -> String {
        let local_json: Vec<String> = self
            .local_correlator
            .iter()
            .map(|&(r, v)| format!("{{\"r\":{},\"value\":{:.10}}}", r, v))
            .collect();
        let string_json: Vec<String> = self
            .string_order
            .iter()
            .map(|&(r, v)| format!("{{\"r\":{},\"value\":{:.10}}}", r, v))
            .collect();
        let schmidt_json: Vec<String> = self
            .entanglement_spectrum
            .iter()
            .map(|&s| format!("{:.10}", s))
            .collect();
        format!(
            "{{\"model\":\"{}\",\"symmetryGroup\":\"{}\",\"symmetryVerified\":{},\"maxGaugeResidual\":{:.10e},\"cocycleInvariant\":{:.10},\"cohomologyClass\":{},\"isNontrivialSpt\":{},\"localCorrelator\":[{}],\"stringOrder\":[{}],\"entanglementSpectrum\":[{}],\"entanglementEntropy\":{:.10},\"isEntanglementSpectrumDegenerate\":{}}}",
            escape_json(&self.model),
            escape_json(&self.symmetry_group),
            self.symmetry_verified,
            self.max_gauge_residual,
            self.cocycle_invariant,
            self.cohomology_class,
            self.is_nontrivial_spt,
            local_json.join(","),
            string_json.join(","),
            schmidt_json.join(","),
            self.entanglement_entropy,
            self.is_entanglement_spectrum_degenerate
        )
    }
}

/// Returns the canonical spin-1 generators $(S^x, S^y, S^z)$ in the $\{|+1\rangle, |0\rangle, |-1\rangle\}$ basis.
///
/// @return Tuple `(sx, sy, sz)` of $3 \times 3$ Hermitian `Matrix` operators.
pub fn spin1_operators() -> (Matrix, Matrix, Matrix) {
    let inv_s2 = Complex::new(FRAC_1_SQRT_2, 0.0);
    let neg_i_s2 = Complex::new(0.0, -FRAC_1_SQRT_2);
    let pos_i_s2 = Complex::new(0.0, FRAC_1_SQRT_2);

    let mut sx = Matrix::zeros(3, 3);
    sx.set(0, 1, inv_s2);
    sx.set(1, 0, inv_s2);
    sx.set(1, 2, inv_s2);
    sx.set(2, 1, inv_s2);

    let mut sy = Matrix::zeros(3, 3);
    sy.set(0, 1, neg_i_s2);
    sy.set(1, 0, pos_i_s2);
    sy.set(1, 2, neg_i_s2);
    sy.set(2, 1, pos_i_s2);

    let mut sz = Matrix::zeros(3, 3);
    sz.set(0, 0, Complex::ONE);
    sz.set(2, 2, Complex::new(-1.0, 0.0));

    (sx, sy, sz)
}

/// Constructs the exact analytical two-site spin-1 AKLT spin-2 projector
/// $P^{(2)}_{j, j+1} = \frac{1}{2} \vec{S}_1 \cdot \vec{S}_2 + \frac{1}{6}(\vec{S}_1 \cdot \vec{S}_2)^2 + \frac{1}{3} I_9$.
///
/// @return $9 \times 9$ Hermitian orthogonal projector onto the total spin $S_{\text{tot}} = 2$ subspace.
pub fn aklt_spin2_projector() -> Matrix {
    let (sx, sy, sz) = spin1_operators();
    let s1_dot_s2 = sx
        .tensor(&sx)
        .add(&sy.tensor(&sy))
        .expect("spin-1 tensor sum")
        .add(&sz.tensor(&sz))
        .expect("spin-1 tensor sum");
    let s1_dot_s2_sq = s1_dot_s2.mul(&s1_dot_s2).expect("9x9 square");
    let eye9 = Matrix::identity(9);

    s1_dot_s2
        .scale(Complex::new(0.5, 0.0))
        .add(&s1_dot_s2_sq.scale(Complex::new(1.0 / 6.0, 0.0)))
        .expect("AKLT linear + quadratic")
        .add(&eye9.scale(Complex::new(1.0 / 3.0, 0.0)))
        .expect("AKLT identity shift")
}

/// Assembles the full $d^N \times d^N$ chain Hamiltonian $H = \sum_j h_{j, \dots, j+L-1}$
/// from a local `block_len`-site interaction term on `num_sites` sites (periodic or open).
///
/// @param local_term Local $d^L \times d^L$ interaction `Matrix` in big-endian site order.
/// @param local_dim Physical dimension $d \ge 2$ per site.
/// @param block_len Interaction range $L \ge 1$.
/// @param num_sites Total chain length $N \ge L$ (must satisfy $d^N \le \text{MAX\_CHAIN\_EXACT\_DIM}$).
/// @param periodic `true` for periodic boundary conditions (wrap-around ring), `false` for open chain.
/// @return `Ok(Matrix)` of shape $d^N \times d^N$, or `Err(String)` on dimension error or cap overflow.
pub fn build_chain_hamiltonian(
    local_term: &Matrix,
    local_dim: usize,
    block_len: usize,
    num_sites: usize,
    periodic: bool,
) -> Result<Matrix, String> {
    if local_dim < 2 {
        return Err(format!(
            "build_chain_hamiltonian requires local_dim >= 2, got {}",
            local_dim
        ));
    }
    if block_len == 0 || num_sites < block_len {
        return Err(format!(
            "Invalid chain parameters: num_sites={} must be >= block_len={} >= 1",
            num_sites, block_len
        ));
    }
    let block_hilbert = local_dim
        .checked_pow(block_len as u32)
        .ok_or_else(|| "Block Hilbert dimension overflow".to_string())?;
    if local_term.get_rows() != block_hilbert || local_term.get_cols() != block_hilbert {
        return Err(format!(
            "Local term must be {}x{} for d={}, L={}, got {}x{}",
            block_hilbert,
            block_hilbert,
            local_dim,
            block_len,
            local_term.get_rows(),
            local_term.get_cols()
        ));
    }
    let total_dim = local_dim
        .checked_pow(num_sites as u32)
        .ok_or_else(|| "Chain Hilbert dimension overflow".to_string())?;
    if total_dim > MAX_CHAIN_EXACT_DIM {
        return Err(format!(
            "Exact chain Hilbert dimension {}^{} = {} exceeds cap {}",
            local_dim, num_sites, total_dim, MAX_CHAIN_EXACT_DIM
        ));
    }

    // Precompute powers of d in big-endian order: stride[site] = d^{N - 1 - site}.
    let mut strides = vec![1usize; num_sites];
    for site in (0..num_sites - 1).rev() {
        strides[site] = strides[site + 1] * local_dim;
    }
    let mut local_strides = vec![1usize; block_len];
    for m in (0..block_len - 1).rev() {
        local_strides[m] = local_strides[m + 1] * local_dim;
    }

    let num_terms = if periodic {
        num_sites
    } else {
        num_sites - block_len + 1
    };

    let mut total_h = Matrix::zeros(total_dim, total_dim);
    let mut digits = vec![0usize; num_sites];

    for ket in 0..total_dim {
        // Decode big-endian digits of ket.
        let mut rem = ket;
        for s in 0..num_sites {
            digits[s] = rem / strides[s];
            rem %= strides[s];
        }

        for start in 0..num_terms {
            let mut k_loc = 0usize;
            for m in 0..block_len {
                k_loc += digits[(start + m) % num_sites] * local_strides[m];
            }

            for b_loc in 0..block_hilbert {
                let val = local_term.get(b_loc, k_loc);
                if val.norm_sq() == 0.0 {
                    continue;
                }
                let mut bra = ket;
                let mut b_rem = b_loc;
                for m in 0..block_len {
                    let site = (start + m) % num_sites;
                    let new_d = b_rem / local_strides[m];
                    b_rem %= local_strides[m];
                    let old_d = digits[site];
                    if new_d != old_d {
                        bra = bra + new_d * strides[site] - old_d * strides[site];
                    }
                }
                let cur = total_h.get(bra, ket);
                total_h.set(bra, ket, cur + val);
            }
        }
    }

    Ok(total_h)
}

/// Checks whether a descending Schmidt spectrum displays even-multiplicity degeneracy
/// characteristic of nontrivial 1D SPT phases.
///
/// Filters to significant values $\lambda_k > 10^{-4} \lambda_0$, requires at least two significant
/// values and an even count, and verifies each consecutive pair satisfies
/// $|\lambda_{2k} - \lambda_{2k+1}| \le \text{rel\_tol} \cdot \lambda_{2k}$.
///
/// @param schmidt_values Non-negative descending Schmidt values.
/// @param rel_tol Relative pairing tolerance (e.g., `1e-3` for infinite MPS, `0.05` for short open chains).
/// @return `true` if the significant entanglement spectrum is evenly degenerate.
pub fn is_entanglement_spectrum_degenerate(schmidt_values: &[f64], rel_tol: f64) -> bool {
    let lead = schmidt_values.first().copied().unwrap_or(0.0);
    if lead <= 1e-12 {
        return false;
    }
    let threshold = lead * 1e-4;
    let sig: Vec<f64> = schmidt_values
        .iter()
        .copied()
        .filter(|&s| s > threshold)
        .collect();
    if sig.len() < 2 || sig.len() % 2 != 0 {
        return false;
    }
    for pair in sig.chunks_exact(2) {
        let diff = (pair[0] - pair[1]).abs();
        if diff > rel_tol * pair[0].max(1e-12) {
            return false;
        }
    }
    true
}

/// Performs comprehensive $\mathbb{Z}_2 \times \mathbb{Z}_2$ SPT phase diagnostics on a
/// translation-invariant MPS:
/// 1. Extracts virtual projective symmetry matrices $(V_{g_1}, V_{g_2})$ via the Fundamental Theorem
///    of MPS from the mixed transfer matrices $\mathbb{E}_{u_g}$ and verifies the exact gauge identity.
/// 2. Computes the gauge-invariant 2-cocycle $\chi(g_1, g_2) = \frac{1}{D}\operatorname{Tr}(V_{g_1} V_{g_2} V_{g_1}^\dagger V_{g_2}^\dagger) \in \{+1, -1\}$.
/// 3. Computes local spin-spin correlators vs. nonlocal string order parameters at distances $r = 1 \dots \text{max\_r}$.
/// 4. Computes the infinite-chain bipartite entanglement spectrum, entropy (nats), and degeneracy flag.
///
/// Supports spin-1 ($d = 3$, using $u_x = e^{i\pi S^x}, u_z = e^{i\pi S^z}$) and spin-$\frac{1}{2}$
/// ($d = 2$, blocking two sites to test $u_{g_1} = X \otimes I, u_{g_2} = I \otimes X$).
///
/// @param mps Translation-invariant MPS to classify.
/// @param max_r Maximum separation $R \ge 1$ for local and string correlators.
/// @return `Ok(SptPhaseReport)` or `Err(String)` on unsupported physical dimension or invalid input.
pub fn analyze_spt_phase(
    mps: &TranslationInvariantMps,
    max_r: usize,
) -> Result<SptPhaseReport, String> {
    if max_r == 0 {
        return Err("analyze_spt_phase requires max_r >= 1".to_string());
    }

    let (eff_mps, u1, u2) = match mps.physical_dim {
        3 => {
            // Spin-1 Z2 x Z2 pi-rotations: u_z = diag(-1, 1, -1), u_x = e^{i pi S^x}.
            let mut u_z = Matrix::zeros(3, 3);
            u_z.set(0, 0, Complex::new(-1.0, 0.0));
            u_z.set(1, 1, Complex::ONE);
            u_z.set(2, 2, Complex::new(-1.0, 0.0));

            let mut u_x = Matrix::zeros(3, 3);
            u_x.set(0, 2, Complex::new(-1.0, 0.0));
            u_x.set(1, 1, Complex::new(-1.0, 0.0));
            u_x.set(2, 0, Complex::new(-1.0, 0.0));

            (mps.clone(), u_x, u_z)
        }
        2 => {
            // Spin-1/2 2-site unit cell Z2 x Z2 generators: X \otimes I and I \otimes X.
            let blocked = mps.block_sites(2)?;
            let eye2 = Matrix::identity(2);
            let mut pauli_x = Matrix::zeros(2, 2);
            pauli_x.set(0, 1, Complex::ONE);
            pauli_x.set(1, 0, Complex::ONE);
            let u_g1 = pauli_x.tensor(&eye2);
            let u_g2 = eye2.tensor(&pauli_x);
            (blocked, u_g1, u_g2)
        }
        d => {
            return Err(format!(
                "analyze_spt_phase supports spin-1/2 (d=2) and spin-1 (d=3) MPS, got d={}",
                d
            ));
        }
    };

    let (v1, res1) = extract_and_verify_virtual_symmetry(&eff_mps, &u1)?;
    let (v2, res2) = extract_and_verify_virtual_symmetry(&eff_mps, &u2)?;
    let max_gauge_residual = res1.max(res2);
    let symmetry_verified = max_gauge_residual < 1e-7;

    // Gauge-invariant 2-cocycle commutator: chi(g1, g2) = (1/D) Tr(V1 V2 V1^dag V2^dag).
    let commutator = v1.mul(&v2)?.mul(&v1.dagger())?.mul(&v2.dagger())?;
    let cocycle_invariant = commutator.trace()?.get_re() / (eff_mps.bond_dim as f64);
    let cohomology_class = if cocycle_invariant < 0.0 { 1 } else { 0 };
    let is_nontrivial_spt = cohomology_class == 1;

    // Exact transfer-matrix local correlator and string order parameter for r = 1..=max_r.
    let (local_correlator, string_order) = compute_local_and_string_correlators(mps, max_r)?;

    // Infinite-chain bipartite Schmidt spectrum & entanglement entropy (nats).
    let entanglement_spectrum = mps.entanglement_spectrum()?;
    let entanglement_entropy = schmidt_entropy_nats(&entanglement_spectrum);
    let degenerate = is_entanglement_spectrum_degenerate(&entanglement_spectrum, 1e-3);

    Ok(SptPhaseReport {
        model: mps.name.clone(),
        symmetry_group: "Z2 x Z2".to_string(),
        symmetry_verified,
        max_gauge_residual,
        cocycle_invariant,
        cohomology_class,
        is_nontrivial_spt,
        local_correlator,
        string_order,
        entanglement_spectrum,
        entanglement_entropy,
        is_entanglement_spectrum_degenerate: degenerate,
    })
}

/// Computes all eigenvalues of an arbitrary (possibly non-Hermitian) square complex matrix
/// using Householder reduction to upper Hessenberg form followed by Wilkinson-shifted complex QR
/// iteration, sorted descending by modulus $|\lambda|$.
///
/// @param matrix Square $n \times n$ complex `Matrix`.
/// @return `Ok(Vec<Complex>)` of length $n$ sorted descending by $|\lambda|$, or `Err(String)` if non-square.
pub fn complex_eigenvalues(matrix: &Matrix) -> Result<Vec<Complex>, String> {
    let n = matrix.get_rows();
    if n != matrix.get_cols() {
        return Err(format!(
            "complex_eigenvalues requires a square matrix, got {}x{}",
            matrix.get_rows(),
            matrix.get_cols()
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    if n == 1 {
        return Ok(vec![matrix.get(0, 0)]);
    }

    let mut h = matrix.clone();
    reduce_to_upper_hessenberg(&mut h);

    let mut eigenvalues = Vec::with_capacity(n);
    let mut hi = n - 1;
    let mut iter_since_deflation = 0usize;
    let max_total_iters = 200 * n;
    let mut total_iters = 0usize;

    while hi > 0 && total_iters < max_total_iters {
        // Scan upward from hi to find a negligible subdiagonal entry.
        let mut l = hi;
        while l > 0 {
            let sub = h.get(l, l - 1).norm_sq().sqrt();
            let diag_scale = h.get(l - 1, l - 1).norm_sq().sqrt()
                + h.get(l, l).norm_sq().sqrt()
                + 1e-15;
            if sub <= 1e-14 * diag_scale {
                h.set(l, l - 1, Complex::ZERO);
                break;
            }
            l -= 1;
        }

        if l == hi {
            eigenvalues.push(h.get(hi, hi));
            hi -= 1;
            iter_since_deflation = 0;
            continue;
        }

        if l + 1 == hi {
            let (e1, e2) = eigenvalues_2x2(
                h.get(l, l),
                h.get(l, hi),
                h.get(hi, l),
                h.get(hi, hi),
            );
            eigenvalues.push(e1);
            eigenvalues.push(e2);
            if l == 0 {
                break;
            }
            hi = l - 1;
            iter_since_deflation = 0;
            continue;
        }

        // Choose Wilkinson shift (or exceptional shift every 15 stalled iterations to break cycles).
        iter_since_deflation += 1;
        total_iters += 1;
        let shift = if iter_since_deflation % 15 == 0 {
            let mag = h.get(hi, hi - 1).norm_sq().sqrt() + 1e-6;
            h.get(hi, hi) + Complex::new(0.75 * mag, 0.4375 * mag)
        } else {
            let a = h.get(hi - 1, hi - 1);
            let b = h.get(hi - 1, hi);
            let c = h.get(hi, hi - 1);
            let d = h.get(hi, hi);
            let (e1, e2) = eigenvalues_2x2(a, b, c, d);
            if (e1 - d).norm_sq() <= (e2 - d).norm_sq() {
                e1
            } else {
                e2
            }
        };

        hessenberg_qr_step(&mut h, l, hi, shift);
    }

    if eigenvalues.len() < n {
        // Record remaining diagonal entries (covers hi == 0 cleanly).
        for i in 0..=(n - 1 - eigenvalues.len()) {
            eigenvalues.push(h.get(i, i));
        }
    }

    // Sort descending by modulus, then real part, then imaginary part for deterministic output.
    eigenvalues.sort_by(|a, b| {
        b.norm_sq()
            .total_cmp(&a.norm_sq())
            .then_with(|| b.get_re().total_cmp(&a.get_re()))
            .then_with(|| b.get_im().total_cmp(&a.get_im()))
    });

    Ok(eigenvalues)
}

/// Computes the bipartite von Neumann entanglement entropy $S = -\sum_k \lambda_k^2 \ln(\lambda_k^2)$ in nats.
///
/// @param schmidt_values Normalized Schmidt values $\lambda_k \ge 0$.
/// @return Non-negative entropy in nats.
pub(crate) fn schmidt_entropy_nats(schmidt_values: &[f64]) -> f64 {
    let mut s = 0.0f64;
    for &lam in schmidt_values {
        let p = lam * lam;
        if p > 1e-15 {
            s -= p * p.ln();
        }
    }
    s.max(0.0)
}

/// Builds the flat row-major $d^L \times D^2$ matrix representation of $\Gamma_L: M_D(\mathbb{C}) \to (\mathbb{C}^d)^{\otimes L}$.
///
/// Entry `(row, a * D + b)` equals $(A^{i_0} \cdots A^{i_{L-1}})_{b, a} = \operatorname{Tr}(E_{ab} A^{i_0}\cdots A^{i_{L-1}})$.
///
/// @param products Length-$d^L$ list of $D \times D$ matrix products.
/// @param bond_dim Virtual bond dimension $D$.
/// @return Flat row-major `Vec<Complex>` of length $d^L \cdot D^2$.
fn build_gamma_matrix(products: &[Matrix], bond_dim: usize) -> Vec<Complex> {
    let rows = products.len();
    let cols = bond_dim * bond_dim;
    let mut out = vec![Complex::ZERO; rows * cols];
    for (r, mat) in products.iter().enumerate() {
        let row_off = r * cols;
        for a in 0..bond_dim {
            for b in 0..bond_dim {
                out[row_off + a * bond_dim + b] = mat.get(b, a);
            }
        }
    }
    out
}

/// Counts singular values strictly above `RANK_REL_TOL * sigma_max`.
///
/// @param singular_values Descending non-negative singular values.
/// @return Numerical rank.
fn numerical_rank(singular_values: &[f64]) -> usize {
    let lead = singular_values.first().copied().unwrap_or(0.0);
    if lead <= 1e-12 {
        return 0;
    }
    let cutoff = lead * RANK_REL_TOL;
    singular_values.iter().filter(|&&s| s > cutoff).count()
}

/// Extracts ground energy, ground degeneracy, and first excitation gap from descending eigenvalues.
///
/// @param descending_evals Hermitian eigenvalues sorted descending $\lambda_0 \ge \dots \ge \lambda_{n-1}$.
/// @return Tuple `(ground_energy, degeneracy, spectral_gap)`.
fn extract_ground_spectral_metrics(descending_evals: &[f64]) -> (f64, usize, f64) {
    if descending_evals.is_empty() {
        return (0.0, 0, 0.0);
    }
    let e0 = descending_evals[descending_evals.len() - 1];
    let deg_tol = 1e-7;
    let degeneracy = descending_evals
        .iter()
        .rev()
        .take_while(|&&e| (e - e0).abs() <= deg_tol)
        .count();
    let gap = descending_evals
        .iter()
        .rev()
        .find(|&&e| e > e0 + deg_tol)
        .map(|&e1| e1 - e0)
        .unwrap_or(0.0);
    (e0, degeneracy, gap)
}

/// Extracts the virtual projective symmetry unitary $V_g$ and phase $e^{i\theta_g}$ from the
/// Fundamental Theorem of MPS for a physical symmetry unitary $u_g$, and returns `(V_g, residual)`.
///
/// Finds the dominant unit-modulus eigenvalue $\lambda = e^{i\theta_g}$ of the mixed transfer
/// matrix $\mathbb{E}_{u_g} = \sum_{ij} (u_g)_{ij} (A^j \otimes \bar{A}^i)$, extracts its
/// nullspace eigenmatrix $V_g$ via `thin_svd`, normalizes $V_g$ to unitary scale, and measures
/// $\max_i \|\sum_j (u_g)_{ij} A^j - e^{i\theta_g} V_g A^i V_g^\dagger\|_F$.
///
/// @param mps Translation-invariant MPS (in canonical form).
/// @param u_g Physical $d \times d$ unitary symmetry operator.
/// @return `Ok((V_g, gauge_residual))` or `Err(String)`.
fn extract_and_verify_virtual_symmetry(
    mps: &TranslationInvariantMps,
    u_g: &Matrix,
) -> Result<(Matrix, f64), String> {
    let d_b = mps.bond_dim;
    let d2 = d_b * d_b;

    // Build mixed transfer matrix acting on vec(X): E_ug * vec(X) = vec(sum_{i,j} (u_g)_{ij} A^j X (A^i)^dag).
    // Using row-major vectorization: vec(A X B^T) = (A \otimes B) vec(X), so for A^j X (A^i)^dag = A^j X (bar(A^i))^T,
    // the operator is sum_{i,j} (u_g)_{ij} (A^j \otimes bar(A^i)) = generalized_transfer_matrix(u_g)!
    let e_ug = mps.generalized_transfer_matrix(u_g)?;
    let evals = complex_eigenvalues(&e_ug)?;
    let lambda = evals.first().copied().unwrap_or(Complex::ONE);

    // Solve (E_ug - lambda * I) vec(V_g) = 0 via thin SVD (right singular vector of smallest singular value).
    let shifted = e_ug.sub(&Matrix::identity(d2).scale(lambda))?;
    let svd = thin_svd(shifted.get_entries(), d2, d2)?;
    let vt = svd.get_vt();
    let last_row = d2 - 1;

    let mut v_g = Matrix::zeros(d_b, d_b);
    for r in 0..d_b {
        for c in 0..d_b {
            v_g.set(r, c, vt[last_row * d2 + r * d_b + c].conj());
        }
    }

    // Rescale V_g so ||V_g||_F = sqrt(D) (exact unitary normalization when V_g is unitary).
    let norm = v_g.frobenius_norm();
    if norm > 1e-15 {
        v_g = v_g.scale(Complex::new((d_b as f64).sqrt() / norm, 0.0));
    }

    // Verify unitarity residual and MPS gauge relation residual.
    let unitarity_err = v_g
        .dagger()
        .mul(&v_g)?
        .sub(&Matrix::identity(d_b))?
        .frobenius_norm();

    let v_dag = v_g.dagger();
    let mut max_res = unitarity_err;
    for i in 0..mps.physical_dim {
        let mut lhs = Matrix::zeros(d_b, d_b);
        for j in 0..mps.physical_dim {
            let coeff = u_g.get(i, j);
            if coeff.norm_sq() == 0.0 {
                continue;
            }
            lhs = lhs.add(&mps.tensors[j].scale(coeff))?;
        }
        let rhs = v_g.mul(&mps.tensors[i])?.mul(&v_dag)?.scale(lambda);
        let res = lhs.sub(&rhs)?.frobenius_norm();
        if res > max_res {
            max_res = res;
        }
    }

    Ok((v_g, max_res))
}

/// Computes exact thermodynamic local spin-spin correlator and string order parameter for $r = 1 \dots \text{max\_r}$
/// via left/right fixed-point transfer-matrix contractions.
///
/// - For spin-1 ($d = 3$): local correlator $\langle S^z_0 S^z_r \rangle$ and
///   AKLT string order $O^z_{\text{string}}(r) = -\langle S^z_0 \exp(i\pi \sum_{k=1}^{r-1} S^z_k) S^z_r \rangle$.
/// - For spin-$\frac{1}{2}$ ($d = 2$, e.g. 1D cluster state): local correlator $\langle Z_0 Z_r \rangle$
///   and odd-site cluster string order $\langle Z_0 X_1 X_3 \cdots Z_{2r} \rangle$ evaluated on the 2-site unit cell.
///
/// @param mps Translation-invariant MPS.
/// @param max_r Maximum distance $R \ge 1$.
/// @return `Ok((local_correlators, string_orders))` or `Err(String)`.
fn compute_local_and_string_correlators(
    mps: &TranslationInvariantMps,
    max_r: usize,
) -> Result<(Vec<(usize, f64)>, Vec<(usize, f64)>), String> {
    if mps.physical_dim == 3 {
        let (_, _, sz) = spin1_operators();
        let mut string_op = Matrix::zeros(3, 3);
        string_op.set(0, 0, Complex::new(-1.0, 0.0));
        string_op.set(1, 1, Complex::ONE);
        string_op.set(2, 2, Complex::new(-1.0, 0.0));

        let (rho_l, rho_r) = mps.fixed_point_density_matrices()?;
        let left_vec = vectorize_row_major(&rho_l);
        let right_vec = vectorize_row_major(&rho_r);

        let e_id = mps.transfer_matrix();
        let e_sz = mps.generalized_transfer_matrix(&sz)?;
        let e_str = mps.generalized_transfer_matrix(&string_op)?;

        let mut local_out = Vec::with_capacity(max_r);
        let mut string_out = Vec::with_capacity(max_r);

        // Maintain v_local = E^{r-1} E_sz |R> and v_string = E_str^{r-1} E_sz |R>.
        let mut v_local = mat_vec_mul(&e_sz, &right_vec);
        let mut v_string = v_local.clone();

        for r in 1..=max_r {
            if r > 1 {
                v_local = mat_vec_mul(&e_id, &v_local);
                v_string = mat_vec_mul(&e_str, &v_string);
            }
            let end_local = mat_vec_mul(&e_sz, &v_local);
            let end_string = mat_vec_mul(&e_sz, &v_string);

            let corr_val = inner_product_bra_ket(&left_vec, &end_local).get_re();
            let str_val = -inner_product_bra_ket(&left_vec, &end_string).get_re();
            local_out.push((r, corr_val));
            string_out.push((r, str_val));
        }

        return Ok((local_out, string_out));
    }

    // Spin-1/2 (d = 2): evaluate local <Z_0 Z_r> and cluster string order <Z_0 X_1 X_3 ... Z_{2r}>.
    let mut pauli_z = Matrix::zeros(2, 2);
    pauli_z.set(0, 0, Complex::ONE);
    pauli_z.set(1, 1, Complex::new(-1.0, 0.0));
    let mut pauli_x = Matrix::zeros(2, 2);
    pauli_x.set(0, 1, Complex::ONE);
    pauli_x.set(1, 0, Complex::ONE);
    let eye2 = Matrix::identity(2);

    let (rho_l, rho_r) = mps.fixed_point_density_matrices()?;
    let left_vec = vectorize_row_major(&rho_l);
    let right_vec = vectorize_row_major(&rho_r);

    let e_id = mps.transfer_matrix();
    let e_z = mps.generalized_transfer_matrix(&pauli_z)?;
    let e_x = mps.generalized_transfer_matrix(&pauli_x)?;
    let e_zx = e_z.mul(&e_x)?;
    let e_ix = e_id.mul(&e_x)?;
    let _ = eye2;

    let mut local_out = Vec::with_capacity(max_r);
    let mut string_out = Vec::with_capacity(max_r);

    let mut v_local = mat_vec_mul(&e_z, &right_vec);
    let mut v_str = mat_vec_mul(&e_z, &right_vec);

    for r in 1..=max_r {
        if r > 1 {
            v_local = mat_vec_mul(&e_id, &v_local);
            v_str = mat_vec_mul(&e_ix, &v_str);
        }
        let end_local = mat_vec_mul(&e_z, &v_local);
        let end_str = mat_vec_mul(&e_zx, &v_str);
        local_out.push((r, inner_product_bra_ket(&left_vec, &end_local).get_re()));
        string_out.push((r, inner_product_bra_ket(&left_vec, &end_str).get_re()));
    }

    Ok((local_out, string_out))
}

/// Vectorizes a $D \times D$ matrix into a $D^2$-length column vector in row-major order.
///
/// @param mat Square $D \times D$ matrix.
/// @return Row-major `Vec<Complex>` of length $D^2$.
fn vectorize_row_major(mat: &Matrix) -> Vec<Complex> {
    mat.get_entries().to_vec()
}

/// Computes matrix-vector product $y = M x$.
///
/// @param mat $m \times n$ matrix.
/// @param x Length-$n$ vector.
/// @return Length-$m$ vector $M x$.
fn mat_vec_mul(mat: &Matrix, x: &[Complex]) -> Vec<Complex> {
    let rows = mat.get_rows();
    let cols = mat.get_cols();
    let mut y = vec![Complex::ZERO; rows];
    for r in 0..rows {
        let mut sum = Complex::ZERO;
        for c in 0..cols {
            sum += mat.get(r, c) * x[c];
        }
        y[r] = sum;
    }
    y
}

/// Computes the standard Hermitian inner product $\langle u | v \rangle = \sum_i \bar{u}_i v_i$.
///
/// @param u Left vector (conjugated).
/// @param v Right vector.
/// @return Complex inner product.
fn inner_product_bra_ket(u: &[Complex], v: &[Complex]) -> Complex {
    let mut acc = Complex::ZERO;
    for (&a, &b) in u.iter().zip(v.iter()) {
        acc += a.conj() * b;
    }
    acc
}

/// Reduces a square complex matrix $A$ in-place to upper Hessenberg form via unitary Householder similarities.
///
/// Side effect: mutates `h` in-place to $Q^\dagger A Q$.
///
/// @param h Square $n \times n$ complex matrix.
fn reduce_to_upper_hessenberg(h: &mut Matrix) {
    let n = h.get_rows();
    if n <= 2 {
        return;
    }

    for k in 0..(n - 2) {
        let len = n - k - 1;
        let mut x = Vec::with_capacity(len);
        let mut norm_sq = 0.0f64;
        for i in (k + 1)..n {
            let val = h.get(i, k);
            norm_sq += val.norm_sq();
            x.push(val);
        }
        let norm_x = norm_sq.sqrt();
        if norm_x <= 1e-30 {
            continue;
        }

        let x0_mag = x[0].norm_sq().sqrt();
        let omega = if x0_mag > 0.0 {
            x[0].scale(1.0 / x0_mag)
        } else {
            Complex::ONE
        };

        let mut v = x;
        v[0] += omega.scale(norm_x);
        let v_norm_sq: f64 = v.iter().map(|z| z.norm_sq()).sum();
        if v_norm_sq <= 1e-30 {
            continue;
        }
        let beta = 2.0 / v_norm_sq;

        // Left update: H[k+1..n, k..n] <- (I - beta v v^dag) H[k+1..n, k..n].
        for c in k..n {
            let mut dot = Complex::ZERO;
            for (idx, &vi) in v.iter().enumerate() {
                dot += vi.conj() * h.get(k + 1 + idx, c);
            }
            let factor = dot.scale(beta);
            for (idx, &vi) in v.iter().enumerate() {
                let row = k + 1 + idx;
                let cur = h.get(row, c);
                h.set(row, c, cur - factor * vi);
            }
        }

        // Right update: H[0..n, k+1..n] <- H[0..n, k+1..n] (I - beta v v^dag).
        for r in 0..n {
            let mut dot = Complex::ZERO;
            for (idx, &vi) in v.iter().enumerate() {
                dot += h.get(r, k + 1 + idx) * vi;
            }
            let factor = dot.scale(beta);
            for (idx, &vi) in v.iter().enumerate() {
                let col = k + 1 + idx;
                let cur = h.get(r, col);
                h.set(r, col, cur - factor * vi.conj());
            }
        }

        for i in (k + 2)..n {
            h.set(i, k, Complex::ZERO);
        }
    }
}

/// Applies one shifted complex Hessenberg QR iteration step on active block `h[l..=hi, l..=hi]`.
///
/// Side effect: mutates `h[l..=hi, l..=hi]` in-place by unitary similarity $Q^\dagger (H - \mu I) Q + \mu I$.
///
/// @param h Upper Hessenberg matrix.
/// @param l Active block start index.
/// @param hi Active block end index ($hi > l$).
/// @param shift Complex Wilkinson shift $\mu$.
fn hessenberg_qr_step(h: &mut Matrix, l: usize, hi: usize, shift: Complex) {
    for i in l..=hi {
        let d = h.get(i, i);
        h.set(i, i, d - shift);
    }

    let steps = hi - l;
    let mut cs = Vec::with_capacity(steps);
    let mut ss = Vec::with_capacity(steps);

    // QR factorization of (H - mu I) via complex Givens rotations on subdiagonal entries.
    for i in l..hi {
        let x = h.get(i, i);
        let y = h.get(i + 1, i);
        let (c, s) = complex_givens(x, y);
        cs.push(c);
        ss.push(s);

        let neg_s_conj = s.conj().scale(-1.0);
        for col in i..=hi {
            let u = h.get(i, col);
            let v = h.get(i + 1, col);
            h.set(i, col, u.scale(c) + s * v);
            h.set(i + 1, col, neg_s_conj * u + v.scale(c));
        }
        h.set(i + 1, i, Complex::ZERO);
    }

    // Multiply R * Q on the right by G_i^dag.
    for (idx, i) in (l..hi).enumerate() {
        let c = cs[idx];
        let s = ss[idx];
        let s_conj = s.conj();
        let neg_s = s.scale(-1.0);
        let row_end = (i + 2).min(hi);
        for row in l..=row_end {
            let a = h.get(row, i);
            let b = h.get(row, i + 1);
            h.set(row, i, a.scale(c) + b * s_conj);
            h.set(row, i + 1, a * neg_s + b.scale(c));
        }
    }

    for i in l..=hi {
        let d = h.get(i, i);
        h.set(i, i, d + shift);
    }
}

/// Computes unitary complex Givens parameters `(c, s)` with real $c \ge 0$ and $c^2 + |s|^2 = 1$
/// such that $\begin{pmatrix} c & s \\ -\bar{s} & c \end{pmatrix} \begin{pmatrix} x \\ y \end{pmatrix} = \begin{pmatrix} r \\ 0 \end{pmatrix}$.
///
/// @param x Upper pivot entry.
/// @param y Lower entry to annihilate.
/// @return Tuple `(c, s)`.
fn complex_givens(x: Complex, y: Complex) -> (f64, Complex) {
    let y_norm = y.norm_sq().sqrt();
    if y_norm <= 1e-30 {
        return (1.0, Complex::ZERO);
    }
    let x_norm = x.norm_sq().sqrt();
    if x_norm <= 1e-30 {
        return (0.0, Complex::ONE);
    }
    let r = (x.norm_sq() + y.norm_sq()).sqrt();
    let c = x_norm / r;
    let x_phase = x.scale(1.0 / x_norm);
    let s = x_phase * y.conj().scale(1.0 / r);
    (c, s)
}

/// Solves the exact characteristic quadratic of a $2 \times 2$ complex matrix `[[a, b], [c, d]]`.
///
/// @param a Top-left entry.
/// @param b Top-right entry.
/// @param c Bottom-left entry.
/// @param d Bottom-right entry.
/// @return Pair of exact complex eigenvalues `(lambda_1, lambda_2)`.
fn eigenvalues_2x2(a: Complex, b: Complex, c: Complex, d: Complex) -> (Complex, Complex) {
    let half_tr = (a + d).scale(0.5);
    let half_diff = (a - d).scale(0.5);
    let disc = half_diff * half_diff + b * c;
    let root = complex_sqrt(disc);
    (half_tr + root, half_tr - root)
}

/// Computes the principal complex square root $\sqrt{z}$ without catastrophic cancellation.
///
/// @param z Input complex number.
/// @return Principal square root $w$ with $w^2 = z$.
fn complex_sqrt(z: Complex) -> Complex {
    let a = z.get_re();
    let b = z.get_im();
    let r = z.norm_sq().sqrt();
    if r == 0.0 {
        return Complex::ZERO;
    }
    if a >= 0.0 {
        let u = ((r + a) * 0.5).sqrt();
        let v = if u > 0.0 { b / (2.0 * u) } else { 0.0 };
        Complex::new(u, v)
    } else {
        let v_mag = ((r - a) * 0.5).sqrt();
        let v = if b < 0.0 { -v_mag } else { v_mag };
        let u = if v.abs() > 0.0 { b / (2.0 * v) } else { 0.0 };
        Complex::new(u, v)
    }
}

/// Escapes quotes and backslashes for compact JSON string emission.
///
/// @param s Raw string slice.
/// @return Escaped JSON string content.
fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"")
}
