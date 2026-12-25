//! Matrix Product Operator (MPO) Hamiltonians and two-site variational DMRG for arbitrary
//! local Hilbert-space dimension $d \ge 2$.
//!
//! Implements:
//! - General local-dimension `MpoSite` and `Mpo` with built-in Transverse-Field Ising ($d=2, D_W=3$),
//!   Heisenberg XXZ ($d=2, D_W=5$), and exact spin-1 AKLT parent Hamiltonian ($d=3$, SVD-factored from
//!   the exact two-site spin-2 projector $P^{(2)}$ to machine precision)
//! - Exact dense matrix expansion `Mpo::to_dense_matrix` for small-chain ED verification
//! - Mixed-canonical `ManyBodyMps` with Householder thin QR/LQ canonicalization and exact environment caches
//! - Matrix-free two-site effective Hamiltonian contraction $H_{\text{eff}} \cdot \Theta$ with sparse MPO skipping
//! - Full-reorthogonalized Lanczos eigensolver with exact dense Jacobi fallback for small blocks ($\le 24$)
//! - Two-site variational DMRG returning `DmrgReport` with sweep energies, Schmidt spectrum,
//!   entanglement entropy (nats), truncation error, and SPT entanglement-degeneracy flag
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends manybody::mps_theory, qit::matrix, simulator::complex, simulator::mps, simulator::sampler

use crate::manybody::mps_theory::{
    aklt_spin2_projector, is_entanglement_spectrum_degenerate, schmidt_entropy_nats,
    MAX_CHAIN_EXACT_DIM,
};
use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;
use crate::simulator::mps::thin_svd;
use crate::simulator::sampler::Sampler;

/// Block dimension threshold at or below which two-site DMRG uses exact dense Hermitian Jacobi
/// diagonalization instead of Krylov Lanczos iteration.
const DENSE_SOLVER_THRESHOLD: usize = 24;

/// Maximum Krylov basis size per Lanczos cycle.
const LANCZOS_MAX_KRYLOV: usize = 28;

/// Relative residual tolerance triggering a single Lanczos restart when not yet converged.
const LANCZOS_RESTART_TOL: f64 = 1e-9;

/// Single-site Matrix Product Operator (MPO) rank-4 tensor $W^{[i]}_{w_L, s_{\text{bra}}, s_{\text{ket}}, w_R}$.
///
/// Stored flat in row-major order indexed as `(((left * d + bra) * d + ket) * right_dim + right)`.
#[derive(Debug, Clone)]
pub struct MpoSite {
    left_dim: usize,
    right_dim: usize,
    physical_dim: usize,
    data: Vec<Complex>,
}

/// Nonzero entry cache for sparse MPO contractions.
#[derive(Debug, Clone, Copy)]
struct MpoNonzero {
    left: usize,
    bra: usize,
    ket: usize,
    right: usize,
    val: Complex,
}

/// 1D Matrix Product Operator (MPO) representing a many-body Hamiltonian on $N$ sites of
/// local Hilbert-space dimension $d \ge 2$.
#[derive(Debug, Clone)]
pub struct Mpo {
    name: String,
    physical_dim: usize,
    sites: Vec<MpoSite>,
}

/// Single-site rank-3 tensor $M^{[i]}_{\alpha_L, s, \alpha_R}$ in a general-$d$ Matrix Product State.
#[derive(Debug, Clone)]
struct ManyBodySite {
    left_dim: usize,
    physical_dim: usize,
    right_dim: usize,
    data: Vec<Complex>,
}

/// General local-dimension ($d \ge 2$) finite-chain Matrix Product State in mixed-canonical form.
#[derive(Debug, Clone)]
pub struct ManyBodyMps {
    physical_dim: usize,
    sites: Vec<ManyBodySite>,
    center: usize,
}

/// Cached left or right environment tensor of shape `(bra_bond, mpo_bond, ket_bond)`.
#[derive(Debug, Clone)]
struct EnvTensor {
    mpo_dim: usize,
    ket_dim: usize,
    data: Vec<Complex>,
}

/// Structured convergence and entanglement report returned by two-site variational DMRG.
#[derive(Debug, Clone)]
pub struct DmrgReport {
    model: String,
    num_sites: usize,
    local_dim: usize,
    mpo_bond_dim: usize,
    max_bond: usize,
    num_sweeps: usize,
    ground_energy: f64,
    energy_per_site: f64,
    sweep_energies: Vec<f64>,
    max_entanglement_entropy: f64,
    mid_cut_schmidt_values: Vec<f64>,
    max_truncation_error: f64,
    is_entanglement_spectrum_degenerate: bool,
}

impl MpoSite {
    /// Creates an all-zero `MpoSite` of shape `(left_dim, physical_dim, physical_dim, right_dim)`.
    ///
    /// @param left_dim Left MPO bond dimension $D_{W,L}$.
    /// @param right_dim Right MPO bond dimension $D_{W,R}$.
    /// @param physical_dim Local Hilbert-space dimension $d$.
    /// @return Zero-initialized `MpoSite`.
    pub fn zeros(left_dim: usize, right_dim: usize, physical_dim: usize) -> Self {
        Self {
            left_dim,
            right_dim,
            physical_dim,
            data: vec![Complex::ZERO; left_dim * physical_dim * physical_dim * right_dim],
        }
    }

    /// Returns the left MPO bond dimension.
    ///
    /// @return Left bond dimension.
    pub fn get_left_dim(&self) -> usize {
        self.left_dim
    }

    /// Returns the right MPO bond dimension.
    ///
    /// @return Right bond dimension.
    pub fn get_right_dim(&self) -> usize {
        self.right_dim
    }

    /// Returns the local physical dimension $d$.
    ///
    /// @return Physical dimension $d$.
    pub fn get_physical_dim(&self) -> usize {
        self.physical_dim
    }

    /// Returns the raw flat tensor data slice.
    ///
    /// @return Slice of `Complex` entries.
    pub fn get_data(&self) -> &[Complex] {
        &self.data
    }

    /// Returns the entry $W_{l, \text{bra}, \text{ket}, r}$.
    ///
    /// @param left Left MPO bond index.
    /// @param bra Physical bra index.
    /// @param ket Physical ket index.
    /// @param right Right MPO bond index.
    /// @return Complex tensor entry.
    #[inline]
    pub fn get(&self, left: usize, bra: usize, ket: usize, right: usize) -> Complex {
        self.data[(((left * self.physical_dim + bra) * self.physical_dim + ket) * self.right_dim)
            + right]
    }

    /// Sets the entry $W_{l, \text{bra}, \text{ket}, r}$.
    ///
    /// Side effect: mutates `self.data` in-place.
    ///
    /// @param left Left MPO bond index.
    /// @param bra Physical bra index.
    /// @param ket Physical ket index.
    /// @param right Right MPO bond index.
    /// @param value Complex value to store.
    #[inline]
    pub fn set(&mut self, left: usize, bra: usize, ket: usize, right: usize, value: Complex) {
        let idx = (((left * self.physical_dim + bra) * self.physical_dim + ket) * self.right_dim)
            + right;
        self.data[idx] = value;
    }

    /// Copies a $d \times d$ local operator matrix into MPO block `(left, right)`.
    ///
    /// Side effect: writes all $d^2$ matrix elements into `self.data`.
    ///
    /// @param left Left MPO bond index.
    /// @param right Right MPO bond index.
    /// @param op Local $d \times d$ operator `Matrix`.
    pub fn set_operator_block(&mut self, left: usize, right: usize, op: &Matrix) {
        debug_assert_eq!(op.get_rows(), self.physical_dim);
        debug_assert_eq!(op.get_cols(), self.physical_dim);
        for bra in 0..self.physical_dim {
            for ket in 0..self.physical_dim {
                self.set(left, bra, ket, right, op.get(bra, ket));
            }
        }
    }

    /// Extracts all strictly nonzero entries for sparse contraction loops.
    ///
    /// @return Vector of `MpoNonzero` tuples.
    fn collect_nonzeros(&self) -> Vec<MpoNonzero> {
        let mut out = Vec::new();
        for l in 0..self.left_dim {
            for bra in 0..self.physical_dim {
                for ket in 0..self.physical_dim {
                    for r in 0..self.right_dim {
                        let val = self.get(l, bra, ket, r);
                        if val.norm_sq() > 1e-30 {
                            out.push(MpoNonzero {
                                left: l,
                                bra,
                                ket,
                                right: r,
                                val,
                            });
                        }
                    }
                }
            }
        }
        out
    }
}

impl Mpo {
    /// Constructs the 1D Transverse-Field Ising Model (TFIM) MPO ($d = 2, D_W = 3$):
    /// $H = -J \sum_{i=0}^{N-2} Z_i Z_{i+1} - h \sum_{i=0}^{N-1} X_i$.
    ///
    /// @param num_sites Number of chain sites $N \ge 2$.
    /// @param j Ising coupling $J$.
    /// @param h_field Transverse magnetic field $h$.
    /// @return `Ok(Mpo)` or `Err(String)` if `num_sites < 2`.
    pub fn transverse_field_ising(
        num_sites: usize,
        j: f64,
        h_field: f64,
    ) -> Result<Self, String> {
        if num_sites < 2 {
            return Err(format!(
                "transverse_field_ising requires num_sites >= 2, got {}",
                num_sites
            ));
        }
        let eye = Matrix::identity(2);
        let pauli_x = pauli_x_matrix();
        let pauli_z = pauli_z_matrix();
        let neg_hx = pauli_x.scale(Complex::new(-h_field, 0.0));
        let neg_jz = pauli_z.scale(Complex::new(-j, 0.0));

        let mut sites = Vec::with_capacity(num_sites);
        for site in 0..num_sites {
            if site == 0 {
                let mut w = MpoSite::zeros(1, 3, 2);
                w.set_operator_block(0, 0, &neg_hx);
                w.set_operator_block(0, 1, &neg_jz);
                w.set_operator_block(0, 2, &eye);
                sites.push(w);
            } else if site + 1 == num_sites {
                let mut w = MpoSite::zeros(3, 1, 2);
                w.set_operator_block(0, 0, &eye);
                w.set_operator_block(1, 0, &pauli_z);
                w.set_operator_block(2, 0, &neg_hx);
                sites.push(w);
            } else {
                let mut w = MpoSite::zeros(3, 3, 2);
                w.set_operator_block(0, 0, &eye);
                w.set_operator_block(1, 0, &pauli_z);
                w.set_operator_block(2, 0, &neg_hx);
                w.set_operator_block(2, 1, &neg_jz);
                w.set_operator_block(2, 2, &eye);
                sites.push(w);
            }
        }

        Ok(Self {
            name: "tfim".to_string(),
            physical_dim: 2,
            sites,
        })
    }

    /// Constructs the 1D spin-$\frac{1}{2}$ Heisenberg XXZ MPO ($d = 2, D_W = 5$):
    /// $H = \sum_{i=0}^{N-2} \left[ J_{xy}(S^x_i S^x_{i+1} + S^y_i S^y_{i+1}) + J_z S^z_i S^z_{i+1} \right]$.
    ///
    /// Uses real raising/lowering operators $S^+, S^-, S^z$ so all MPO entries are purely real.
    ///
    /// @param num_sites Number of chain sites $N \ge 2$.
    /// @param jxy Planar exchange coupling $J_{xy}$.
    /// @param jz Axial Ising coupling $J_z$.
    /// @return `Ok(Mpo)` or `Err(String)` if `num_sites < 2`.
    pub fn heisenberg_xxz(num_sites: usize, jxy: f64, jz: f64) -> Result<Self, String> {
        if num_sites < 2 {
            return Err(format!(
                "heisenberg_xxz requires num_sites >= 2, got {}",
                num_sites
            ));
        }
        let eye = Matrix::identity(2);
        let mut s_plus = Matrix::zeros(2, 2);
        s_plus.set(0, 1, Complex::ONE);
        let mut s_minus = Matrix::zeros(2, 2);
        s_minus.set(1, 0, Complex::ONE);
        let s_z = pauli_z_matrix().scale(Complex::new(0.5, 0.0));

        let half_jxy_sm = s_minus.scale(Complex::new(0.5 * jxy, 0.0));
        let half_jxy_sp = s_plus.scale(Complex::new(0.5 * jxy, 0.0));
        let jz_sz = s_z.scale(Complex::new(jz, 0.0));

        let mut sites = Vec::with_capacity(num_sites);
        for site in 0..num_sites {
            if site == 0 {
                let mut w = MpoSite::zeros(1, 5, 2);
                w.set_operator_block(0, 1, &half_jxy_sm);
                w.set_operator_block(0, 2, &half_jxy_sp);
                w.set_operator_block(0, 3, &jz_sz);
                w.set_operator_block(0, 4, &eye);
                sites.push(w);
            } else if site + 1 == num_sites {
                let mut w = MpoSite::zeros(5, 1, 2);
                w.set_operator_block(0, 0, &eye);
                w.set_operator_block(1, 0, &s_plus);
                w.set_operator_block(2, 0, &s_minus);
                w.set_operator_block(3, 0, &s_z);
                sites.push(w);
            } else {
                let mut w = MpoSite::zeros(5, 5, 2);
                w.set_operator_block(0, 0, &eye);
                w.set_operator_block(1, 0, &s_plus);
                w.set_operator_block(2, 0, &s_minus);
                w.set_operator_block(3, 0, &s_z);
                w.set_operator_block(4, 1, &half_jxy_sm);
                w.set_operator_block(4, 2, &half_jxy_sp);
                w.set_operator_block(4, 3, &jz_sz);
                w.set_operator_block(4, 4, &eye);
                sites.push(w);
            }
        }

        Ok(Self {
            name: "heisenberg".to_string(),
            physical_dim: 2,
            sites,
        })
    }

    /// Constructs the exact spin-1 AKLT parent Hamiltonian MPO ($d = 3$):
    /// $H = \sum_{i=0}^{N-2} P^{(2)}_{i, i+1}$.
    ///
    /// Decomposes the exact $9 \times 9$ spin-2 projector $P^{(2)}$ via reshuffled thin SVD into
    /// $P^{(2)} = \sum_{k=0}^{r-1} L_k \otimes R_k$ (exact to $< 10^{-14}$), assembling a
    /// bond-dimension $D_W = 2 + r$ MPO with zero hand-derived algebra errors.
    ///
    /// @param num_sites Number of spin-1 chain sites $N \ge 2$.
    /// @return `Ok(Mpo)` or `Err(String)` if `num_sites < 2`.
    pub fn aklt_chain(num_sites: usize) -> Result<Self, String> {
        let p2 = aklt_spin2_projector();
        Self::from_nearest_neighbor_term("aklt", num_sites, 3, &p2)
    }

    /// Constructs an exact nearest-neighbor MPO $H = \sum_{i=0}^{N-2} h_{i, i+1}$ for any
    /// $d^2 \times d^2$ two-site interaction `two_site_op` via reshuffled thin SVD.
    ///
    /// @param name Model label.
    /// @param num_sites Number of chain sites $N \ge 2$.
    /// @param physical_dim Local Hilbert-space dimension $d \ge 2$.
    /// @param two_site_op $d^2 \times d^2$ two-site interaction matrix in `(site_i, site_{i+1})` order.
    /// @return `Ok(Mpo)` or `Err(String)` on invalid dimensions.
    pub fn from_nearest_neighbor_term(
        name: impl Into<String>,
        num_sites: usize,
        physical_dim: usize,
        two_site_op: &Matrix,
    ) -> Result<Self, String> {
        if num_sites < 2 {
            return Err(format!(
                "from_nearest_neighbor_term requires num_sites >= 2, got {}",
                num_sites
            ));
        }
        if physical_dim < 2 {
            return Err(format!(
                "from_nearest_neighbor_term requires physical_dim >= 2, got {}",
                physical_dim
            ));
        }
        let d2 = physical_dim * physical_dim;
        if two_site_op.get_rows() != d2 || two_site_op.get_cols() != d2 {
            return Err(format!(
                "Two-site operator must be {}x{} for d={}, got {}x{}",
                d2,
                d2,
                physical_dim,
                two_site_op.get_rows(),
                two_site_op.get_cols()
            ));
        }

        // Reshuffle h[(s1, s2), (s1', s2')] into M[(s1, s1'), (s2, s2')].
        let mut reshuffled = vec![Complex::ZERO; d2 * d2];
        for s1 in 0..physical_dim {
            for s2 in 0..physical_dim {
                let row_h = s1 * physical_dim + s2;
                for s1p in 0..physical_dim {
                    let row_m = s1 * physical_dim + s1p;
                    for s2p in 0..physical_dim {
                        let col_h = s1p * physical_dim + s2p;
                        let col_m = s2 * physical_dim + s2p;
                        reshuffled[row_m * d2 + col_m] = two_site_op.get(row_h, col_h);
                    }
                }
            }
        }

        let svd = thin_svd(&reshuffled, d2, d2)?;
        let sigmas = svd.get_singular_values();
        let lead = sigmas.first().copied().unwrap_or(0.0);
        let tol = lead * 1e-12;
        let rank = svd.get_rank();

        let mut left_ops = Vec::new();
        let mut right_ops = Vec::new();
        for (k, &sigma) in sigmas.iter().enumerate() {
            if sigma <= tol || sigma <= 1e-15 {
                break;
            }
            let root = sigma.sqrt();
            let mut l_op = Matrix::zeros(physical_dim, physical_dim);
            let mut r_op = Matrix::zeros(physical_dim, physical_dim);
            for a in 0..physical_dim {
                for b in 0..physical_dim {
                    let idx = a * physical_dim + b;
                    l_op.set(a, b, svd.get_u()[idx * rank + k].scale(root));
                    r_op.set(a, b, svd.get_vt()[k * d2 + idx].scale(root));
                }
            }
            left_ops.push(l_op);
            right_ops.push(r_op);
        }

        let r = left_ops.len();
        let bond_w = r + 2;
        let eye = Matrix::identity(physical_dim);
        let mut sites = Vec::with_capacity(num_sites);

        for site in 0..num_sites {
            if site == 0 {
                let mut w = MpoSite::zeros(1, bond_w, physical_dim);
                for (k, l_op) in left_ops.iter().enumerate() {
                    w.set_operator_block(0, 1 + k, l_op);
                }
                w.set_operator_block(0, bond_w - 1, &eye);
                sites.push(w);
            } else if site + 1 == num_sites {
                let mut w = MpoSite::zeros(bond_w, 1, physical_dim);
                w.set_operator_block(0, 0, &eye);
                for (k, r_op) in right_ops.iter().enumerate() {
                    w.set_operator_block(1 + k, 0, r_op);
                }
                sites.push(w);
            } else {
                let mut w = MpoSite::zeros(bond_w, bond_w, physical_dim);
                w.set_operator_block(0, 0, &eye);
                for (k, r_op) in right_ops.iter().enumerate() {
                    w.set_operator_block(1 + k, 0, r_op);
                }
                for (k, l_op) in left_ops.iter().enumerate() {
                    w.set_operator_block(bond_w - 1, 1 + k, l_op);
                }
                w.set_operator_block(bond_w - 1, bond_w - 1, &eye);
                sites.push(w);
            }
        }

        Ok(Self {
            name: name.into(),
            physical_dim,
            sites,
        })
    }

    /// Returns the model label.
    ///
    /// @return Name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the number of chain sites $N$.
    ///
    /// @return Site count $N$.
    pub fn get_num_sites(&self) -> usize {
        self.sites.len()
    }

    /// Returns the local physical Hilbert-space dimension $d$.
    ///
    /// @return Local dimension $d$.
    pub fn get_physical_dim(&self) -> usize {
        self.physical_dim
    }

    /// Returns the maximum internal MPO bond dimension $D_W$.
    ///
    /// @return Peak MPO bond dimension.
    pub fn get_max_bond_dim(&self) -> usize {
        self.sites
            .iter()
            .map(|s| s.left_dim.max(s.right_dim))
            .max()
            .unwrap_or(1)
    }

    /// Returns immutable access to the site MPO tensors.
    ///
    /// @return Slice of `MpoSite`.
    pub fn get_sites(&self) -> &[MpoSite] {
        &self.sites
    }

    /// Contracts this MPO into its exact dense $d^N \times d^N$ Hamiltonian `Matrix` for ED verification.
    ///
    /// Guarded by $d^N \le \text{MAX\_CHAIN\_EXACT\_DIM}$ (256).
    ///
    /// @return `Ok(Matrix)` of shape $d^N \times d^N$ or `Err(String)` if $d^N > 256$.
    pub fn to_dense_matrix(&self) -> Result<Matrix, String> {
        let n = self.sites.len();
        let d = self.physical_dim;
        let total_dim = d
            .checked_pow(n as u32)
            .ok_or_else(|| "MPO dense Hilbert dimension overflow".to_string())?;
        if total_dim > MAX_CHAIN_EXACT_DIM {
            return Err(format!(
                "MPO dense expansion {}^{} = {} exceeds cap {}",
                d, n, total_dim, MAX_CHAIN_EXACT_DIM
            ));
        }

        // Maintain running tensor of shape (cur_dim, cur_dim, right_bond).
        let mut cur_dim = 1usize;
        let mut cur_bond = 1usize;
        let mut cur_data = vec![Complex::ONE];

        for site in &self.sites {
            let next_dim = cur_dim * d;
            let next_bond = site.right_dim;
            let nonzeros = site.collect_nonzeros();
            let mut next_data = vec![Complex::ZERO; next_dim * next_dim * next_bond];

            for bra_prefix in 0..cur_dim {
                for ket_prefix in 0..cur_dim {
                    let base = (bra_prefix * cur_dim + ket_prefix) * cur_bond;
                    for nz in &nonzeros {
                        let prev = cur_data[base + nz.left];
                        if prev.norm_sq() == 0.0 {
                            continue;
                        }
                        let bra_new = bra_prefix * d + nz.bra;
                        let ket_new = ket_prefix * d + nz.ket;
                        let out_idx = (bra_new * next_dim + ket_new) * next_bond + nz.right;
                        next_data[out_idx] += prev * nz.val;
                    }
                }
            }

            cur_dim = next_dim;
            cur_bond = next_bond;
            cur_data = next_data;
        }

        debug_assert_eq!(cur_bond, 1);
        Matrix::from_entries(total_dim, total_dim, cur_data)
    }
}

impl ManyBodySite {
    /// Returns entry `(left, s, right)`.
    ///
    /// @param left Left bond index.
    /// @param s Physical index.
    /// @param right Right bond index.
    /// @return Complex entry.
    #[inline]
    fn get(&self, left: usize, s: usize, right: usize) -> Complex {
        self.data[(left * self.physical_dim + s) * self.right_dim + right]
    }
}

impl ManyBodyMps {
    /// Constructs a seeded deterministic random product state MPS (initial bond dimension 1)
    /// right-canonicalized with orthogonality center at site `0`.
    ///
    /// Starting from a normalized random product state allows two-site DMRG to grow bond
    /// dimensions organically via SVD while keeping open-chain degenerate edge states minimal-rank.
    ///
    /// @param num_sites Chain length $N \ge 2$.
    /// @param physical_dim Local Hilbert-space dimension $d \ge 2$.
    /// @param seed Deterministic PRNG seed.
    /// @return Normalized right-canonical `ManyBodyMps` centered at site `0`.
    pub fn random_seeded(num_sites: usize, physical_dim: usize, seed: u64) -> Self {
        let mut rng = Sampler::from_seed(seed);
        let mut sites = Vec::with_capacity(num_sites);
        for _ in 0..num_sites {
            let mut data = Vec::with_capacity(physical_dim);
            let mut norm_sq = 0.0f64;
            for _ in 0..physical_dim {
                let re = rng.next_unit_f64() * 2.0 - 1.0;
                let im = rng.next_unit_f64() * 2.0 - 1.0;
                let z = Complex::new(re, im);
                norm_sq += z.norm_sq();
                data.push(z);
            }
            let inv = if norm_sq > 1e-30 {
                1.0 / norm_sq.sqrt()
            } else {
                1.0
            };
            for z in &mut data {
                *z = z.scale(inv);
            }
            sites.push(ManyBodySite {
                left_dim: 1,
                physical_dim,
                right_dim: 1,
                data,
            });
        }
        let mut mps = Self {
            physical_dim,
            sites,
            center: num_sites - 1,
        };
        mps.move_center_to(0);
        mps.normalize_center();
        mps
    }

    /// Returns the number of sites $N$.
    ///
    /// @return Site count $N$.
    pub fn get_num_sites(&self) -> usize {
        self.sites.len()
    }

    /// Returns the local physical Hilbert-space dimension $d$.
    ///
    /// @return Physical dimension $d$.
    pub fn get_physical_dim(&self) -> usize {
        self.physical_dim
    }

    /// Returns the maximum bond dimension across all internal bonds.
    ///
    /// @return Peak virtual bond dimension.
    pub fn get_max_bond_dim(&self) -> usize {
        self.sites
            .iter()
            .map(|s| s.left_dim.max(s.right_dim))
            .max()
            .unwrap_or(1)
    }

    /// Computes exact $\langle \psi | \psi \rangle$ by contracting the full MPS norm transfer chain.
    ///
    /// @return Non-negative squared Euclidean norm.
    pub fn norm_squared(&self) -> f64 {
        let mut env = vec![Complex::ONE];
        let mut dim = 1usize;
        for site in &self.sites {
            let next_dim = site.right_dim;
            let mut next = vec![Complex::ZERO; next_dim * next_dim];
            for a in 0..dim {
                for b in 0..dim {
                    let e = env[a * dim + b];
                    if e.norm_sq() == 0.0 {
                        continue;
                    }
                    for s in 0..self.physical_dim {
                        for ar in 0..next_dim {
                            let bra = site.get(a, s, ar).conj();
                            if bra.norm_sq() == 0.0 {
                                continue;
                            }
                            let eb = e * bra;
                            for br in 0..next_dim {
                                next[ar * next_dim + br] += eb * site.get(b, s, br);
                            }
                        }
                    }
                }
            }
            env = next;
            dim = next_dim;
        }
        env[0].get_re()
    }

    /// Computes the exact MPO expectation value $\langle \psi | H | \psi \rangle$.
    ///
    /// @param mpo Matching $N$-site, local-dimension-$d$ `Mpo`.
    /// @return `Ok(Complex)` expectation value or `Err(String)` on site/dimension mismatch.
    pub fn expectation_mpo(&self, mpo: &Mpo) -> Result<Complex, String> {
        if mpo.get_num_sites() != self.sites.len() || mpo.get_physical_dim() != self.physical_dim {
            return Err(format!(
                "MPO ({} sites, d={}) does not match MPS ({} sites, d={})",
                mpo.get_num_sites(),
                mpo.get_physical_dim(),
                self.sites.len(),
                self.physical_dim
            ));
        }
        let mut left = EnvTensor::scalar_one();
        for (site, w) in self.sites.iter().zip(mpo.get_sites().iter()) {
            let nz = w.collect_nonzeros();
            left = update_left_env(&left, site, w, &nz);
        }
        Ok(left.get(0, 0, 0))
    }

    /// Contracts this MPS into a dense $d^N$-amplitude statevector for exact-ED comparison.
    ///
    /// Guarded by $d^N \le \text{MAX\_CHAIN\_EXACT\_DIM}$ (256).
    ///
    /// @return `Ok(Vec<Complex>)` of length $d^N$ or `Err(String)` if $d^N > 256$.
    pub fn to_statevector(&self) -> Result<Vec<Complex>, String> {
        let n = self.sites.len();
        let d = self.physical_dim;
        let total = d
            .checked_pow(n as u32)
            .ok_or_else(|| "MPS statevector dimension overflow".to_string())?;
        if total > MAX_CHAIN_EXACT_DIM {
            return Err(format!(
                "MPS statevector expansion {}^{} = {} exceeds cap {}",
                d, n, total, MAX_CHAIN_EXACT_DIM
            ));
        }
        let mut cur_dim = 1usize;
        let mut cur_bond = 1usize;
        let mut cur = vec![Complex::ONE];

        for site in &self.sites {
            let next_dim = cur_dim * d;
            let next_bond = site.right_dim;
            let mut next = vec![Complex::ZERO; next_dim * next_bond];
            for prefix in 0..cur_dim {
                for l in 0..cur_bond {
                    let amp = cur[prefix * cur_bond + l];
                    if amp.norm_sq() == 0.0 {
                        continue;
                    }
                    for s in 0..d {
                        let out_base = (prefix * d + s) * next_bond;
                        for r in 0..next_bond {
                            next[out_base + r] += amp * site.get(l, s, r);
                        }
                    }
                }
            }
            cur_dim = next_dim;
            cur_bond = next_bond;
            cur = next;
        }
        Ok(cur)
    }

    /// Moves the mixed-canonical orthogonality center to `target` via thin Householder QR/LQ sweeps.
    ///
    /// Side effect: updates site tensors and `self.center` in-place without changing the physical state.
    ///
    /// @param target Desired orthogonality center index in `0..N`.
    fn move_center_to(&mut self, target: usize) {
        while self.center < target {
            self.left_orthogonalize_step(self.center);
            self.center += 1;
        }
        while self.center > target {
            self.right_orthogonalize_step(self.center);
            self.center -= 1;
        }
    }

    /// Left-orthogonalizes `self.sites[i]` via thin Householder QR and absorbs $R$ into `self.sites[i + 1]`.
    ///
    /// @param i Site index in `0..N-1`.
    fn left_orthogonalize_step(&mut self, i: usize) {
        let l_dim = self.sites[i].left_dim;
        let d = self.physical_dim;
        let r_dim = self.sites[i].right_dim;
        let rows = l_dim * d;
        let cols = r_dim;

        let (q, r_mat, rank) = thin_householder_qr(&self.sites[i].data, rows, cols);
        self.sites[i] = ManyBodySite {
            left_dim: l_dim,
            physical_dim: d,
            right_dim: rank,
            data: q,
        };

        // Absorb R (rank x r_dim) into sites[i + 1] (r_dim x (d * next_r)).
        let next_r = self.sites[i + 1].right_dim;
        let next_cols = d * next_r;
        let mut next_data = vec![Complex::ZERO; rank * next_cols];
        for a in 0..rank {
            for b in 0..r_dim {
                let r_ab = r_mat[a * r_dim + b];
                if r_ab.norm_sq() == 0.0 {
                    continue;
                }
                let src_off = b * next_cols;
                let dst_off = a * next_cols;
                for c in 0..next_cols {
                    next_data[dst_off + c] += r_ab * self.sites[i + 1].data[src_off + c];
                }
            }
        }
        self.sites[i + 1] = ManyBodySite {
            left_dim: rank,
            physical_dim: d,
            right_dim: next_r,
            data: next_data,
        };
    }

    /// Right-orthogonalizes `self.sites[i]` via thin Householder LQ (QR on $M^\dagger$) and absorbs $L$ into `self.sites[i - 1]`.
    ///
    /// @param i Site index in `1..N`.
    fn right_orthogonalize_step(&mut self, i: usize) {
        let l_dim = self.sites[i].left_dim;
        let d = self.physical_dim;
        let r_dim = self.sites[i].right_dim;
        let rows = l_dim;
        let cols = d * r_dim;

        // Form M^dagger (cols x rows).
        let mut adj = vec![Complex::ZERO; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                adj[c * rows + r] = self.sites[i].data[r * cols + c].conj();
            }
        }
        let (q_adj, r_adj, rank) = thin_householder_qr(&adj, cols, rows);

        // Right-isometric Q = Q_adj^dagger (rank x cols).
        let mut q_right = vec![Complex::ZERO; rank * cols];
        for k in 0..rank {
            for c in 0..cols {
                q_right[k * cols + c] = q_adj[c * rank + k].conj();
            }
        }
        self.sites[i] = ManyBodySite {
            left_dim: rank,
            physical_dim: d,
            right_dim: r_dim,
            data: q_right,
        };

        // L = R_adj^dagger (rows x rank), absorb into sites[i - 1] ((prev_l * d) x rows).
        let prev_l = self.sites[i - 1].left_dim;
        let prev_rows = prev_l * d;
        let mut prev_data = vec![Complex::ZERO; prev_rows * rank];
        for pr in 0..prev_rows {
            let src_off = pr * rows;
            let dst_off = pr * rank;
            for b in 0..rows {
                let m_pb = self.sites[i - 1].data[src_off + b];
                if m_pb.norm_sq() == 0.0 {
                    continue;
                }
                for k in 0..rank {
                    let l_bk = r_adj[k * rows + b].conj();
                    prev_data[dst_off + k] += m_pb * l_bk;
                }
            }
        }
        self.sites[i - 1] = ManyBodySite {
            left_dim: prev_l,
            physical_dim: d,
            right_dim: rank,
            data: prev_data,
        };
    }

    /// Normalizes the orthogonality-center site tensor to unit Euclidean norm.
    ///
    /// Side effect: rescales `self.sites[self.center].data` in-place.
    fn normalize_center(&mut self) {
        let norm = self.sites[self.center]
            .data
            .iter()
            .map(|z| z.norm_sq())
            .sum::<f64>()
            .sqrt();
        if norm > 1e-30 {
            let inv = 1.0 / norm;
            for z in &mut self.sites[self.center].data {
                *z = z.scale(inv);
            }
        }
    }
}

impl EnvTensor {
    /// Creates the scalar `(1, 1, 1)` boundary environment with single entry `1.0`.
    ///
    /// @return Unit boundary `EnvTensor`.
    fn scalar_one() -> Self {
        Self {
            mpo_dim: 1,
            ket_dim: 1,
            data: vec![Complex::ONE],
        }
    }

    /// Creates an all-zero environment tensor of shape `(bra_dim, mpo_dim, ket_dim)`.
    ///
    /// @param bra_dim Bra MPS bond dimension.
    /// @param mpo_dim MPO bond dimension.
    /// @param ket_dim Ket MPS bond dimension.
    /// @return Zero `EnvTensor`.
    fn zeros(bra_dim: usize, mpo_dim: usize, ket_dim: usize) -> Self {
        Self {
            mpo_dim,
            ket_dim,
            data: vec![Complex::ZERO; bra_dim * mpo_dim * ket_dim],
        }
    }

    /// Returns entry `(bra, w, ket)`.
    ///
    /// @param bra Bra bond index.
    /// @param w MPO bond index.
    /// @param ket Ket bond index.
    /// @return Complex entry.
    #[inline]
    fn get(&self, bra: usize, w: usize, ket: usize) -> Complex {
        self.data[(bra * self.mpo_dim + w) * self.ket_dim + ket]
    }
}

impl DmrgReport {
    /// Returns the Hamiltonian model label.
    ///
    /// @return Model name slice.
    pub fn get_model(&self) -> &str {
        &self.model
    }

    /// Returns the number of chain sites $N$.
    ///
    /// @return Chain site count $N$.
    pub fn get_num_sites(&self) -> usize {
        self.num_sites
    }

    /// Returns the local physical Hilbert-space dimension $d$.
    ///
    /// @return Physical dimension $d$.
    pub fn get_local_dim(&self) -> usize {
        self.local_dim
    }

    /// Returns the maximum MPO bond dimension $D_W$.
    ///
    /// @return MPO bond dimension.
    pub fn get_mpo_bond_dim(&self) -> usize {
        self.mpo_bond_dim
    }

    /// Returns the configured maximum MPS bond dimension $\chi_{\max}$.
    ///
    /// @return Maximum bond dimension.
    pub fn get_max_bond(&self) -> usize {
        self.max_bond
    }

    /// Returns the number of full left-right-left DMRG sweeps executed.
    ///
    /// @return Sweep count.
    pub fn get_num_sweeps(&self) -> usize {
        self.num_sweeps
    }

    /// Returns the final variational ground-state energy $E_0$.
    ///
    /// @return Ground energy $E_0$.
    pub fn get_ground_energy(&self) -> f64 {
        self.ground_energy
    }

    /// Returns the ground-state energy per site $E_0 / N$.
    ///
    /// @return Energy density $E_0 / N$.
    pub fn get_energy_per_site(&self) -> f64 {
        self.energy_per_site
    }

    /// Returns the variational energy recorded at the end of each full sweep.
    ///
    /// @return Slice of per-sweep ground energies.
    pub fn get_sweep_energies(&self) -> &[f64] {
        &self.sweep_energies
    }

    /// Returns the maximum bipartite entanglement entropy (in nats) across all chain cuts on the final sweep.
    ///
    /// @return Maximum entropy $S_{\max}$ in nats.
    pub fn get_max_entanglement_entropy(&self) -> f64 {
        self.max_entanglement_entropy
    }

    /// Returns the descending Schmidt singular values across the middle chain cut $(N/2 - 1, N/2)$.
    ///
    /// @return Slice of mid-cut Schmidt values.
    pub fn get_mid_cut_schmidt_values(&self) -> &[f64] {
        &self.mid_cut_schmidt_values
    }

    /// Returns the maximum SVD discarded weight $\epsilon_t^2$ observed on the final sweep.
    ///
    /// @return Peak truncation error in `[0.0, 1.0]`.
    pub fn get_max_truncation_error(&self) -> f64 {
        self.max_truncation_error
    }

    /// Returns `true` if the mid-cut entanglement spectrum exhibits even-multiplicity SPT degeneracy.
    ///
    /// @return Entanglement-spectrum degeneracy flag.
    pub fn is_entanglement_spectrum_degenerate(&self) -> bool {
        self.is_entanglement_spectrum_degenerate
    }

    /// Serializes this DMRG report into a compact JSON object string.
    ///
    /// @return Valid UTF-8 JSON string.
    pub fn to_json(&self) -> String {
        let sweeps: Vec<String> = self
            .sweep_energies
            .iter()
            .map(|&e| format!("{:.12}", e))
            .collect();
        let schmidt: Vec<String> = self
            .mid_cut_schmidt_values
            .iter()
            .map(|&s| format!("{:.10}", s))
            .collect();
        format!(
            "{{\"model\":\"{}\",\"numSites\":{},\"localDim\":{},\"mpoBondDim\":{},\"maxBond\":{},\"numSweeps\":{},\"groundEnergy\":{:.12},\"energyPerSite\":{:.12},\"sweepEnergies\":[{}],\"maxEntanglementEntropy\":{:.10},\"midCutSchmidtValues\":[{}],\"maxTruncationError\":{:.10e},\"isEntanglementSpectrumDegenerate\":{}}}",
            self.model.replace('\\', "\\\\").replace('"', "\\\""),
            self.num_sites,
            self.local_dim,
            self.mpo_bond_dim,
            self.max_bond,
            self.num_sweeps,
            self.ground_energy,
            self.energy_per_site,
            sweeps.join(","),
            self.max_entanglement_entropy,
            schmidt.join(","),
            self.max_truncation_error,
            self.is_entanglement_spectrum_degenerate
        )
    }
}

/// Runs two-site variational DMRG on an arbitrary local-dimension `Mpo` and returns the
/// convergence and entanglement `DmrgReport`.
///
/// @param mpo Target Hamiltonian `Mpo` ($N \ge 2$, local dimension $d \ge 2$).
/// @param max_bond Maximum MPS bond dimension $\chi_{\max} \ge 1$.
/// @param num_sweeps Number of full left-to-right + right-to-left sweeps ($\ge 1$).
/// @param svd_cutoff Singular value truncation threshold $\epsilon_{\text{cutoff}} \ge 0$.
/// @param seed Deterministic PRNG seed for initial state generation.
/// @return `Ok(DmrgReport)` or `Err(String)` on invalid configuration.
pub fn run_two_site_dmrg(
    mpo: &Mpo,
    max_bond: usize,
    num_sweeps: usize,
    svd_cutoff: f64,
    seed: u64,
) -> Result<DmrgReport, String> {
    let (_, report) = solve_two_site_dmrg(mpo, max_bond, num_sweeps, svd_cutoff, seed)?;
    Ok(report)
}

/// Runs two-site variational DMRG and returns both the optimized mixed-canonical `ManyBodyMps`
/// ground state and its structured `DmrgReport`.
///
/// @param mpo Target Hamiltonian `Mpo` ($N \ge 2$, local dimension $d \ge 2$).
/// @param max_bond Maximum MPS bond dimension $\chi_{\max} \ge 1$.
/// @param num_sweeps Number of full sweeps ($\ge 1$).
/// @param svd_cutoff Singular value truncation threshold $\epsilon_{\text{cutoff}} \ge 0$.
/// @param seed Deterministic PRNG seed for initial state generation.
/// @return `Ok((ManyBodyMps, DmrgReport))` or `Err(String)` on invalid configuration.
pub fn solve_two_site_dmrg(
    mpo: &Mpo,
    max_bond: usize,
    num_sweeps: usize,
    svd_cutoff: f64,
    seed: u64,
) -> Result<(ManyBodyMps, DmrgReport), String> {
    let n = mpo.get_num_sites();
    let d = mpo.get_physical_dim();
    if n < 2 {
        return Err(format!(
            "Two-site DMRG requires at least 2 sites, got {}",
            n
        ));
    }
    if max_bond == 0 {
        return Err("Two-site DMRG requires max_bond >= 1".to_string());
    }
    if num_sweeps == 0 {
        return Err("Two-site DMRG requires num_sweeps >= 1".to_string());
    }
    if !svd_cutoff.is_finite() || svd_cutoff < 0.0 {
        return Err(format!(
            "Two-site DMRG requires finite svd_cutoff >= 0, got {}",
            svd_cutoff
        ));
    }

    let mpo_sites = mpo.get_sites();
    let mpo_nonzeros: Vec<Vec<MpoNonzero>> = mpo_sites
        .iter()
        .map(MpoSite::collect_nonzeros)
        .collect();

    let mut mps = ManyBodyMps::random_seeded(n, d, seed);
    let mid_bond = (n / 2).saturating_sub(1);

    // Precompute left boundary L[0] = 1 and all right environments R[n-1]..R[0].
    let mut left_envs: Vec<EnvTensor> = vec![EnvTensor::scalar_one(); n];
    let mut right_envs: Vec<EnvTensor> = vec![EnvTensor::scalar_one(); n];
    for i in (1..n).rev() {
        right_envs[i - 1] = update_right_env(
            &right_envs[i],
            &mps.sites[i],
            &mpo_sites[i],
            &mpo_nonzeros[i],
        );
    }

    let mut sweep_energies = Vec::with_capacity(num_sweeps);
    let mut final_max_entropy = 0.0f64;
    let mut final_max_trunc = 0.0f64;
    let mut mid_cut_schmidt = Vec::new();
    let mut last_energy = 0.0f64;

    for sweep in 0..num_sweeps {
        let mut sweep_max_entropy = 0.0f64;
        let mut sweep_max_trunc = 0.0f64;

        // Left-to-right half-sweep across bonds (0,1) .. (n-2, n-1).
        for i in 0..(n - 1) {
            let chi_l = mps.sites[i].left_dim;
            let chi_r = mps.sites[i + 1].right_dim;
            let theta_init = contract_two_sites(&mps.sites[i], &mps.sites[i + 1]);

            let (energy, theta_opt) = solve_two_site_ground_state(
                &left_envs[i],
                &mpo_sites[i],
                &mpo_nonzeros[i],
                &mpo_sites[i + 1],
                &mpo_nonzeros[i + 1],
                &right_envs[i + 1],
                &theta_init,
                chi_l,
                d,
                chi_r,
            )?;
            last_energy = energy;

            let rows = chi_l * d;
            let cols = d * chi_r;
            let svd = thin_svd(&theta_opt, rows, cols)?;
            let trunc = svd.truncate(max_bond, svd_cutoff, true);
            let kept = trunc.get_kept_rank();
            let schmidt = trunc.get_singular_values();

            let entropy = schmidt_entropy_nats(schmidt);
            if entropy > sweep_max_entropy {
                sweep_max_entropy = entropy;
            }
            if trunc.get_discarded_weight() > sweep_max_trunc {
                sweep_max_trunc = trunc.get_discarded_weight();
            }
            if i == mid_bond {
                mid_cut_schmidt = schmidt.to_vec();
            }

            // Left site = U (left-isometric), right site = Sigma * V^dagger (orthogonality center).
            mps.sites[i] = ManyBodySite {
                left_dim: chi_l,
                physical_dim: d,
                right_dim: kept,
                data: trunc.get_u().to_vec(),
            };
            let mut right_data = vec![Complex::ZERO; kept * cols];
            for k in 0..kept {
                let s = schmidt[k];
                let off = k * cols;
                for c in 0..cols {
                    right_data[off + c] = trunc.get_vt()[off + c].scale(s);
                }
            }
            mps.sites[i + 1] = ManyBodySite {
                left_dim: kept,
                physical_dim: d,
                right_dim: chi_r,
                data: right_data,
            };
            mps.center = i + 1;

            left_envs[i + 1] = update_left_env(
                &left_envs[i],
                &mps.sites[i],
                &mpo_sites[i],
                &mpo_nonzeros[i],
            );
        }

        // Right-to-left half-sweep across bonds (n-2, n-1) .. (0, 1).
        for i in (0..(n - 1)).rev() {
            let chi_l = mps.sites[i].left_dim;
            let chi_r = mps.sites[i + 1].right_dim;
            let theta_init = contract_two_sites(&mps.sites[i], &mps.sites[i + 1]);

            let (energy, theta_opt) = solve_two_site_ground_state(
                &left_envs[i],
                &mpo_sites[i],
                &mpo_nonzeros[i],
                &mpo_sites[i + 1],
                &mpo_nonzeros[i + 1],
                &right_envs[i + 1],
                &theta_init,
                chi_l,
                d,
                chi_r,
            )?;
            last_energy = energy;

            let rows = chi_l * d;
            let cols = d * chi_r;
            let svd = thin_svd(&theta_opt, rows, cols)?;
            let trunc = svd.truncate(max_bond, svd_cutoff, true);
            let kept = trunc.get_kept_rank();
            let schmidt = trunc.get_singular_values();

            let entropy = schmidt_entropy_nats(schmidt);
            if entropy > sweep_max_entropy {
                sweep_max_entropy = entropy;
            }
            if trunc.get_discarded_weight() > sweep_max_trunc {
                sweep_max_trunc = trunc.get_discarded_weight();
            }
            if i == mid_bond {
                mid_cut_schmidt = schmidt.to_vec();
            }

            // Left site = U * Sigma (orthogonality center), right site = V^dagger (right-isometric).
            let mut left_data = vec![Complex::ZERO; rows * kept];
            for r in 0..rows {
                let off = r * kept;
                for k in 0..kept {
                    left_data[off + k] = trunc.get_u()[off + k].scale(schmidt[k]);
                }
            }
            mps.sites[i] = ManyBodySite {
                left_dim: chi_l,
                physical_dim: d,
                right_dim: kept,
                data: left_data,
            };
            mps.sites[i + 1] = ManyBodySite {
                left_dim: kept,
                physical_dim: d,
                right_dim: chi_r,
                data: trunc.get_vt().to_vec(),
            };
            mps.center = i;

            right_envs[i] = update_right_env(
                &right_envs[i + 1],
                &mps.sites[i + 1],
                &mpo_sites[i + 1],
                &mpo_nonzeros[i + 1],
            );
        }

        sweep_energies.push(last_energy);
        if sweep + 1 == num_sweeps {
            final_max_entropy = sweep_max_entropy;
            final_max_trunc = sweep_max_trunc;
        }
    }

    // Use exact variational expectation <psi|H|psi> for final reported ground energy.
    let ground_energy = mps.expectation_mpo(mpo)?.get_re();
    let is_degenerate = is_entanglement_spectrum_degenerate(&mid_cut_schmidt, 0.08);

    let report = DmrgReport {
        model: mpo.get_name().to_string(),
        num_sites: n,
        local_dim: d,
        mpo_bond_dim: mpo.get_max_bond_dim(),
        max_bond,
        num_sweeps,
        ground_energy,
        energy_per_site: ground_energy / (n as f64),
        sweep_energies,
        max_entanglement_entropy: final_max_entropy,
        mid_cut_schmidt_values: mid_cut_schmidt,
        max_truncation_error: final_max_trunc,
        is_entanglement_spectrum_degenerate: is_degenerate,
    };

    Ok((mps, report))
}

/// Contracts two adjacent MPS sites into a flat two-site tensor $\Theta$ of shape `(\chi_L, d, d, \chi_R)`.
///
/// @param left Left site tensor of shape `(\chi_L, d, \chi_M)`.
/// @param right Right site tensor of shape `(\chi_M, d, \chi_R)`.
/// @return Flat `Vec<Complex>` of length `\chi_L * d * d * \chi_R`.
fn contract_two_sites(left: &ManyBodySite, right: &ManyBodySite) -> Vec<Complex> {
    let chi_l = left.left_dim;
    let d = left.physical_dim;
    let chi_m = left.right_dim;
    let chi_r = right.right_dim;
    let mut theta = vec![Complex::ZERO; chi_l * d * d * chi_r];

    for a in 0..chi_l {
        for s1 in 0..d {
            for m in 0..chi_m {
                let l_val = left.get(a, s1, m);
                if l_val.norm_sq() == 0.0 {
                    continue;
                }
                for s2 in 0..d {
                    let out_base = ((a * d + s1) * d + s2) * chi_r;
                    for b in 0..chi_r {
                        theta[out_base + b] += l_val * right.get(m, s2, b);
                    }
                }
            }
        }
    }
    theta
}

/// Advances the left environment cache `L[i] -> L[i + 1]` in three sequential rank-3 contractions.
///
/// @param left Current left environment `L[i]` of shape `(\chi_L, w_L, \chi_L)`.
/// @param site Left-isometric site tensor `A[i]` of shape `(\chi_L, d, \chi_R)`.
/// @param mpo Site MPO tensor `W[i]` of shape `(w_L, d, d, w_R)`.
/// @param nonzeros Precomputed nonzero entries of `W[i]`.
/// @return Updated left environment `L[i + 1]` of shape `(\chi_R, w_R, \chi_R)`.
fn update_left_env(
    left: &EnvTensor,
    site: &ManyBodySite,
    mpo: &MpoSite,
    nonzeros: &[MpoNonzero],
) -> EnvTensor {
    let chi_l = site.left_dim;
    let d = site.physical_dim;
    let chi_r = site.right_dim;
    let w_l = mpo.left_dim;
    let w_r = mpo.right_dim;

    // Step 1: T1[alpha, wl, s_ket, beta_r] = sum_beta L[alpha, wl, beta] * A[beta, s_ket, beta_r].
    let mut t1 = vec![Complex::ZERO; chi_l * w_l * d * chi_r];
    for alpha in 0..chi_l {
        for wl in 0..w_l {
            for beta in 0..chi_l {
                let l_val = left.get(alpha, wl, beta);
                if l_val.norm_sq() == 0.0 {
                    continue;
                }
                for sk in 0..d {
                    let dst_base = ((alpha * w_l + wl) * d + sk) * chi_r;
                    for br in 0..chi_r {
                        t1[dst_base + br] += l_val * site.get(beta, sk, br);
                    }
                }
            }
        }
    }

    // Step 2: T2[alpha, s_bra, wr, beta_r] = sum_{wl, s_ket} T1[alpha, wl, s_ket, beta_r] * W[wl, s_bra, s_ket, wr].
    let mut t2 = vec![Complex::ZERO; chi_l * d * w_r * chi_r];
    for nz in nonzeros {
        for alpha in 0..chi_l {
            let src_base = ((alpha * w_l + nz.left) * d + nz.ket) * chi_r;
            let dst_base = ((alpha * d + nz.bra) * w_r + nz.right) * chi_r;
            for br in 0..chi_r {
                t2[dst_base + br] += t1[src_base + br] * nz.val;
            }
        }
    }

    // Step 3: L_next[alpha_r, wr, beta_r] = sum_{alpha, s_bra} conj(A[alpha, s_bra, alpha_r]) * T2[alpha, s_bra, wr, beta_r].
    let mut out = EnvTensor::zeros(chi_r, w_r, chi_r);
    for alpha in 0..chi_l {
        for sb in 0..d {
            for ar in 0..chi_r {
                let a_conj = site.get(alpha, sb, ar).conj();
                if a_conj.norm_sq() == 0.0 {
                    continue;
                }
                for wr in 0..w_r {
                    let src_base = ((alpha * d + sb) * w_r + wr) * chi_r;
                    let dst_base = (ar * w_r + wr) * chi_r;
                    for br in 0..chi_r {
                        out.data[dst_base + br] += a_conj * t2[src_base + br];
                    }
                }
            }
        }
    }

    out
}

/// Advances the right environment cache `R[i] -> R[i - 1]` in three sequential rank-3 contractions.
///
/// @param right Current right environment `R[i]` of shape `(\chi_R, w_R, \chi_R)`.
/// @param site Right-isometric site tensor `B[i]` of shape `(\chi_L, d, \chi_R)`.
/// @param mpo Site MPO tensor `W[i]` of shape `(w_L, d, d, w_R)`.
/// @param nonzeros Precomputed nonzero entries of `W[i]`.
/// @return Updated right environment `R[i - 1]` of shape `(\chi_L, w_L, \chi_L)`.
fn update_right_env(
    right: &EnvTensor,
    site: &ManyBodySite,
    mpo: &MpoSite,
    nonzeros: &[MpoNonzero],
) -> EnvTensor {
    let chi_l = site.left_dim;
    let d = site.physical_dim;
    let chi_r = site.right_dim;
    let w_l = mpo.left_dim;
    let w_r = mpo.right_dim;

    // Step 1: T1[alpha_r, wr, beta_l, s_ket] = sum_{beta_r} R[alpha_r, wr, beta_r] * B[beta_l, s_ket, beta_r].
    let mut t1 = vec![Complex::ZERO; chi_r * w_r * chi_l * d];
    for ar in 0..chi_r {
        for wr in 0..w_r {
            for br in 0..chi_r {
                let r_val = right.get(ar, wr, br);
                if r_val.norm_sq() == 0.0 {
                    continue;
                }
                for bl in 0..chi_l {
                    let dst_base = ((ar * w_r + wr) * chi_l + bl) * d;
                    for sk in 0..d {
                        t1[dst_base + sk] += r_val * site.get(bl, sk, br);
                    }
                }
            }
        }
    }

    // Step 2: T2[alpha_r, wl, s_bra, beta_l] = sum_{wr, s_ket} T1[alpha_r, wr, beta_l, s_ket] * W[wl, s_bra, s_ket, wr].
    let mut t2 = vec![Complex::ZERO; chi_r * w_l * d * chi_l];
    for nz in nonzeros {
        for ar in 0..chi_r {
            let dst_base = ((ar * w_l + nz.left) * d + nz.bra) * chi_l;
            let src_base = (ar * w_r + nz.right) * chi_l * d;
            for bl in 0..chi_l {
                t2[dst_base + bl] += t1[src_base + bl * d + nz.ket] * nz.val;
            }
        }
    }

    // Step 3: R_prev[alpha_l, wl, beta_l] = sum_{alpha_r, s_bra} conj(B[alpha_l, s_bra, alpha_r]) * T2[alpha_r, wl, s_bra, beta_l].
    let mut out = EnvTensor::zeros(chi_l, w_l, chi_l);
    for al in 0..chi_l {
        for sb in 0..d {
            for ar in 0..chi_r {
                let b_conj = site.get(al, sb, ar).conj();
                if b_conj.norm_sq() == 0.0 {
                    continue;
                }
                for wl in 0..w_l {
                    let src_base = ((ar * w_l + wl) * d + sb) * chi_l;
                    let dst_base = (al * w_l + wl) * chi_l;
                    for bl in 0..chi_l {
                        out.data[dst_base + bl] += b_conj * t2[src_base + bl];
                    }
                }
            }
        }
    }

    out
}

/// Applies the two-site effective Hamiltonian $H_{\text{eff}}$ matrix-free to a flattened
/// two-site wavefunction $\Theta$ of shape `(\chi_L, d, d, \chi_R)`.
///
/// @param left Left environment `L[i]`.
/// @param w1 Left-site MPO tensor `W[i]`.
/// @param nz1 Nonzero entries of `W[i]`.
/// @param w2 Right-site MPO tensor `W[i + 1]`.
/// @param nz2 Nonzero entries of `W[i + 1]`.
/// @param right Right environment `R[i + 1]`.
/// @param theta Input flattened two-site vector.
/// @param chi_l Left MPS bond dimension.
/// @param d Local physical dimension.
/// @param chi_r Right MPS bond dimension.
/// @return Output flattened vector $H_{\text{eff}} \Theta$.
#[allow(clippy::too_many_arguments)]
fn apply_two_site_heff(
    left: &EnvTensor,
    w1: &MpoSite,
    nz1: &[MpoNonzero],
    w2: &MpoSite,
    nz2: &[MpoNonzero],
    right: &EnvTensor,
    theta: &[Complex],
    chi_l: usize,
    d: usize,
    chi_r: usize,
) -> Vec<Complex> {
    let w_l_dim = w1.left_dim;
    let w_m_dim = w1.right_dim;
    let w_r_dim = w2.right_dim;
    let block_dd_r = d * d * chi_r;

    // Step 1: X1[al, wl, s1k, s2k, br] = sum_{bl} L[al, wl, bl] * Theta[bl, s1k, s2k, br].
    let mut x1 = vec![Complex::ZERO; chi_l * w_l_dim * block_dd_r];
    for al in 0..chi_l {
        for wl in 0..w_l_dim {
            let dst_base = (al * w_l_dim + wl) * block_dd_r;
            for bl in 0..chi_l {
                let l_val = left.get(al, wl, bl);
                if l_val.norm_sq() == 0.0 {
                    continue;
                }
                let src_base = bl * block_dd_r;
                for idx in 0..block_dd_r {
                    x1[dst_base + idx] += l_val * theta[src_base + idx];
                }
            }
        }
    }

    // Step 2: X2[al, s1b, wm, s2k, br] = sum_{wl, s1k} X1[al, wl, s1k, s2k, br] * W1[wl, s1b, s1k, wm].
    let block_d_r = d * chi_r;
    let mut x2 = vec![Complex::ZERO; chi_l * d * w_m_dim * block_d_r];
    for nz in nz1 {
        for al in 0..chi_l {
            let src_base = ((al * w_l_dim + nz.left) * d + nz.ket) * block_d_r;
            let dst_base = ((al * d + nz.bra) * w_m_dim + nz.right) * block_d_r;
            for idx in 0..block_d_r {
                x2[dst_base + idx] += x1[src_base + idx] * nz.val;
            }
        }
    }

    // Step 3: X3[al, s1b, s2b, wr, br] = sum_{wm, s2k} X2[al, s1b, wm, s2k, br] * W2[wm, s2b, s2k, wr].
    let mut x3 = vec![Complex::ZERO; chi_l * d * d * w_r_dim * chi_r];
    for nz in nz2 {
        for al in 0..chi_l {
            for s1b in 0..d {
                let src_base = (((al * d + s1b) * w_m_dim + nz.left) * d + nz.ket) * chi_r;
                let dst_base = (((al * d + s1b) * d + nz.bra) * w_r_dim + nz.right) * chi_r;
                for br in 0..chi_r {
                    x3[dst_base + br] += x2[src_base + br] * nz.val;
                }
            }
        }
    }

    // Step 4: Y[al, s1b, s2b, ar] = sum_{wr, br} X3[al, s1b, s2b, wr, br] * R[ar, wr, br].
    let mut y = vec![Complex::ZERO; chi_l * d * d * chi_r];
    for al in 0..chi_l {
        for s1b in 0..d {
            for s2b in 0..d {
                let out_base = ((al * d + s1b) * d + s2b) * chi_r;
                let x3_base = out_base * w_r_dim;
                for ar in 0..chi_r {
                    let mut sum = Complex::ZERO;
                    for wr in 0..w_r_dim {
                        let x3_w = x3_base + wr * chi_r;
                        for br in 0..chi_r {
                            sum += x3[x3_w + br] * right.get(ar, wr, br);
                        }
                    }
                    y[out_base + ar] = sum;
                }
            }
        }
    }

    y
}

/// Solves for the lowest eigenpair `(energy, eigenvector)` of the two-site effective Hamiltonian.
///
/// Uses exact dense Hermitian Jacobi diagonalization when `dim <= DENSE_SOLVER_THRESHOLD` (24),
/// and full-reorthogonalized Lanczos iteration with Ritz-vector diagonalization (plus one
/// optional restart if the residual exceeds `LANCZOS_RESTART_TOL`) for larger blocks.
///
/// @param left Left environment `L[i]`.
/// @param w1 Left-site MPO tensor.
/// @param nz1 Nonzeros of `W[i]`.
/// @param w2 Right-site MPO tensor.
/// @param nz2 Nonzeros of `W[i + 1]`.
/// @param right Right environment `R[i + 1]`.
/// @param init_theta Warm-start initial two-site tensor.
/// @param chi_l Left bond dimension.
/// @param d Local physical dimension.
/// @param chi_r Right bond dimension.
/// @return `Ok((ground_energy, ground_vector))` or `Err(String)`.
#[allow(clippy::too_many_arguments)]
fn solve_two_site_ground_state(
    left: &EnvTensor,
    w1: &MpoSite,
    nz1: &[MpoNonzero],
    w2: &MpoSite,
    nz2: &[MpoNonzero],
    right: &EnvTensor,
    init_theta: &[Complex],
    chi_l: usize,
    d: usize,
    chi_r: usize,
) -> Result<(f64, Vec<Complex>), String> {
    let dim = init_theta.len();
    if dim <= DENSE_SOLVER_THRESHOLD {
        let mut h_dense = Matrix::zeros(dim, dim);
        let mut basis = vec![Complex::ZERO; dim];
        for col in 0..dim {
            basis[col] = Complex::ONE;
            let image = apply_two_site_heff(left, w1, nz1, w2, nz2, right, &basis, chi_l, d, chi_r);
            for (row, &val) in image.iter().enumerate() {
                h_dense.set(row, col, val);
            }
            basis[col] = Complex::ZERO;
        }
        // Symmetrize to suppress 1e-15 contraction noise before Hermitian Jacobi.
        let h_sym = h_dense
            .add(&h_dense.dagger())?
            .scale(Complex::new(0.5, 0.0));
        let spec = h_sym.hermitian_eigen()?;
        let evals = spec.get_eigenvalues();
        let min_idx = evals.len() - 1;
        return Ok((evals[min_idx], spec.get_eigenvector_column(min_idx)));
    }

    let mut current_vec = normalize_vec(init_theta);
    let mut best_energy = f64::INFINITY;
    let mut best_vec = current_vec.clone();

    for restart in 0..2 {
        let (energy, ritz_vec) = lanczos_cycle(
            left,
            w1,
            nz1,
            w2,
            nz2,
            right,
            &current_vec,
            chi_l,
            d,
            chi_r,
            LANCZOS_MAX_KRYLOV.min(dim),
        )?;
        if energy <= best_energy {
            best_energy = energy;
            best_vec = ritz_vec;
        }
        if restart == 0 {
            let h_psi = apply_two_site_heff(
                left, w1, nz1, w2, nz2, right, &best_vec, chi_l, d, chi_r,
            );
            let res_sq: f64 = h_psi
                .iter()
                .zip(best_vec.iter())
                .map(|(&hp, &p)| (hp - p.scale(best_energy)).norm_sq())
                .sum();
            if res_sq.sqrt() <= LANCZOS_RESTART_TOL {
                break;
            }
            current_vec = best_vec.clone();
        }
    }

    Ok((best_energy, best_vec))
}

/// Runs a single full-reorthogonalized Lanczos cycle of up to `max_steps` Krylov vectors.
///
/// @param left Left environment.
/// @param w1 Left MPO tensor.
/// @param nz1 Nonzeros of `w1`.
/// @param w2 Right MPO tensor.
/// @param nz2 Nonzeros of `w2`.
/// @param right Right environment.
/// @param start_vec Normalized starting vector $q_0$.
/// @param chi_l Left bond dimension.
/// @param d Local physical dimension.
/// @param chi_r Right bond dimension.
/// @param max_steps Maximum Krylov subspace dimension $m$.
/// @return `Ok((ritz_energy, ritz_vector))` or `Err(String)`.
#[allow(clippy::too_many_arguments)]
fn lanczos_cycle(
    left: &EnvTensor,
    w1: &MpoSite,
    nz1: &[MpoNonzero],
    w2: &MpoSite,
    nz2: &[MpoNonzero],
    right: &EnvTensor,
    start_vec: &[Complex],
    chi_l: usize,
    d: usize,
    chi_r: usize,
    max_steps: usize,
) -> Result<(f64, Vec<Complex>), String> {
    let dim = start_vec.len();
    let mut basis: Vec<Vec<Complex>> = Vec::with_capacity(max_steps);
    let mut alphas: Vec<f64> = Vec::with_capacity(max_steps);
    let mut betas: Vec<f64> = Vec::with_capacity(max_steps);

    basis.push(normalize_vec(start_vec));

    for j in 0..max_steps {
        let mut w = apply_two_site_heff(
            left, w1, nz1, w2, nz2, right, &basis[j], chi_l, d, chi_r,
        );
        let alpha = inner_product(&basis[j], &w).get_re();
        alphas.push(alpha);

        // Orthogonalize against q_j and q_{j-1}, followed by two full Gram-Schmidt passes.
        for (dst, &q) in w.iter_mut().zip(basis[j].iter()) {
            *dst = *dst - q.scale(alpha);
        }
        if j > 0 {
            let beta_prev = betas[j - 1];
            for (dst, &q) in w.iter_mut().zip(basis[j - 1].iter()) {
                *dst = *dst - q.scale(beta_prev);
            }
        }
        for _ in 0..2 {
            for q in &basis {
                let overlap = inner_product(q, &w);
                if overlap.norm_sq() > 1e-32 {
                    for (dst, &qi) in w.iter_mut().zip(q.iter()) {
                        *dst = *dst - overlap * qi;
                    }
                }
            }
        }

        let beta = vec_norm(&w);
        if beta < 1e-12 || j + 1 == max_steps {
            break;
        }
        betas.push(beta);
        let inv = 1.0 / beta;
        for z in &mut w {
            *z = z.scale(inv);
        }
        basis.push(w);
    }

    let m = alphas.len();
    let mut tridiag = Matrix::zeros(m, m);
    for i in 0..m {
        tridiag.set(i, i, Complex::new(alphas[i], 0.0));
        if i + 1 < m {
            let b = Complex::new(betas[i], 0.0);
            tridiag.set(i, i + 1, b);
            tridiag.set(i + 1, i, b);
        }
    }

    let spec = tridiag.hermitian_eigen()?;
    let min_idx = m - 1;
    let ritz_energy = spec.get_eigenvalues()[min_idx];
    let coeffs = spec.get_eigenvector_column(min_idx);

    let mut ritz_vec = vec![Complex::ZERO; dim];
    for (k, &c) in coeffs.iter().enumerate() {
        for (dst, &qk) in ritz_vec.iter_mut().zip(basis[k].iter()) {
            *dst += qk * c;
        }
    }
    Ok((ritz_energy, normalize_vec(&ritz_vec)))
}

/// Computes an unconditionally stable thin Householder QR factorization $A = Q R$ ($m \times n$).
///
/// @param matrix Flat row-major $m \times n$ complex entries.
/// @param rows Row count $m$.
/// @param cols Column count $n$.
/// @return Tuple `(q_flat, r_flat, rank)` with $k = \min(m, n)$.
fn thin_householder_qr(
    matrix: &[Complex],
    rows: usize,
    cols: usize,
) -> (Vec<Complex>, Vec<Complex>, usize) {
    let rank = rows.min(cols);
    let mut r_mat = matrix.to_vec();
    let mut reflectors: Vec<(Vec<Complex>, f64)> = Vec::with_capacity(rank);

    for j in 0..rank {
        let len = rows - j;
        let mut x = Vec::with_capacity(len);
        let mut norm_sq = 0.0f64;
        for i in j..rows {
            let val = r_mat[i * cols + j];
            norm_sq += val.norm_sq();
            x.push(val);
        }
        let norm_x = norm_sq.sqrt();
        if norm_x <= 1e-30 {
            reflectors.push((Vec::new(), 0.0));
            continue;
        }
        let x0_mag = x[0].norm_sq().sqrt();
        let omega = if x0_mag > 0.0 {
            x[0].scale(1.0 / x0_mag)
        } else {
            Complex::ONE
        };

        let mut u = x;
        u[0] += omega.scale(norm_x);
        let u_norm_sq: f64 = u.iter().map(|z| z.norm_sq()).sum();
        if u_norm_sq <= 1e-30 {
            reflectors.push((Vec::new(), 0.0));
            continue;
        }
        let beta = 2.0 / u_norm_sq;

        r_mat[j * cols + j] = omega.scale(-norm_x);
        for i in (j + 1)..rows {
            r_mat[i * cols + j] = Complex::ZERO;
        }
        for c in (j + 1)..cols {
            let mut dot = Complex::ZERO;
            for (offset, &ui) in u.iter().enumerate() {
                dot += ui.conj() * r_mat[(j + offset) * cols + c];
            }
            let factor = dot.scale(beta);
            for (offset, &ui) in u.iter().enumerate() {
                let idx = (j + offset) * cols + c;
                r_mat[idx] = r_mat[idx] - factor * ui;
            }
        }
        reflectors.push((u, beta));
    }

    let mut q_mat = vec![Complex::ZERO; rows * rank];
    for k in 0..rank {
        q_mat[k * rank + k] = Complex::ONE;
    }
    for j in (0..rank).rev() {
        let (ref u, beta) = reflectors[j];
        if beta == 0.0 || u.is_empty() {
            continue;
        }
        for c in j..rank {
            let mut dot = Complex::ZERO;
            for (offset, &ui) in u.iter().enumerate() {
                dot += ui.conj() * q_mat[(j + offset) * rank + c];
            }
            let factor = dot.scale(beta);
            for (offset, &ui) in u.iter().enumerate() {
                let idx = (j + offset) * rank + c;
                q_mat[idx] = q_mat[idx] - factor * ui;
            }
        }
    }

    let r_thin = r_mat[..rank * cols].to_vec();
    (q_mat, r_thin, rank)
}

/// Computes the Hermitian inner product $\langle u | v \rangle = \sum_i \bar{u}_i v_i$.
///
/// @param u Left vector (conjugated).
/// @param v Right vector.
/// @return Complex inner product.
#[inline]
fn inner_product(u: &[Complex], v: &[Complex]) -> Complex {
    let mut acc = Complex::ZERO;
    for (&a, &b) in u.iter().zip(v.iter()) {
        acc += a.conj() * b;
    }
    acc
}

/// Computes the Euclidean 2-norm $\|v\|_2$.
///
/// @param v Complex vector.
/// @return Non-negative Euclidean norm.
#[inline]
fn vec_norm(v: &[Complex]) -> f64 {
    v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt()
}

/// Returns a unit-norm copy of `v` (falling back to $|e_0\rangle$ if `v` is zero).
///
/// @param v Input complex vector.
/// @return Normalized `Vec<Complex>`.
fn normalize_vec(v: &[Complex]) -> Vec<Complex> {
    let norm = vec_norm(v);
    if norm > 1e-30 {
        let inv = 1.0 / norm;
        v.iter().map(|z| z.scale(inv)).collect()
    } else {
        let mut out = vec![Complex::ZERO; v.len()];
        if !out.is_empty() {
            out[0] = Complex::ONE;
        }
        out
    }
}

/// Constructs the $2 \times 2$ Pauli-$X$ matrix.
///
/// @return Pauli-$X$ `Matrix`.
fn pauli_x_matrix() -> Matrix {
    let mut x = Matrix::zeros(2, 2);
    x.set(0, 1, Complex::ONE);
    x.set(1, 0, Complex::ONE);
    x
}

/// Constructs the $2 \times 2$ Pauli-$Z$ matrix.
///
/// @return Pauli-$Z$ `Matrix`.
fn pauli_z_matrix() -> Matrix {
    let mut z = Matrix::zeros(2, 2);
    z.set(0, 0, Complex::ONE);
    z.set(1, 1, Complex::new(-1.0, 0.0));
    z
}
