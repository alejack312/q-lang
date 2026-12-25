//! Canonical Matrix Product State (MPS) tensor-network simulator with tracked fidelity bounds.
//!
//! Simulates 50–100+ qubit non-Clifford quantum circuits (including arbitrary parameterized
//! rotations, Toffoli gates, non-adjacent entanglers, and dynamic mid-circuit measurement/reset
//! feedback) using Vidal/Schollwöck mixed-canonical MPS form, Householder thin QR sweeps,
//! and zero-dependency one-sided complex Jacobi Thin SVD truncation with rigorous discarded-weight
//! fidelity lower bounds and exact bipartite entanglement entropy.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::complex, simulator::sampler, simulator::statevector, transpile::synthesize

use crate::ir::circuit::{Circuit, Gate, Op, QubitId};
use crate::simulator::complex::Complex;
use crate::simulator::sampler::Sampler;
use crate::simulator::statevector::Statevector;
use crate::transpile::synthesize::{synthesize_state_prep, synthesize_unitary_matrix};
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Default maximum bond dimension $\chi_{\max}$ when not explicitly configured.
pub const DEFAULT_MPS_MAX_BOND: usize = 32;

/// Default singular value cutoff threshold $\epsilon_{\text{cutoff}}$.
pub const DEFAULT_MPS_SVD_CUTOFF: f64 = 1e-12;

/// Maximum qubit count allowed when contracting an MPS into a dense `Statevector`.
pub const MAX_MPS_TO_STATEVECTOR_QUBITS: usize = 16;

/// Off-diagonal orthogonality tolerance for one-sided complex Jacobi SVD sweeps.
const JACOBI_SVD_TOLERANCE: f64 = 1e-14;

/// Maximum number of full column-pair sweeps in one-sided complex Jacobi SVD.
const MAX_JACOBI_SVD_SWEEPS: usize = 64;

/// Fidelity threshold below which `MpsSimulationReport` emits an explicit truncation warning.
const FIDELITY_WARNING_THRESHOLD: f64 = 0.99;

/// Exact thin Singular Value Decomposition $M = U \Sigma V^\dagger$ of an $m \times n$ complex matrix.
///
/// Stores $U$ ($m \times k$ row-major, $U^\dagger U = I_k$), descending singular values
/// $\sigma_0 \ge \dots \ge \sigma_{k-1} \ge 0$, and $V^\dagger$ ($k \times n$ row-major,
/// $V^\dagger V = I_k$) where $k = \min(m, n)$.
#[derive(Debug, Clone)]
pub struct ThinSvd {
    rows: usize,
    cols: usize,
    rank: usize,
    u: Vec<Complex>,
    singular_values: Vec<f64>,
    vt: Vec<Complex>,
}

impl ThinSvd {
    /// Returns the number of rows $m$ of the decomposed matrix.
    ///
    /// @return Row count $m$.
    pub fn get_rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns $n$ of the decomposed matrix.
    ///
    /// @return Column count $n$.
    pub fn get_cols(&self) -> usize {
        self.cols
    }

    /// Returns the thin rank $k = \min(m, n)$.
    ///
    /// @return Thin rank $k$.
    pub fn get_rank(&self) -> usize {
        self.rank
    }

    /// Returns the row-major $m \times k$ left singular vector matrix $U$.
    ///
    /// @return Slice of `Complex` entries of length `rows * rank`.
    pub fn get_u(&self) -> &[Complex] {
        &self.u
    }

    /// Returns singular values sorted in descending order $\sigma_0 \ge \dots \ge \sigma_{k-1} \ge 0$.
    ///
    /// @return Slice of non-negative `f64` singular values of length `rank`.
    pub fn get_singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Returns the row-major $k \times n$ conjugate-transposed right singular vector matrix $V^\dagger$.
    ///
    /// @return Slice of `Complex` entries of length `rank * cols`.
    pub fn get_vt(&self) -> &[Complex] {
        &self.vt
    }

    /// Truncates this SVD to at most `max_bond` singular values above `cutoff` and computes exact discarded weight.
    ///
    /// Keeps at least 1 singular value so MPS bond dimensions remain strictly positive.
    /// Renormalizes kept singular values when `renormalize` is `true` so $\sum_{k < \chi} \tilde{\sigma}_k^2 = 1$.
    ///
    /// @param max_bond Maximum bond dimension $\chi_{\max} \ge 1$.
    /// @param cutoff Singular value discard threshold $\epsilon_{\text{cutoff}} \ge 0$.
    /// @param renormalize Whether to renormalize kept singular values to unit Euclidean norm.
    /// @return `TruncatedSvd` containing truncated $U$, $\Sigma$, $V^\dagger$, discarded weight, and truncation flag.
    pub fn truncate(&self, max_bond: usize, cutoff: f64, renormalize: bool) -> TruncatedSvd {
        let cap = max_bond.max(1);
        let total_weight: f64 = self.singular_values.iter().map(|&s| s * s).sum();

        let mut significant_rank = 0usize;
        for &s in &self.singular_values {
            if s >= cutoff && s > 0.0 {
                significant_rank += 1;
            } else {
                break;
            }
        }
        let significant_rank = significant_rank.max(1).min(self.rank);
        let kept_rank = significant_rank.min(cap).max(1).min(self.rank);
        let bond_capped = significant_rank > cap;

        let discarded_sq: f64 = self.singular_values[kept_rank..]
            .iter()
            .map(|&s| s * s)
            .sum();
        let discarded_weight = if total_weight > 0.0 {
            (discarded_sq / total_weight).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let mut u_kept = Vec::with_capacity(self.rows * kept_rank);
        for r in 0..self.rows {
            let row_off = r * self.rank;
            u_kept.extend_from_slice(&self.u[row_off..row_off + kept_rank]);
        }

        let mut s_kept = self.singular_values[..kept_rank].to_vec();
        if renormalize {
            let kept_norm = s_kept.iter().map(|&s| s * s).sum::<f64>().sqrt();
            if kept_norm > 0.0 {
                let inv = 1.0 / kept_norm;
                for s in &mut s_kept {
                    *s *= inv;
                }
            } else if !s_kept.is_empty() {
                s_kept[0] = 1.0;
            }
        }

        let vt_kept = self.vt[..kept_rank * self.cols].to_vec();

        TruncatedSvd {
            rows: self.rows,
            cols: self.cols,
            kept_rank,
            u: u_kept,
            singular_values: s_kept,
            vt: vt_kept,
            discarded_weight,
            bond_capped,
        }
    }
}

/// Truncated SVD output carrying kept factors, exact discarded weight $\epsilon_t^2$, and cap flag.
#[derive(Debug, Clone)]
pub struct TruncatedSvd {
    rows: usize,
    cols: usize,
    kept_rank: usize,
    u: Vec<Complex>,
    singular_values: Vec<f64>,
    vt: Vec<Complex>,
    discarded_weight: f64,
    bond_capped: bool,
}

impl TruncatedSvd {
    /// Returns the number of rows $m$.
    ///
    /// @return Row count $m$.
    pub fn get_rows(&self) -> usize {
        self.rows
    }

    /// Returns the number of columns $n$.
    ///
    /// @return Column count $n$.
    pub fn get_cols(&self) -> usize {
        self.cols
    }

    /// Returns the kept bond dimension $\chi_{\text{kept}}$.
    ///
    /// @return Kept singular value count.
    pub fn get_kept_rank(&self) -> usize {
        self.kept_rank
    }

    /// Returns the truncated left-isometric factor $U$ ($m \times \chi_{\text{kept}}$ row-major).
    ///
    /// @return Slice of `Complex` entries.
    pub fn get_u(&self) -> &[Complex] {
        &self.u
    }

    /// Returns the kept (and optionally renormalized) singular values.
    ///
    /// @return Slice of `f64` singular values.
    pub fn get_singular_values(&self) -> &[f64] {
        &self.singular_values
    }

    /// Returns the truncated right-isometric factor $V^\dagger$ ($\chi_{\text{kept}} \times n$ row-major).
    ///
    /// @return Slice of `Complex` entries.
    pub fn get_vt(&self) -> &[Complex] {
        &self.vt
    }

    /// Returns the exact discarded weight $\epsilon_t^2 = \sum_{k \ge \chi} \sigma_k^2 / \sum_k \sigma_k^2$.
    ///
    /// @return Discarded weight in `[0.0, 1.0]`.
    pub fn get_discarded_weight(&self) -> f64 {
        self.discarded_weight
    }

    /// Returns `true` if `max_bond` actively truncated singular values above `cutoff`.
    ///
    /// @return Whether the bond dimension cap discarded significant entanglement.
    pub fn was_bond_capped(&self) -> bool {
        self.bond_capped
    }
}

/// Thin QR factorization $A = Q R$ of an $m \times n$ complex matrix ($k = \min(m, n)$).
#[derive(Debug, Clone)]
struct QrDecomposition {
    rank: usize,
    q: Vec<Complex>,
    r: Vec<Complex>,
}

/// Computes the exact complex Thin SVD $M = U \Sigma V^\dagger$ of an $m \times n$ row-major matrix.
///
/// Uses one-sided complex Jacobi rotations on tall-or-square matrices ($m \ge n$) and conjugates
/// wide matrices ($m < n$) via $M^\dagger = \tilde{U}\Sigma\tilde{V}^\dagger \implies M = \tilde{V}\Sigma\tilde{U}^\dagger$.
/// Preserves exact orthonormality ($U^\dagger U = I_k, V^\dagger V = I_k$) and handles zero or
/// degenerate singular values cleanly with zero external crates.
///
/// @param matrix Flat row-major complex entries of length `rows * cols`.
/// @param rows Row count $m \ge 1$.
/// @param cols Column count $n \ge 1$.
/// @return `Ok(ThinSvd)` with descending singular values, or `Err(String)` on shape mismatch.
pub fn thin_svd(matrix: &[Complex], rows: usize, cols: usize) -> Result<ThinSvd, String> {
    if rows == 0 || cols == 0 {
        return Err(format!(
            "thin_svd requires non-empty dimensions, got {}x{}",
            rows, cols
        ));
    }
    if matrix.len() != rows * cols {
        return Err(format!(
            "thin_svd entry count mismatch: expected {}x{} = {}, got {}",
            rows,
            cols,
            rows * cols,
            matrix.len()
        ));
    }

    if rows < cols {
        // Compute thin SVD of M^dagger (cols x rows, tall) and adjoint back:
        // M^dagger = U_t Sigma V_t^dagger  =>  M = V_t Sigma U_t^dagger.
        let mut adj = vec![Complex::ZERO; cols * rows];
        for r in 0..rows {
            for c in 0..cols {
                adj[c * rows + r] = matrix[r * cols + c].conj();
            }
        }
        let svd_adj = thin_svd_tall(&adj, cols, rows);
        let rank = svd_adj.rank;

        // U = (V_t^dagger)^dagger: shape rows x rank.
        let mut u = vec![Complex::ZERO; rows * rank];
        for r in 0..rows {
            for k in 0..rank {
                u[r * rank + k] = svd_adj.vt[k * rows + r].conj();
            }
        }

        // V^dagger = U_t^dagger: shape rank x cols.
        let mut vt = vec![Complex::ZERO; rank * cols];
        for k in 0..rank {
            for c in 0..cols {
                vt[k * cols + c] = svd_adj.u[c * rank + k].conj();
            }
        }

        return Ok(ThinSvd {
            rows,
            cols,
            rank,
            u,
            singular_values: svd_adj.singular_values,
            vt,
        });
    }

    Ok(thin_svd_tall(matrix, rows, cols))
}

/// Core one-sided complex Jacobi SVD for a tall-or-square matrix ($m \ge n$).
///
/// Orthogonalizes columns of $A$ in-place via exact $2 \times 2$ complex unitary rotations $J$,
/// accumulating $V = J_1 J_2 \cdots$ such that $A V^\dagger = M$ is preserved identically.
///
/// @param matrix Row-major $m \times n$ complex matrix with $m \ge n$.
/// @param rows Row count $m$.
/// @param cols Column count $n \le m$.
/// @return Exact `ThinSvd` with singular values sorted descending.
fn thin_svd_tall(matrix: &[Complex], rows: usize, cols: usize) -> ThinSvd {
    debug_assert!(rows >= cols && cols > 0);

    // Store A and V in column-major order so each column pair is contiguous in memory.
    let mut a_cols = vec![Complex::ZERO; cols * rows];
    for r in 0..rows {
        let row_off = r * cols;
        for c in 0..cols {
            a_cols[c * rows + r] = matrix[row_off + c];
        }
    }

    let mut v_cols = vec![Complex::ZERO; cols * cols];
    for c in 0..cols {
        v_cols[c * cols + c] = Complex::ONE;
    }

    // One-sided complex Jacobi sweeps until all column pairs are mutually orthogonal.
    for _sweep in 0..MAX_JACOBI_SVD_SWEEPS {
        let mut converged = true;

        for p in 0..cols {
            let p_a = p * rows;
            let p_v = p * cols;
            for q in (p + 1)..cols {
                let q_a = q * rows;
                let q_v = q * cols;

                let mut alpha = 0.0f64;
                let mut beta = 0.0f64;
                let mut gamma = Complex::ZERO;
                for i in 0..rows {
                    let ap = a_cols[p_a + i];
                    let aq = a_cols[q_a + i];
                    alpha += ap.norm_sq();
                    beta += aq.norm_sq();
                    gamma += ap.conj() * aq;
                }

                let g = gamma.norm_sq().sqrt();
                let scale_bound = JACOBI_SVD_TOLERANCE * (alpha * beta).sqrt();
                if g <= scale_bound || g == 0.0 {
                    continue;
                }

                converged = false;

                // Phase factor zeta = exp(-i * arg(gamma)) = conj(gamma) / |gamma|
                // makes zeta * gamma = |gamma| > 0 real, reducing Gram(p,q) to real symmetric.
                let inv_g = 1.0 / g;
                let zeta = gamma.conj().scale(inv_g);

                let tau = (beta - alpha) / (2.0 * g);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c_rot = 1.0 / (1.0 + t * t).sqrt();
                let s_rot = t * c_rot;

                let neg_s_zeta = zeta.scale(-s_rot);
                let pos_c_zeta = zeta.scale(c_rot);

                // Update columns p and q of A: [a_p', a_q'] = [a_p, a_q] * J.
                for i in 0..rows {
                    let ap = a_cols[p_a + i];
                    let aq = a_cols[q_a + i];
                    a_cols[p_a + i] = ap.scale(c_rot) + neg_s_zeta * aq;
                    a_cols[q_a + i] = ap.scale(s_rot) + pos_c_zeta * aq;
                }

                // Accumulate identical unitary rotation into V: [v_p', v_q'] = [v_p, v_q] * J.
                for i in 0..cols {
                    let vp = v_cols[p_v + i];
                    let vq = v_cols[q_v + i];
                    v_cols[p_v + i] = vp.scale(c_rot) + neg_s_zeta * vq;
                    v_cols[q_v + i] = vp.scale(s_rot) + pos_c_zeta * vq;
                }
            }
        }

        if converged {
            break;
        }
    }

    // Extract column norms (singular values) and sort descending.
    let mut norms: Vec<(usize, f64)> = (0..cols)
        .map(|c| {
            let off = c * rows;
            let norm_sq: f64 = a_cols[off..off + rows].iter().map(|z| z.norm_sq()).sum();
            (c, norm_sq.sqrt())
        })
        .collect();
    norms.sort_by(|a, b| b.1.total_cmp(&a.1));

    let max_sigma = norms.first().map(|&(_, s)| s).unwrap_or(0.0);
    let zero_tol = max_sigma * 1e-14;

    let mut singular_values = Vec::with_capacity(cols);
    let mut u_col_vectors: Vec<Vec<Complex>> = Vec::with_capacity(cols);
    let mut vt = vec![Complex::ZERO; cols * cols];

    for (out_k, &(orig_c, sigma)) in norms.iter().enumerate() {
        singular_values.push(sigma);

        // Row out_k of V^dagger is conj(v_{orig_c}).
        let v_off = orig_c * cols;
        for col_idx in 0..cols {
            vt[out_k * cols + col_idx] = v_cols[v_off + col_idx].conj();
        }

        // Column out_k of U is a_{orig_c} / sigma (or completed orthonormal vector if sigma ~ 0).
        if sigma > zero_tol && sigma > 1e-30 {
            let inv = 1.0 / sigma;
            let a_off = orig_c * rows;
            let mut u_col: Vec<Complex> = a_cols[a_off..a_off + rows]
                .iter()
                .map(|z| z.scale(inv))
                .collect();
            // Single modified Gram-Schmidt pass against prior U columns removes any 1e-15 drift
            // for tightly clustered singular values.
            orthogonalize_unit_vector(&mut u_col, &u_col_vectors);
            u_col_vectors.push(u_col);
        } else {
            let u_col = complete_orthonormal_column(rows, &u_col_vectors);
            u_col_vectors.push(u_col);
        }
    }

    // Pack U into row-major rows x cols buffer.
    let mut u = vec![Complex::ZERO; rows * cols];
    for (k, col_vec) in u_col_vectors.iter().enumerate() {
        for (r, &val) in col_vec.iter().enumerate() {
            u[r * cols + k] = val;
        }
    }

    ThinSvd {
        rows,
        cols,
        rank: cols,
        u,
        singular_values,
        vt,
    }
}

/// Re-orthogonalizes `vec` against `basis` and normalizes it to unit Euclidean norm.
///
/// @param vec Candidate vector mutated in-place to unit norm orthogonal to `basis`.
/// @param basis Previously established orthonormal column vectors.
fn orthogonalize_unit_vector(vec: &mut [Complex], basis: &[Vec<Complex>]) {
    for prev in basis {
        let mut dot = Complex::ZERO;
        for (a, b) in prev.iter().zip(vec.iter()) {
            dot += a.conj() * *b;
        }
        if dot.norm_sq() > 1e-32 {
            for (dst, &p) in vec.iter_mut().zip(prev.iter()) {
                *dst = *dst - dot * p;
            }
        }
    }
    let norm = vec.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    if norm > 1e-15 {
        let inv = 1.0 / norm;
        for z in vec.iter_mut() {
            *z = z.scale(inv);
        }
    }
}

/// Constructs a unit-norm vector in $\mathbb{C}^{\text{dim}}$ orthogonal to all vectors in `basis`.
///
/// Used solely to complete left singular vectors corresponding to exact zero singular values so
/// $U^\dagger U = I_k$ holds strictly even for rank-deficient matrices.
///
/// @param dim Ambient vector dimension $m$.
/// @param basis Existing orthonormal vectors (length $< m$).
/// @return New unit-norm vector orthogonal to every vector in `basis`.
fn complete_orthonormal_column(dim: usize, basis: &[Vec<Complex>]) -> Vec<Complex> {
    for e_idx in 0..dim {
        let mut cand = vec![Complex::ZERO; dim];
        cand[e_idx] = Complex::ONE;
        // Two Modified Gram-Schmidt passes guarantee machine-precision orthogonality.
        for _ in 0..2 {
            for prev in basis {
                let mut dot = Complex::ZERO;
                for (a, b) in prev.iter().zip(cand.iter()) {
                    dot += a.conj() * *b;
                }
                for (dst, &p) in cand.iter_mut().zip(prev.iter()) {
                    *dst = *dst - dot * p;
                }
            }
        }
        let norm = cand.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
        if norm > 1e-7 {
            let inv = 1.0 / norm;
            for z in &mut cand {
                *z = z.scale(inv);
            }
            return cand;
        }
    }
    let mut fallback = vec![Complex::ZERO; dim];
    if dim > 0 {
        fallback[0] = Complex::ONE;
    }
    fallback
}

/// Computes an unconditionally stable thin Householder QR factorization $A = Q R$ ($m \times n$).
///
/// Guarantees $\|Q^\dagger Q - I_k\|_F < 10^{-14}$ and $\|Q R - A\|_F < 10^{-14}$ for arbitrary
/// complex matrices (including rank-deficient or wide matrices), where $k = \min(m, n)$.
///
/// @param matrix Row-major $m \times n$ complex matrix.
/// @param rows Row count $m$.
/// @param cols Column count $n$.
/// @return `QrDecomposition` holding thin $Q$ ($m \times k$) and upper-trapezoidal $R$ ($k \times n$).
fn thin_householder_qr(matrix: &[Complex], rows: usize, cols: usize) -> QrDecomposition {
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

        // Apply H_j = I - beta * u * u^dagger from the left to R[j..rows, j..cols].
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

    // Form thin Q (rows x rank) by applying H_{rank-1} ... H_0 in reverse to [I_rank; 0].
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

    let r_top = r_mat[..rank * cols].to_vec();
    QrDecomposition {
        rank,
        q: q_mat,
        r: r_top,
    }
}

/// Rank-3 MPS site tensor $A^{[i]}_{l, s, r}$ with shape `(left_dim, 2, right_dim)`.
///
/// Flattened in row-major order as `(left * 2 + phys) * right_dim + right`, which is simultaneously
/// row-major `(2 * left_dim) x right_dim` for left-isometric QR/SVD and `left_dim x (2 * right_dim)`
/// for right-isometric LQ/SVD without intermediate copies.
#[derive(Debug, Clone)]
pub struct MpsSite {
    left_dim: usize,
    right_dim: usize,
    data: Vec<Complex>,
}

impl MpsSite {
    /// Creates a rank-3 site tensor initialized in $|0\rangle$ with trivial bond dimensions `(1, 2, 1)`.
    ///
    /// @return Initialized `MpsSite` representing $|0\rangle$.
    pub fn zero_ket() -> Self {
        Self {
            left_dim: 1,
            right_dim: 1,
            data: vec![Complex::ONE, Complex::ZERO],
        }
    }

    /// Constructs a site tensor directly from explicit bond dimensions and flat buffer.
    ///
    /// @param left_dim Left bond dimension $\chi_L \ge 1$.
    /// @param right_dim Right bond dimension $\chi_R \ge 1$.
    /// @param data Flat buffer of length `left_dim * 2 * right_dim`.
    /// @return Constructed `MpsSite`.
    fn from_raw(left_dim: usize, right_dim: usize, data: Vec<Complex>) -> Self {
        debug_assert_eq!(data.len(), left_dim * 2 * right_dim);
        Self {
            left_dim,
            right_dim,
            data,
        }
    }

    /// Returns the left virtual bond dimension $\chi_L$.
    ///
    /// @return Left bond dimension.
    #[inline]
    pub fn get_left_dim(&self) -> usize {
        self.left_dim
    }

    /// Returns the right virtual bond dimension $\chi_R$.
    ///
    /// @return Right bond dimension.
    #[inline]
    pub fn get_right_dim(&self) -> usize {
        self.right_dim
    }

    /// Returns the underlying flat complex tensor slice.
    ///
    /// @return Slice of `Complex` entries indexed by `(left * 2 + phys) * right_dim + right`.
    #[inline]
    pub fn get_data(&self) -> &[Complex] {
        &self.data
    }

    /// Reads tensor element $A_{l, s, r}$.
    ///
    /// @param left Left bond index in `0..left_dim`.
    /// @param phys Physical qubit basis index (`0` or `1`).
    /// @param right Right bond index in `0..right_dim`.
    /// @return Complex tensor amplitude.
    #[inline]
    pub fn get(&self, left: usize, phys: usize, right: usize) -> Complex {
        self.data[(left * 2 + phys) * self.right_dim + right]
    }
}

/// Configuration controlling bond-dimension truncation in MPS simulation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MpsConfig {
    max_bond: usize,
    svd_cutoff: f64,
}

impl MpsConfig {
    /// Creates a validated `MpsConfig`.
    ///
    /// @param max_bond Maximum bond dimension $\chi_{\max} \ge 1$.
    /// @param svd_cutoff Singular value cutoff threshold $\epsilon_{\text{cutoff}} \ge 0$.
    /// @return `Ok(MpsConfig)` or `Err(String)` on invalid parameters.
    pub fn new(max_bond: usize, svd_cutoff: f64) -> Result<Self, String> {
        if max_bond == 0 {
            return Err("MPS max_bond must be at least 1".to_string());
        }
        if !svd_cutoff.is_finite() || svd_cutoff < 0.0 {
            return Err(format!(
                "MPS svd_cutoff must be a finite non-negative float, got {}",
                svd_cutoff
            ));
        }
        Ok(Self {
            max_bond,
            svd_cutoff,
        })
    }

    /// Returns the configured maximum bond dimension $\chi_{\max}$.
    ///
    /// @return Maximum bond dimension.
    pub fn get_max_bond(self) -> usize {
        self.max_bond
    }

    /// Returns the configured singular value cutoff $\epsilon_{\text{cutoff}}$.
    ///
    /// @return Singular value cutoff threshold.
    pub fn get_svd_cutoff(self) -> f64 {
        self.svd_cutoff
    }
}

impl Default for MpsConfig {
    /// Returns the default MPS configuration (`max_bond = 32`, `svd_cutoff = 1e-12`).
    ///
    /// @return Default `MpsConfig`.
    fn default() -> Self {
        Self {
            max_bond: DEFAULT_MPS_MAX_BOND,
            svd_cutoff: DEFAULT_MPS_SVD_CUTOFF,
        }
    }
}

/// Mixed-canonical Matrix Product State $|\psi\rangle$ with tracked SVD truncation fidelity bounds.
///
/// Maintains exact left-isometry on sites $0 \dots \text{center}-1$ and exact right-isometry on
/// sites $\text{center}+1 \dots n-1$ so every two-site SVD truncation is globally optimal in the
/// Hilbert-space 2-norm and every local expectation or Born probability is computed in $O(\chi^2)$.
#[derive(Debug, Clone)]
pub struct MpsState {
    num_qubits: usize,
    max_bond: usize,
    svd_cutoff: f64,
    sites: Vec<MpsSite>,
    bond_schmidt: Vec<Vec<f64>>,
    bond_dirty: Vec<bool>,
    center: usize,
    fidelity_lower_bound: f64,
    max_bond_reached: usize,
    truncation_count: usize,
}

impl MpsState {
    /// Initializes an `num_qubits` MPS in $|0\dots 0\rangle$ with bond dimensions all 1.
    ///
    /// @param num_qubits Number of qubits $n$.
    /// @param max_bond Maximum allowed virtual bond dimension $\chi_{\max} \ge 1$.
    /// @param svd_cutoff Singular value truncation threshold $\epsilon_{\text{cutoff}} \ge 0$.
    /// @return Initialized `MpsState`.
    pub fn new(num_qubits: usize, max_bond: usize, svd_cutoff: f64) -> Self {
        let cap = max_bond.max(1);
        let cutoff = if svd_cutoff.is_finite() && svd_cutoff >= 0.0 {
            svd_cutoff
        } else {
            DEFAULT_MPS_SVD_CUTOFF
        };
        let sites = (0..num_qubits).map(|_| MpsSite::zero_ket()).collect();
        let num_bonds = num_qubits.saturating_sub(1);
        let bond_schmidt = vec![vec![1.0]; num_bonds];
        let bond_dirty = vec![false; num_bonds];

        Self {
            num_qubits,
            max_bond: cap,
            svd_cutoff: cutoff,
            sites,
            bond_schmidt,
            bond_dirty,
            center: 0,
            fidelity_lower_bound: 1.0,
            max_bond_reached: 1,
            truncation_count: 0,
        }
    }

    /// Simulates all gates of a static unitary `circuit` from $|0\dots 0\rangle$ into an `MpsState`.
    ///
    /// @param circuit Core Quantum IR static unitary `Circuit`.
    /// @param max_bond Maximum allowed virtual bond dimension $\chi_{\max}$.
    /// @param svd_cutoff Singular value discard cutoff $\epsilon_{\text{cutoff}}$.
    /// @return Final `MpsState` or `Err(String)` if parametric, dynamic, or noisy.
    pub fn simulate(circuit: &Circuit, max_bond: usize, svd_cutoff: f64) -> Result<Self, String> {
        if circuit.is_parametric() {
            return Err(
                "SimulationError: cannot simulate unbound parametric circuit on MpsState; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                    .to_string(),
            );
        }
        if circuit.is_dynamic() {
            return Err(
                "Circuit contains dynamic mid-circuit operations; use MpsState::execute_dynamic_ops or run_mps_simulation"
                    .to_string(),
            );
        }
        if circuit.is_noisy() {
            return Err(
                "Circuit contains non-unitary channels; MPS simulates pure or dynamic projective circuits"
                    .to_string(),
            );
        }
        let mut state = Self::new(circuit.get_num_qubits(), max_bond, svd_cutoff);
        state.execute_circuit(circuit)?;
        Ok(state)
    }

    /// Returns the number of qubits $n$ represented by this MPS.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the configured maximum bond dimension $\chi_{\max}$.
    ///
    /// @return Bond dimension cap.
    pub fn get_max_bond(&self) -> usize {
        self.max_bond
    }

    /// Updates the maximum bond dimension $\chi_{\max}$ for subsequent two-qubit SVD truncations.
    ///
    /// @param max_bond New bond dimension cap ($\ge 1$).
    pub fn set_max_bond(&mut self, max_bond: usize) {
        self.max_bond = max_bond.max(1);
    }

    /// Returns the configured SVD singular-value cutoff $\epsilon_{\text{cutoff}}$.
    ///
    /// @return Singular-value cutoff.
    pub fn get_svd_cutoff(&self) -> f64 {
        self.svd_cutoff
    }

    /// Returns the current mixed-canonical orthogonality center site index.
    ///
    /// @return Site index in `0..num_qubits` (or `0` when `num_qubits == 0`).
    pub fn get_center(&self) -> usize {
        self.center
    }

    /// Returns an immutable slice of all rank-3 site tensors.
    ///
    /// @return Slice of `MpsSite`.
    pub fn get_sites(&self) -> &[MpsSite] {
        &self.sites
    }

    /// Returns the tracked fidelity lower bound $\prod_t (1 - \epsilon_t^2) \in [0, 1]$.
    ///
    /// @return Multiplicative fidelity lower bound across all SVD truncations.
    pub fn get_fidelity_lower_bound(&self) -> f64 {
        self.fidelity_lower_bound
    }

    /// Returns the largest virtual bond dimension realized across all bonds during execution.
    ///
    /// @return Peak bond dimension $\chi_{\text{peak}} \ge 1$.
    pub fn get_max_bond_reached(&self) -> usize {
        self.max_bond_reached
    }

    /// Returns the number of SVD steps where `max_bond` truncated non-negligible singular values.
    ///
    /// @return Truncation event count.
    pub fn get_truncation_count(&self) -> usize {
        self.truncation_count
    }

    /// Returns the current bond dimension across cut `(bond | bond + 1)`.
    ///
    /// @param bond Bond index in `0..num_qubits - 1`.
    /// @return Virtual bond dimension $\chi_{\text{bond}}$ (or `0` if out of range).
    pub fn get_bond_dim(&self, bond: usize) -> usize {
        self.sites
            .get(bond)
            .map(|s| s.right_dim)
            .unwrap_or(0)
    }

    /// Returns the cached Schmidt spectrum across `bond` (canonicalizing first if dirty).
    ///
    /// @param bond Bond index in `0..num_qubits - 1`.
    /// @return Slice of normalized Schmidt coefficients $\lambda_k$ ($\sum_k \lambda_k^2 = 1$).
    pub fn get_bond_schmidt(&mut self, bond: usize) -> &[f64] {
        if bond + 1 >= self.num_qubits {
            return &[];
        }
        if self.bond_dirty[bond] {
            self.refresh_bond_schmidt(bond);
        }
        &self.bond_schmidt[bond]
    }

    /// Moves the mixed-canonical orthogonality center to `target` using exact Householder QR/LQ sweeps.
    ///
    /// Preserves the represented quantum state identically (zero truncation) while restoring
    /// left-isometry on `0..target` and right-isometry on `target+1..n`.
    ///
    /// @param target Desired orthogonality center site index in `0..num_qubits`.
    pub fn move_center_to(&mut self, target: usize) {
        if self.num_qubits == 0 {
            return;
        }
        let clamped = target.min(self.num_qubits - 1);
        while self.center < clamped {
            self.shift_center_right();
        }
        while self.center > clamped {
            self.shift_center_left();
        }
    }

    /// Applies an arbitrary $2 \times 2$ single-qubit unitary in exact $O(\chi^2)$ time with zero bond growth.
    ///
    /// @param site Target qubit index in `0..num_qubits`.
    /// @param matrix Row-major $2 \times 2$ unitary `[u00, u01, u10, u11]`.
    pub fn apply_single_qubit(&mut self, site: usize, matrix: [Complex; 4]) {
        debug_assert!(site < self.num_qubits);
        let tensor = &mut self.sites[site];
        let chi_l = tensor.left_dim;
        let chi_r = tensor.right_dim;
        let u00 = matrix[0];
        let u01 = matrix[1];
        let u10 = matrix[2];
        let u11 = matrix[3];

        for l in 0..chi_l {
            let off0 = (l * 2) * chi_r;
            let off1 = (l * 2 + 1) * chi_r;
            for r in 0..chi_r {
                let a0 = tensor.data[off0 + r];
                let a1 = tensor.data[off1 + r];
                tensor.data[off0 + r] = u00 * a0 + u01 * a1;
                tensor.data[off1 + r] = u10 * a0 + u11 * a1;
            }
        }
    }

    /// Applies a $4 \times 4$ unitary gate directly on adjacent qubits `(left_site, left_site + 1)`.
    ///
    /// Basis order of `matrix_4x4` is big-endian `(left_site, left_site + 1)`:
    /// `0 -> |00>, 1 -> |01>, 2 -> |10>, 3 -> |11>`.
    /// Moves the canonical center onto the bond so SVD truncation is globally 2-norm optimal,
    /// updates `bond_schmidt[left_site]`, `fidelity_lower_bound`, `max_bond_reached`, and
    /// `truncation_count`.
    ///
    /// @param left_site Left qubit index in `0..num_qubits - 1`.
    /// @param matrix_4x4 Row-major $4 \times 4$ unitary entries.
    /// @return `Ok(())` or `Err(String)` if `left_site + 1 >= num_qubits`.
    pub fn apply_adjacent_two_qubit(
        &mut self,
        left_site: usize,
        matrix_4x4: &[Complex; 16],
    ) -> Result<(), String> {
        if left_site + 1 >= self.num_qubits {
            return Err(format!(
                "Adjacent two-qubit gate on ({}, {}) out of bounds for {}-qubit MPS",
                left_site,
                left_site + 1,
                self.num_qubits
            ));
        }

        // Canonicalize onto the bond: center == left_site or center == left_site + 1 both guarantee
        // exact left-isometry on 0..left_site and exact right-isometry on left_site+2..n.
        if self.center < left_site {
            self.move_center_to(left_site);
        } else if self.center > left_site + 1 {
            self.move_center_to(left_site + 1);
        }

        let chi_l = self.sites[left_site].left_dim;
        let chi_m = self.sites[left_site].right_dim;
        let chi_r = self.sites[left_site + 1].right_dim;
        debug_assert_eq!(chi_m, self.sites[left_site + 1].left_dim);

        let rows = 2 * chi_l;
        let cols = 2 * chi_r;
        let mut theta_mat = vec![Complex::ZERO; rows * cols];

        // Contract A[l, s_l, m] * B[m, s_r, r] and apply gate_4x4 into (2*chi_l) x (2*chi_r).
        let site_a = &self.sites[left_site];
        let site_b = &self.sites[left_site + 1];
        for l in 0..chi_l {
            for r in 0..chi_r {
                let mut t = [Complex::ZERO; 4];
                for s_l in 0..2 {
                    let a_off = (l * 2 + s_l) * chi_m;
                    for s_r in 0..2 {
                        let mut acc = Complex::ZERO;
                        for m in 0..chi_m {
                            let b_val = site_b.data[(m * 2 + s_r) * chi_r + r];
                            acc += site_a.data[a_off + m] * b_val;
                        }
                        t[s_l * 2 + s_r] = acc;
                    }
                }

                for out_idx in 0..4 {
                    let g_off = out_idx * 4;
                    let val = matrix_4x4[g_off] * t[0]
                        + matrix_4x4[g_off + 1] * t[1]
                        + matrix_4x4[g_off + 2] * t[2]
                        + matrix_4x4[g_off + 3] * t[3];
                    let out_l = out_idx >> 1;
                    let out_r = out_idx & 1;
                    let row = l * 2 + out_l;
                    let col = out_r * chi_r + r;
                    theta_mat[row * cols + col] = val;
                }
            }
        }

        // Exact Thin SVD followed by bond-capped truncation and unit-norm renormalization.
        let svd = thin_svd(&theta_mat, rows, cols)?;
        let trunc = svd.truncate(self.max_bond, self.svd_cutoff, true);
        let chi_kept = trunc.kept_rank;

        if trunc.bond_capped {
            self.truncation_count += 1;
        }
        let discarded = trunc.discarded_weight;
        self.fidelity_lower_bound *= (1.0 - discarded).max(0.0);
        if discarded > 1e-24 {
            for dirty in &mut self.bond_dirty {
                *dirty = true;
            }
        }
        self.max_bond_reached = self.max_bond_reached.max(chi_kept);

        // Left site stores left-isometric U of shape (chi_l, 2, chi_kept).
        self.sites[left_site] = MpsSite::from_raw(chi_l, chi_kept, trunc.u);

        // Right site absorbs Sigma * V^dagger of shape (chi_kept, 2, chi_r).
        let mut right_data = vec![Complex::ZERO; chi_kept * cols];
        for k in 0..chi_kept {
            let sigma = trunc.singular_values[k];
            let row_off = k * cols;
            for c in 0..cols {
                right_data[row_off + c] = trunc.vt[row_off + c].scale(sigma);
            }
        }
        self.sites[left_site + 1] = MpsSite::from_raw(chi_kept, chi_r, right_data);
        self.center = left_site + 1;
        self.bond_schmidt[left_site] = trunc.singular_values;
        self.bond_dirty[left_site] = false;

        Ok(())
    }

    /// Applies an arbitrary $4 \times 4$ two-qubit gate to any pair `(q_a, q_b)` with automatic SWAP routing.
    ///
    /// Basis order of `matrix_4x4` is big-endian `(q_a, q_b)`: `00 -> 0, 01 -> 1, 10 -> 2, 11 -> 3`.
    /// When $|q_a - q_b| > 1$, transparently SWAPs the lower qubit along the chain until adjacent,
    /// applies the gate, and SWAPs back.
    ///
    /// @param q_a First qubit index in `0..num_qubits`.
    /// @param q_b Second qubit index in `0..num_qubits` (must differ from `q_a`).
    /// @param matrix_4x4 Row-major $4 \times 4$ unitary matrix in `(q_a, q_b)` order.
    /// @return `Ok(())` or `Err(String)` if indices are invalid or identical.
    pub fn apply_two_qubit(
        &mut self,
        q_a: usize,
        q_b: usize,
        matrix_4x4: &[Complex; 16],
    ) -> Result<(), String> {
        if q_a >= self.num_qubits || q_b >= self.num_qubits {
            return Err(format!(
                "Two-qubit gate on ({}, {}) out of bounds for {}-qubit MPS",
                q_a, q_b, self.num_qubits
            ));
        }
        if q_a == q_b {
            return Err(format!(
                "Two-qubit gate requires distinct qubits, got ({}, {})",
                q_a, q_b
            ));
        }

        if q_a + 1 == q_b {
            return self.apply_adjacent_two_qubit(q_a, matrix_4x4);
        }
        if q_b + 1 == q_a {
            let swapped = swap_two_qubit_gate_order(matrix_4x4);
            return self.apply_adjacent_two_qubit(q_b, &swapped);
        }

        let (lo, hi, eff_gate) = if q_a < q_b {
            (q_a, q_b, *matrix_4x4)
        } else {
            (q_b, q_a, swap_two_qubit_gate_order(matrix_4x4))
        };

        let swap_mat = swap_gate_matrix();
        for site in lo..(hi - 1) {
            self.apply_adjacent_two_qubit(site, &swap_mat)?;
        }
        self.apply_adjacent_two_qubit(hi - 1, &eff_gate)?;
        for site in (lo..(hi - 1)).rev() {
            self.apply_adjacent_two_qubit(site, &swap_mat)?;
        }
        Ok(())
    }

    /// Applies an arbitrary Core Quantum IR `Gate` to this MPS.
    ///
    /// Supports all elementary 1-qubit and 2-qubit gates, Toffoli (`Ccx`) via exact 6-CNOT
    /// Barenco decomposition, non-adjacent `Swap`, and exact synthesis of `StatePrep`/`UnitaryMatrix`.
    ///
    /// @param gate Core Quantum IR `Gate`.
    /// @return `Ok(())` or `Err(String)` on unbound parameters, non-unitary ops, or out-of-bounds qubits.
    pub fn apply_gate(&mut self, gate: &Gate) -> Result<(), String> {
        self.validate_gate_qubits(gate)?;
        match gate {
            Gate::H(q) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(-FRAC_1_SQRT_2, 0.0),
                ],
            ),
            Gate::X(q) => self.apply_single_qubit(
                q.get_index(),
                [Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
            ),
            Gate::Y(q) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::ZERO,
                    Complex::new(0.0, -1.0),
                    Complex::I,
                    Complex::ZERO,
                ],
            ),
            Gate::Z(q) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::ONE,
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::new(-1.0, 0.0),
                ],
            ),
            Gate::S(q) => self.apply_single_qubit(
                q.get_index(),
                [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::I],
            ),
            Gate::Sdg(q) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::ONE,
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::new(0.0, -1.0),
                ],
            ),
            Gate::T(q) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::ONE,
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::from_phase(PI / 4.0),
                ],
            ),
            Gate::Tdg(q) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::ONE,
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::from_phase(-PI / 4.0),
                ],
            ),
            Gate::Phase(q, theta) => self.apply_single_qubit(
                q.get_index(),
                [
                    Complex::ONE,
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::from_phase(*theta),
                ],
            ),
            Gate::Rx(q, theta) => {
                let (s, c) = (theta * 0.5).sin_cos();
                self.apply_single_qubit(
                    q.get_index(),
                    [
                        Complex::new(c, 0.0),
                        Complex::new(0.0, -s),
                        Complex::new(0.0, -s),
                        Complex::new(c, 0.0),
                    ],
                );
            }
            Gate::Ry(q, theta) => {
                let (s, c) = (theta * 0.5).sin_cos();
                self.apply_single_qubit(
                    q.get_index(),
                    [
                        Complex::new(c, 0.0),
                        Complex::new(-s, 0.0),
                        Complex::new(s, 0.0),
                        Complex::new(c, 0.0),
                    ],
                );
            }
            Gate::Rz(q, theta) => {
                let e_neg = Complex::from_phase(-theta * 0.5);
                let e_pos = Complex::from_phase(theta * 0.5);
                self.apply_single_qubit(
                    q.get_index(),
                    [e_neg, Complex::ZERO, Complex::ZERO, e_pos],
                );
            }
            Gate::Cx { control, target } => {
                let cx = cx_gate_matrix();
                self.apply_two_qubit(control.get_index(), target.get_index(), &cx)?;
            }
            Gate::Cz { control, target } => {
                let cz = cphase_gate_matrix(PI);
                self.apply_two_qubit(control.get_index(), target.get_index(), &cz)?;
            }
            Gate::CPhase {
                control,
                target,
                angle,
            } => {
                let cp = cphase_gate_matrix(*angle);
                self.apply_two_qubit(control.get_index(), target.get_index(), &cp)?;
            }
            Gate::Swap(a, b) => {
                let ia = a.get_index();
                let ib = b.get_index();
                if ia != ib {
                    let lo = ia.min(ib);
                    let hi = ia.max(ib);
                    let swap_mat = swap_gate_matrix();
                    for site in lo..hi {
                        self.apply_adjacent_two_qubit(site, &swap_mat)?;
                    }
                    for site in (lo..(hi - 1)).rev() {
                        self.apply_adjacent_two_qubit(site, &swap_mat)?;
                    }
                }
            }
            Gate::Ccx {
                control_a,
                control_b,
                target,
            } => {
                let ca = *control_a;
                let cb = *control_b;
                let tgt = *target;
                if ca == cb || ca == tgt || cb == tgt {
                    return Err(format!(
                        "CCX gate requires three distinct qubits, got ({}, {}, {})",
                        ca, cb, tgt
                    ));
                }
                // Exact 6-CNOT Barenco / Nielsen–Chuang Toffoli decomposition (exact +1 global phase).
                let decomp = [
                    Gate::H(tgt),
                    Gate::Cx {
                        control: cb,
                        target: tgt,
                    },
                    Gate::Tdg(tgt),
                    Gate::Cx {
                        control: ca,
                        target: tgt,
                    },
                    Gate::T(tgt),
                    Gate::Cx {
                        control: cb,
                        target: tgt,
                    },
                    Gate::Tdg(tgt),
                    Gate::Cx {
                        control: ca,
                        target: tgt,
                    },
                    Gate::T(cb),
                    Gate::T(tgt),
                    Gate::H(tgt),
                    Gate::Cx {
                        control: ca,
                        target: cb,
                    },
                    Gate::T(ca),
                    Gate::Tdg(cb),
                    Gate::Cx {
                        control: ca,
                        target: cb,
                    },
                ];
                for sub in &decomp {
                    self.apply_gate(sub)?;
                }
            }
            Gate::StatePrep {
                qubits, amplitudes, ..
            } => {
                let synth = synthesize_state_prep(qubits, amplitudes)?;
                for sub in &synth {
                    self.apply_gate(sub)?;
                }
            }
            Gate::UnitaryMatrix {
                qubits,
                dimension,
                entries,
                ..
            } => {
                let synth = synthesize_unitary_matrix(qubits, *dimension, entries)?;
                for sub in &synth {
                    self.apply_gate(sub)?;
                }
            }
            Gate::RxParam(_, _)
            | Gate::RyParam(_, _)
            | Gate::RzParam(_, _)
            | Gate::PhaseParam(_, _)
            | Gate::CPhaseParam { .. } => {
                return Err(
                    "SimulationError: cannot execute unbound parametric gate on MpsState; bind symbolic parameters first"
                        .to_string(),
                );
            }
            Gate::Channel { label, .. } => {
                return Err(format!(
                    "Cannot execute non-unitary channel '{}' on pure MpsState; use DensityState",
                    label
                ));
            }
            Gate::DensityPrep { label, .. } => {
                return Err(format!(
                    "Cannot execute density-matrix preparation '{}' on pure MpsState; use DensityState",
                    label
                ));
            }
        }
        Ok(())
    }

    /// Executes all static gates of `circuit` sequentially on `self`.
    ///
    /// @param circuit Core Quantum IR static `Circuit`.
    /// @return `Ok(())` or `Err(String)` on invalid or unsupported gate.
    pub fn execute_circuit(&mut self, circuit: &Circuit) -> Result<(), String> {
        if circuit.get_num_qubits() != self.num_qubits {
            return Err(format!(
                "Circuit has {} qubits, expected {}",
                circuit.get_num_qubits(),
                self.num_qubits
            ));
        }
        for gate in circuit.get_gates() {
            self.apply_gate(gate)?;
        }
        Ok(())
    }

    /// Executes structured dynamic IR `Op` instructions (`Gate`, `MeasureBit`, `Reset`, `IfBit`, `WhileBit`).
    ///
    /// @param ops Slice of structured IR `Op` instructions.
    /// @param cbits Mutable classical bit register indexed by `CBitId`.
    /// @param rng Deterministic seeded `Sampler` used for mid-circuit measurement collapses.
    /// @return `Ok(())` or `Err(String)` on invalid operation.
    pub fn execute_dynamic_ops(
        &mut self,
        ops: &[Op],
        cbits: &mut [u8],
        rng: &mut Sampler,
    ) -> Result<(), String> {
        for op in ops {
            match op {
                Op::Gate(gate) => self.apply_gate(gate)?,
                Op::MeasureBit { qubit, target } => {
                    let q = qubit.get_index();
                    if q >= self.num_qubits {
                        return Err(format!(
                            "MeasureBit qubit {} out of bounds for {}-qubit MPS",
                            q, self.num_qubits
                        ));
                    }
                    let bit = self.measure_qubit(q, rng);
                    if let Some(slot) = cbits.get_mut(target.get_index()) {
                        *slot = bit;
                    }
                }
                Op::Reset(qubit) => {
                    let q = qubit.get_index();
                    if q >= self.num_qubits {
                        return Err(format!(
                            "Reset qubit {} out of bounds for {}-qubit MPS",
                            q, self.num_qubits
                        ));
                    }
                    self.reset_qubit(q, rng);
                }
                Op::IfBit {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    if condition.evaluate(cbits) {
                        self.execute_dynamic_ops(then_ops, cbits, rng)?;
                    } else {
                        self.execute_dynamic_ops(else_ops, cbits, rng)?;
                    }
                }
                Op::WhileBit {
                    condition,
                    max_iterations,
                    body,
                } => {
                    let mut iters = 0usize;
                    while condition.evaluate(cbits) && iters < *max_iterations {
                        self.execute_dynamic_ops(body, cbits, rng)?;
                        iters += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Performs an exact projective computational-basis ($Z$) measurement on `site`.
    ///
    /// Moves the canonical center to `site`, computes exact Born probabilities
    /// $p_0 = \|A^{[0]}\|_F^2, p_1 = \|A^{[1]}\|_F^2$, samples an outcome, projects onto the
    /// observed slice, and renormalizes by $1/\sqrt{p_b}$.
    ///
    /// @param site Target qubit index in `0..num_qubits`.
    /// @param rng Deterministic seeded `Sampler`.
    /// @return Measured classical bit `0` or `1`.
    pub fn measure_qubit(&mut self, site: usize, rng: &mut Sampler) -> u8 {
        debug_assert!(site < self.num_qubits);
        self.move_center_to(site);
        let (p0, p1) = self.center_basis_probabilities();
        let total = p0 + p1;
        let u = rng.next_unit_f64();
        let outcome = if p1 <= 1e-15 {
            0u8
        } else if p0 <= 1e-15 {
            1u8
        } else if u < p1 / total {
            1u8
        } else {
            0u8
        };

        let prob = if outcome == 1 { p1 } else { p0 };
        let inv_norm = if prob > 0.0 { 1.0 / prob.sqrt() } else { 0.0 };
        let tensor = &mut self.sites[site];
        let chi_l = tensor.left_dim;
        let chi_r = tensor.right_dim;
        let keep_s = outcome as usize;

        for l in 0..chi_l {
            for s in 0..2 {
                let off = (l * 2 + s) * chi_r;
                if s == keep_s {
                    for r in 0..chi_r {
                        tensor.data[off + r] = tensor.data[off + r].scale(inv_norm);
                    }
                } else {
                    for r in 0..chi_r {
                        tensor.data[off + r] = Complex::ZERO;
                    }
                }
            }
        }

        // Projective measurement can alter entanglement across arbitrary bonds.
        for dirty in &mut self.bond_dirty {
            *dirty = true;
        }
        outcome
    }

    /// Actively resets `site` to $|0\rangle$ by projective measurement followed by conditional $X$.
    ///
    /// @param site Target qubit index in `0..num_qubits`.
    /// @param rng Deterministic seeded `Sampler`.
    pub fn reset_qubit(&mut self, site: usize, rng: &mut Sampler) {
        if self.measure_qubit(site, rng) == 1 {
            self.apply_single_qubit(
                site,
                [Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
            );
        }
    }

    /// Computes exact single-qubit Pauli-$Z$ expectation value $\langle \psi | Z_{\text{site}} | \psi \rangle$ in $O(\chi^2)$.
    ///
    /// Moves the canonical center to `site` and evaluates $\|A^{[0]}\|_F^2 - \|A^{[1]}\|_F^2$.
    ///
    /// @param site Target qubit index in `0..num_qubits`.
    /// @return Expectation value $\langle Z_{\text{site}} \rangle \in [-1.0, 1.0]$.
    pub fn expectation_z(&mut self, site: usize) -> f64 {
        debug_assert!(site < self.num_qubits);
        self.move_center_to(site);
        let (p0, p1) = self.center_basis_probabilities();
        let total = p0 + p1;
        if total > 0.0 {
            ((p0 - p1) / total).clamp(-1.0, 1.0)
        } else {
            0.0
        }
    }

    /// Computes exact $\langle Z_i \rangle$ for every qubit $i \in 0..n$ in one directional canonical sweep.
    ///
    /// @return Vector of length `num_qubits` holding $\langle Z_i \rangle \in [-1.0, 1.0]$.
    pub fn all_z_expectations(&mut self) -> Vec<f64> {
        let n = self.num_qubits;
        if n == 0 {
            return Vec::new();
        }
        let mut out = vec![0.0f64; n];
        // Sweep starting from whichever end is closer to self.center.
        if self.center <= n / 2 {
            for site in 0..n {
                out[site] = self.expectation_z(site);
            }
        } else {
            for site in (0..n).rev() {
                out[site] = self.expectation_z(site);
            }
        }
        out
    }

    /// Computes the exact bipartite von Neumann entanglement entropy $S = -\sum_k \lambda_k^2 \log_2 \lambda_k^2$
    /// across bond cut `(0..=bond | bond+1..n)` in bits.
    ///
    /// Refreshes the bond's Schmidt spectrum via exact canonical SVD if the bond was dirtied by
    /// truncation or mid-circuit measurement.
    ///
    /// @param bond Bond index in `0..num_qubits - 1`.
    /// @return Entanglement entropy $S \ge 0$ in bits.
    pub fn bond_entanglement_entropy(&mut self, bond: usize) -> f64 {
        if bond + 1 >= self.num_qubits {
            return 0.0;
        }
        if self.bond_dirty[bond] {
            self.refresh_bond_schmidt(bond);
        }
        schmidt_von_neumann_entropy(&self.bond_schmidt[bond])
    }

    /// Computes the maximum bipartite entanglement entropy across all $n - 1$ bond cuts in bits.
    ///
    /// @return Peak entanglement entropy $\max_b S_b \ge 0$ in bits.
    pub fn max_entanglement_entropy(&mut self) -> f64 {
        let num_bonds = self.num_qubits.saturating_sub(1);
        let mut max_s = 0.0f64;
        for bond in 0..num_bonds {
            let s = self.bond_entanglement_entropy(bond);
            if s > max_s {
                max_s = s;
            }
        }
        max_s
    }

    /// Draws one exact independent computational-basis bitstring in $O(n \chi^2)$ without modifying the state.
    ///
    /// Canonicalizes once to `center == 0` (right-canonical form) and then performs exact
    /// left-to-right Ferris–Vidal conditional Born-rule sampling using only an $O(\chi)$ boundary vector.
    ///
    /// @param rng Deterministic seeded `Sampler`.
    /// @return Bitstring `Vec<u8>` of length `num_qubits` (`bits[q]` is the measured bit of qubit `q`).
    pub fn sample_bitstring(&mut self, rng: &mut Sampler) -> Vec<u8> {
        if self.num_qubits == 0 {
            return Vec::new();
        }
        if self.center != 0 {
            self.move_center_to(0);
        }
        self.sample_bitstring_right_canonical(rng)
    }

    /// Contracts this MPS into an exact dense `Statevector` for differential verification ($n \le 16$).
    ///
    /// Uses `Statevector`'s little-endian bit convention (`qubit k` maps to bit `k` of the basis index).
    ///
    /// @return `Ok(Statevector)` or `Err(String)` if `num_qubits > MAX_MPS_TO_STATEVECTOR_QUBITS`.
    pub fn to_statevector(&self) -> Result<Statevector, String> {
        if self.num_qubits > MAX_MPS_TO_STATEVECTOR_QUBITS {
            return Err(format!(
                "Cannot contract {}-qubit MPS into dense Statevector (cap is {} qubits)",
                self.num_qubits, MAX_MPS_TO_STATEVECTOR_QUBITS
            ));
        }

        let mut amps = vec![Complex::ONE];
        let mut current_chi = 1usize;

        for (k, site) in self.sites.iter().enumerate() {
            let prev_dim = 1usize << k;
            let chi_l = site.left_dim;
            let chi_r = site.right_dim;
            debug_assert_eq!(chi_l, current_chi);

            let mut next = vec![Complex::ZERO; (prev_dim * 2) * chi_r];
            for prefix in 0..prev_dim {
                let prev_off = prefix * chi_l;
                for s in 0..2 {
                    let new_idx = prefix | (s << k);
                    let dst_off = new_idx * chi_r;
                    for l in 0..chi_l {
                        let a_val = amps[prev_off + l];
                        if a_val == Complex::ZERO {
                            continue;
                        }
                        let site_off = (l * 2 + s) * chi_r;
                        for r in 0..chi_r {
                            next[dst_off + r] += a_val * site.data[site_off + r];
                        }
                    }
                }
            }
            amps = next;
            current_chi = chi_r;
        }

        debug_assert_eq!(current_chi, 1);
        Statevector::from_amplitudes(self.num_qubits, amps)
    }

    /// Shifts the orthogonality center one site to the right (`center -> center + 1`) via thin Householder QR.
    fn shift_center_right(&mut self) {
        let c = self.center;
        debug_assert!(c + 1 < self.num_qubits);

        let chi_l = self.sites[c].left_dim;
        let chi_r = self.sites[c].right_dim;
        let rows = 2 * chi_l;
        let cols = chi_r;

        let qr = thin_householder_qr(&self.sites[c].data, rows, cols);
        let new_bond = qr.rank;

        // Current site becomes left-isometric Q of shape (chi_l, 2, new_bond).
        self.sites[c] = MpsSite::from_raw(chi_l, new_bond, qr.q);

        // Next site absorbs R (new_bond x chi_r) on its left bond.
        let next = &self.sites[c + 1];
        let next_chi_r = next.right_dim;
        let next_cols = 2 * next_chi_r;
        let mut next_data = vec![Complex::ZERO; new_bond * next_cols];

        for i in 0..new_bond {
            let r_off = i * chi_r;
            let dst_off = i * next_cols;
            for m in 0..chi_r {
                let r_im = qr.r[r_off + m];
                if r_im == Complex::ZERO {
                    continue;
                }
                let src_off = m * next_cols;
                for col in 0..next_cols {
                    next_data[dst_off + col] += r_im * next.data[src_off + col];
                }
            }
        }

        self.sites[c + 1] = MpsSite::from_raw(new_bond, next_chi_r, next_data);
        self.center = c + 1;
    }

    /// Shifts the orthogonality center one site to the left (`center -> center - 1`) via thin LQ (= adjoint Householder QR).
    fn shift_center_left(&mut self) {
        let c = self.center;
        debug_assert!(c > 0);

        let chi_l = self.sites[c].left_dim;
        let chi_r = self.sites[c].right_dim;
        let rows = chi_l;
        let cols = 2 * chi_r;

        // Form M^dagger of shape cols x rows and compute M^dagger = Q_tilde R_tilde => M = R_tilde^dagger Q_tilde^dagger.
        let mut adj = vec![Complex::ZERO; cols * rows];
        for r in 0..rows {
            let row_off = r * cols;
            for col in 0..cols {
                adj[col * rows + r] = self.sites[c].data[row_off + col].conj();
            }
        }
        let qr = thin_householder_qr(&adj, cols, rows);
        let new_bond = qr.rank;

        // Current site becomes right-isometric Q = Q_tilde^dagger of shape (new_bond, 2, chi_r).
        let mut q_right = vec![Complex::ZERO; new_bond * cols];
        for k in 0..new_bond {
            for col in 0..cols {
                q_right[k * cols + col] = qr.q[col * new_bond + k].conj();
            }
        }
        self.sites[c] = MpsSite::from_raw(new_bond, chi_r, q_right);

        // Previous site absorbs L = R_tilde^dagger (chi_l x new_bond) on its right bond.
        let prev = &self.sites[c - 1];
        let prev_rows = 2 * prev.left_dim;
        let mut prev_data = vec![Complex::ZERO; prev_rows * new_bond];
        for row in 0..prev_rows {
            let src_off = row * chi_l;
            let dst_off = row * new_bond;
            for k in 0..new_bond {
                let mut acc = Complex::ZERO;
                let r_row_off = k * chi_l;
                for m in 0..chi_l {
                    // L[m, k] = conj(R_tilde[k, m]).
                    acc += prev.data[src_off + m] * qr.r[r_row_off + m].conj();
                }
                prev_data[dst_off + k] = acc;
            }
        }

        self.sites[c - 1] = MpsSite::from_raw(prev.left_dim, new_bond, prev_data);
        self.center = c - 1;
    }

    /// Refreshes the exact Schmidt spectrum on `bond` by canonicalizing to `bond` and taking `thin_svd` of `sites[bond]`.
    ///
    /// @param bond Bond index in `0..num_qubits - 1`.
    fn refresh_bond_schmidt(&mut self, bond: usize) {
        self.move_center_to(bond);
        let chi_l = self.sites[bond].left_dim;
        let chi_r = self.sites[bond].right_dim;
        let rows = 2 * chi_l;
        let cols = chi_r;

        let Ok(svd) = thin_svd(&self.sites[bond].data, rows, cols) else {
            return;
        };
        let rank = svd.rank;
        let norm = svd
            .singular_values
            .iter()
            .map(|&s| s * s)
            .sum::<f64>()
            .sqrt();
        let schmidt: Vec<f64> = if norm > 0.0 {
            svd.singular_values.iter().map(|&s| s / norm).collect()
        } else {
            vec![1.0]
        };

        // Store left-isometric U into sites[bond] and absorb Sigma * V^dagger into sites[bond + 1].
        self.sites[bond] = MpsSite::from_raw(chi_l, rank, svd.u);
        let next = &self.sites[bond + 1];
        let next_chi_r = next.right_dim;
        let next_cols = 2 * next_chi_r;
        let mut next_data = vec![Complex::ZERO; rank * next_cols];
        for k in 0..rank {
            let sigma = svd.singular_values[k];
            let vt_off = k * cols;
            let dst_off = k * next_cols;
            for m in 0..cols {
                let factor = svd.vt[vt_off + m].scale(sigma);
                if factor == Complex::ZERO {
                    continue;
                }
                let src_off = m * next_cols;
                for col in 0..next_cols {
                    next_data[dst_off + col] += factor * next.data[src_off + col];
                }
            }
        }
        self.sites[bond + 1] = MpsSite::from_raw(rank, next_chi_r, next_data);
        self.center = bond + 1;
        self.bond_schmidt[bond] = schmidt;
        self.bond_dirty[bond] = false;
    }

    /// Computes $(p_0, p_1) = (\|A^{[0]}\|_F^2, \|A^{[1]}\|_F^2)$ at the current orthogonality center.
    ///
    /// @return Tuple `(p0, p1)` summing to ~1.0.
    fn center_basis_probabilities(&self) -> (f64, f64) {
        let tensor = &self.sites[self.center];
        let chi_l = tensor.left_dim;
        let chi_r = tensor.right_dim;
        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        for l in 0..chi_l {
            let off0 = (l * 2) * chi_r;
            let off1 = (l * 2 + 1) * chi_r;
            for r in 0..chi_r {
                p0 += tensor.data[off0 + r].norm_sq();
                p1 += tensor.data[off1 + r].norm_sq();
            }
        }
        (p0, p1)
    }

    /// Draws one exact conditional bitstring assuming `self.center == 0` (right-canonical form).
    ///
    /// @param rng Deterministic seeded `Sampler`.
    /// @return Sampled bitstring `Vec<u8>` of length `num_qubits`.
    fn sample_bitstring_right_canonical(&self, rng: &mut Sampler) -> Vec<u8> {
        debug_assert_eq!(self.center, 0);
        let mut bits = Vec::with_capacity(self.num_qubits);
        let mut left_env = vec![Complex::ONE];

        for site in &self.sites {
            let chi_l = site.left_dim;
            let chi_r = site.right_dim;
            debug_assert_eq!(left_env.len(), chi_l);

            let mut v0 = vec![Complex::ZERO; chi_r];
            let mut v1 = vec![Complex::ZERO; chi_r];
            for l in 0..chi_l {
                let lv = left_env[l];
                if lv == Complex::ZERO {
                    continue;
                }
                let off0 = (l * 2) * chi_r;
                let off1 = (l * 2 + 1) * chi_r;
                for r in 0..chi_r {
                    v0[r] += lv * site.data[off0 + r];
                    v1[r] += lv * site.data[off1 + r];
                }
            }

            let p0: f64 = v0.iter().map(|z| z.norm_sq()).sum();
            let p1: f64 = v1.iter().map(|z| z.norm_sq()).sum();
            let total = p0 + p1;
            let u = rng.next_unit_f64();
            let outcome = if p1 <= 1e-15 {
                0u8
            } else if p0 <= 1e-15 {
                1u8
            } else if u < p1 / total {
                1u8
            } else {
                0u8
            };
            bits.push(outcome);

            let (mut chosen, prob) = if outcome == 1 { (v1, p1) } else { (v0, p0) };
            let inv_norm = if prob > 0.0 { 1.0 / prob.sqrt() } else { 0.0 };
            for z in &mut chosen {
                *z = z.scale(inv_norm);
            }
            left_env = chosen;
        }

        bits
    }

    /// Validates that every qubit touched by `gate` lies within `0..self.num_qubits`.
    ///
    /// @param gate IR `Gate` to validate.
    /// @return `Ok(())` or `Err(String)` if any qubit index is out of bounds.
    fn validate_gate_qubits(&self, gate: &Gate) -> Result<(), String> {
        for q in gate.get_qubits() {
            if q.get_index() >= self.num_qubits {
                return Err(format!(
                    "Qubit {} out of bounds for {}-qubit MpsState",
                    q, self.num_qubits
                ));
            }
        }
        Ok(())
    }
}

/// Readout histogram produced by multi-shot MPS tensor-network simulation.
#[derive(Debug, Clone)]
pub struct MpsReadoutSummary {
    name: String,
    num_qubits: usize,
    counts: BTreeMap<String, usize>,
    most_likely_bitstring: String,
    most_likely_probability: f64,
}

impl MpsReadoutSummary {
    /// Returns the readout variable or label name.
    ///
    /// @return Readout name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the number of qubits measured in this readout.
    ///
    /// @return Qubit width.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns observed bitstring counts keyed by MSB-first binary string.
    ///
    /// @return Reference to `BTreeMap<String, usize>`.
    pub fn get_counts(&self) -> &BTreeMap<String, usize> {
        &self.counts
    }

    /// Returns the most frequently sampled bitstring.
    ///
    /// @return Bitstring slice.
    pub fn get_most_likely_bitstring(&self) -> &str {
        &self.most_likely_bitstring
    }

    /// Returns the empirical frequency of the most frequently sampled bitstring.
    ///
    /// @return Empirical probability in `[0.0, 1.0]`.
    pub fn get_most_likely_probability(&self) -> f64 {
        self.most_likely_probability
    }
}

/// Complete report emitted by Matrix Product State tensor-network simulation.
#[derive(Debug, Clone)]
pub struct MpsSimulationReport {
    num_qubits: usize,
    max_bond_config: usize,
    max_bond_reached: usize,
    truncation_count: usize,
    fidelity_lower_bound: f64,
    max_entanglement_entropy: f64,
    z_expectations: Vec<f64>,
    gate_count: usize,
    depth: usize,
    shots: usize,
    seed: u64,
    is_dynamic: bool,
    readouts: Vec<MpsReadoutSummary>,
    warnings: Vec<String>,
}

impl MpsSimulationReport {
    /// Returns the number of simulated qubits.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the configured maximum bond dimension $\chi_{\max}$.
    ///
    /// @return Configured bond cap.
    pub fn get_max_bond_config(&self) -> usize {
        self.max_bond_config
    }

    /// Returns the peak virtual bond dimension reached across all bonds.
    ///
    /// @return Peak bond dimension $\chi_{\text{peak}}$.
    pub fn get_max_bond_reached(&self) -> usize {
        self.max_bond_reached
    }

    /// Returns the number of SVD truncation events where `max_bond` capped entanglement.
    ///
    /// @return Truncation event count.
    pub fn get_truncation_count(&self) -> usize {
        self.truncation_count
    }

    /// Returns the tracked fidelity lower bound $\prod_t (1 - \epsilon_t^2) \in [0, 1]$.
    ///
    /// @return Fidelity lower bound.
    pub fn get_fidelity_lower_bound(&self) -> f64 {
        self.fidelity_lower_bound
    }

    /// Returns the peak bipartite von Neumann entanglement entropy across all bond cuts in bits.
    ///
    /// @return Maximum entanglement entropy in bits.
    pub fn get_max_entanglement_entropy(&self) -> f64 {
        self.max_entanglement_entropy
    }

    /// Returns single-qubit Pauli-$Z$ expectation values $\langle Z_i \rangle$ for all qubits $0..n$.
    ///
    /// @return Slice of `f64` expectation values in `[-1.0, 1.0]`.
    pub fn get_z_expectations(&self) -> &[f64] {
        &self.z_expectations
    }

    /// Returns total gate count of the simulated circuit.
    ///
    /// @return Gate count.
    pub fn get_gate_count(&self) -> usize {
        self.gate_count
    }

    /// Returns circuit depth in instruction layers.
    ///
    /// @return Circuit depth.
    pub fn get_depth(&self) -> usize {
        self.depth
    }

    /// Returns the number of sampled shots.
    ///
    /// @return Shot count.
    pub fn get_shots(&self) -> usize {
        self.shots
    }

    /// Returns the deterministic PRNG seed used.
    ///
    /// @return 64-bit seed.
    pub fn get_seed(&self) -> u64 {
        self.seed
    }

    /// Returns `true` if the circuit contained dynamic mid-circuit operations.
    ///
    /// @return Dynamic circuit flag.
    pub fn is_dynamic(&self) -> bool {
        self.is_dynamic
    }

    /// Returns all sampled readout histograms.
    ///
    /// @return Slice of `MpsReadoutSummary`.
    pub fn get_readouts(&self) -> &[MpsReadoutSummary] {
        &self.readouts
    }

    /// Returns any fidelity or truncation warnings generated during simulation.
    ///
    /// @return Slice of human-readable warning strings.
    pub fn get_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Serializes this MPS simulation report into a compact JSON object string.
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        let z_json: Vec<String> = self
            .z_expectations
            .iter()
            .map(|z| format!("{:.10}", z))
            .collect();

        let mut readouts_json = Vec::with_capacity(self.readouts.len());
        for ro in &self.readouts {
            let counts_json: Vec<String> = ro
                .counts
                .iter()
                .map(|(bits, cnt)| format!("\"{}\":{}", bits, cnt))
                .collect();
            readouts_json.push(format!(
                "{{\"name\":\"{}\",\"numQubits\":{},\"mostLikelyBitstring\":\"{}\",\"mostLikelyProbability\":{:.8},\"counts\":{{{}}}}}",
                escape_json_str(&ro.name),
                ro.num_qubits,
                ro.most_likely_bitstring,
                ro.most_likely_probability,
                counts_json.join(",")
            ));
        }

        let warnings_json: Vec<String> = self
            .warnings
            .iter()
            .map(|w| format!("\"{}\"", escape_json_str(w)))
            .collect();

        format!(
            "{{\"backend\":\"mps_tensor_network\",\"numQubits\":{},\"maxBondConfig\":{},\"maxBondReached\":{},\"truncationCount\":{},\"fidelityLowerBound\":{:.12},\"maxEntanglementEntropy\":{:.10},\"zExpectations\":[{}],\"gateCount\":{},\"depth\":{},\"shots\":{},\"seed\":{},\"isDynamic\":{},\"readouts\":[{}],\"warnings\":[{}]}}",
            self.num_qubits,
            self.max_bond_config,
            self.max_bond_reached,
            self.truncation_count,
            self.fidelity_lower_bound,
            self.max_entanglement_entropy,
            z_json.join(","),
            self.gate_count,
            self.depth,
            self.shots,
            self.seed,
            self.is_dynamic,
            readouts_json.join(","),
            warnings_json.join(",")
        )
    }
}

/// Simulates a static or dynamic `circuit` using the canonical MPS tensor-network backend.
///
/// Static circuits build the MPS once, compute exact $\langle Z_i \rangle$ and entanglement entropy,
/// and draw `shots` exact independent Ferris–Vidal bitstrings in $O(n \chi^2)$ per shot. Dynamic
/// circuits simulate `shots` independent projective MPS trajectories with mid-circuit feedback.
///
/// @param circuit Core Quantum IR `Circuit` (bound, pure or dynamic).
/// @param max_bond Maximum allowed virtual bond dimension $\chi_{\max} \ge 1$.
/// @param svd_cutoff Singular value truncation threshold $\epsilon_{\text{cutoff}} \ge 0$.
/// @param shots Number of measurement shots to sample.
/// @param seed Deterministic PRNG seed.
/// @return `Ok(MpsSimulationReport)` or `Err(String)` on validation or execution failure.
pub fn run_mps_simulation(
    circuit: &Circuit,
    max_bond: usize,
    svd_cutoff: f64,
    shots: usize,
    seed: u64,
) -> Result<MpsSimulationReport, String> {
    let config = MpsConfig::new(max_bond, svd_cutoff)?;
    if circuit.is_parametric() {
        return Err(
            "SimulationError: cannot simulate unbound parametric circuit on MPS backend; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                .to_string(),
        );
    }
    if circuit.is_noisy() {
        return Err(
            "Circuit contains non-unitary channels and cannot be executed on the pure MPS simulator; use DensityState"
                .to_string(),
        );
    }

    let num_qubits = circuit.get_num_qubits();
    let is_dynamic = circuit.is_dynamic();
    let mut rng = Sampler::from_seed(seed);

    let all_qubits: Vec<QubitId> = (0..num_qubits).map(QubitId::new).collect();
    let readout_specs: Vec<(String, Vec<QubitId>)> = if circuit.get_readouts().is_empty() {
        vec![("all".to_string(), all_qubits)]
    } else {
        circuit
            .get_readouts()
            .iter()
            .map(|r| (r.get_name().to_string(), r.get_qubits().to_vec()))
            .collect()
    };

    let mut histograms: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); readout_specs.len()];
    let max_bond_reached: usize;
    let truncation_count: usize;
    let fidelity_lower_bound: f64;
    let max_entanglement_entropy: f64;
    let z_expectations: Vec<f64>;

    if !is_dynamic {
        let mut mps = MpsState::new(num_qubits, config.max_bond, config.svd_cutoff);
        mps.execute_circuit(circuit)?;

        z_expectations = mps.all_z_expectations();
        max_entanglement_entropy = mps.max_entanglement_entropy();
        max_bond_reached = mps.get_max_bond_reached();
        truncation_count = mps.get_truncation_count();
        fidelity_lower_bound = mps.get_fidelity_lower_bound();

        mps.move_center_to(0);
        for _ in 0..shots {
            let bits = mps.sample_bitstring_right_canonical(&mut rng);
            for (idx, (_, qubits)) in readout_specs.iter().enumerate() {
                let key = format_msb_bitstring(&bits, qubits);
                *histograms[idx].entry(key).or_insert(0) += 1;
            }
        }
    } else {
        let num_trajectories = shots.max(1);
        let mut worst_fidelity = 1.0f64;
        let mut peak_bond = 1usize;
        let mut total_truncations = 0usize;
        let mut peak_entropy = 0.0f64;
        let mut z_sum = vec![0.0f64; num_qubits];

        for traj in 0..num_trajectories {
            let mut mps = MpsState::new(num_qubits, config.max_bond, config.svd_cutoff);
            let mut cbits = vec![0u8; circuit.get_num_cbits()];
            mps.execute_dynamic_ops(circuit.get_ops(), &mut cbits, &mut rng)?;

            worst_fidelity = worst_fidelity.min(mps.get_fidelity_lower_bound());
            peak_bond = peak_bond.max(mps.get_max_bond_reached());
            total_truncations += mps.get_truncation_count();
            peak_entropy = peak_entropy.max(mps.max_entanglement_entropy());

            let traj_z = mps.all_z_expectations();
            for (dst, &val) in z_sum.iter_mut().zip(traj_z.iter()) {
                *dst += val;
            }

            if traj < shots {
                let bits = mps.sample_bitstring(&mut rng);
                for (idx, (_, qubits)) in readout_specs.iter().enumerate() {
                    let key = format_msb_bitstring(&bits, qubits);
                    *histograms[idx].entry(key).or_insert(0) += 1;
                }
            }
        }

        let inv_traj = 1.0 / (num_trajectories as f64);
        z_expectations = z_sum.into_iter().map(|s| s * inv_traj).collect();
        max_bond_reached = peak_bond;
        truncation_count = total_truncations;
        fidelity_lower_bound = worst_fidelity;
        max_entanglement_entropy = peak_entropy;
    }

    let inv_shots = if shots > 0 { 1.0 / (shots as f64) } else { 0.0 };
    let mut readouts = Vec::with_capacity(readout_specs.len());
    for ((name, qubits), counts) in readout_specs.into_iter().zip(histograms.into_iter()) {
        let width = qubits.len();
        let (most_likely_bitstring, best_count) = counts
            .iter()
            .max_by(|(b1, c1), (b2, c2)| c1.cmp(c2).then_with(|| b2.cmp(b1)))
            .map(|(b, &c)| (b.clone(), c))
            .unwrap_or_else(|| ("0".repeat(width), 0));
        readouts.push(MpsReadoutSummary {
            name,
            num_qubits: width,
            counts,
            most_likely_bitstring,
            most_likely_probability: (best_count as f64) * inv_shots,
        });
    }

    let mut warnings = Vec::new();
    if fidelity_lower_bound < FIDELITY_WARNING_THRESHOLD {
        warnings.push(format!(
            "Bond dimension cap chi={} truncated significant entanglement (fidelity lower bound = {:.6}, truncations = {})",
            config.max_bond, fidelity_lower_bound, truncation_count
        ));
    }

    Ok(MpsSimulationReport {
        num_qubits,
        max_bond_config: config.max_bond,
        max_bond_reached,
        truncation_count,
        fidelity_lower_bound,
        max_entanglement_entropy,
        z_expectations,
        gate_count: circuit.get_gates().len(),
        depth: circuit.compute_depth(),
        shots,
        seed,
        is_dynamic,
        readouts,
        warnings,
    })
}

/// Computes bipartite von Neumann entropy $S = -\sum_k \lambda_k^2 \log_2 \lambda_k^2$ in bits.
///
/// @param schmidt Normalized Schmidt coefficients $\lambda_k$.
/// @return Non-negative entropy $S \ge 0$ in bits.
fn schmidt_von_neumann_entropy(schmidt: &[f64]) -> f64 {
    let mut entropy = 0.0f64;
    for &lambda in schmidt {
        let p = lambda * lambda;
        if p > 1e-15 {
            entropy -= p * p.log2();
        }
    }
    entropy.max(0.0)
}

/// Formats an MSB-first binary string (`qubits[k-1]..qubits[0]`) from a full-register bit slice.
///
/// @param all_bits Measured bits indexed by qubit ID (`0..n`).
/// @param qubits Ordered readout qubits (`qubits[0]` is LSB).
/// @return Binary string of `'0'` and `'1'` characters.
fn format_msb_bitstring(all_bits: &[u8], qubits: &[QubitId]) -> String {
    let mut out = String::with_capacity(qubits.len());
    for q in qubits.iter().rev() {
        let bit = all_bits.get(q.get_index()).copied().unwrap_or(0);
        out.push(if bit != 0 { '1' } else { '0' });
    }
    out
}

/// Returns the $4 \times 4$ `CX(control, target)` matrix in `(control, target)` basis order.
///
/// @return Row-major $4 \times 4$ unitary entries.
fn cx_gate_matrix() -> [Complex; 16] {
    [
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
    ]
}

/// Returns the $4 \times 4$ diagonal `CPhase(angle)` matrix $\text{diag}(1, 1, 1, e^{i\theta})$.
///
/// @param angle Controlled-phase angle $\theta$ in radians.
/// @return Row-major $4 \times 4$ unitary entries.
fn cphase_gate_matrix(angle: f64) -> [Complex; 16] {
    [
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::from_phase(angle),
    ]
}

/// Returns the $4 \times 4$ `SWAP` matrix exchanging $|01\rangle \leftrightarrow |10\rangle$.
///
/// @return Row-major $4 \times 4$ unitary entries.
fn swap_gate_matrix() -> [Complex; 16] {
    [
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
    ]
}

/// Permutes a $4 \times 4$ two-qubit gate matrix from `(q_a, q_b)` order into `(q_b, q_a)` order.
///
/// Conjugates `matrix` by `SWAP`, exchanging basis states $|01\rangle \leftrightarrow |10\rangle$.
///
/// @param matrix Row-major $4 \times 4$ unitary in `(q_a, q_b)` order.
/// @return Row-major $4 \times 4$ unitary in `(q_b, q_a)` order.
fn swap_two_qubit_gate_order(matrix: &[Complex; 16]) -> [Complex; 16] {
    const PERM: [usize; 4] = [0, 2, 1, 3];
    let mut out = [Complex::ZERO; 16];
    for r in 0..4 {
        for c in 0..4 {
            out[r * 4 + c] = matrix[PERM[r] * 4 + PERM[c]];
        }
    }
    out
}

/// Escapes special JSON characters in a string literal.
///
/// @param raw Unescaped string slice.
/// @return JSON-safe escaped string.
fn escape_json_str(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}
