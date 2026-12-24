//! Dense complex matrix algebra and Hermitian Jacobi eigendecomposition.
//!
//! Provides zero-dependency linear algebra backing density matrices, partial
//! traces, partial transposes, Choi–Jamiołkowski operators, Stinespring
//! isometries, matrix square roots, and von Neumann entropy calculations.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends simulator::complex

use crate::simulator::complex::Complex;

/// Convergence tolerance for off-diagonal elements in Hermitian Jacobi diagonalization.
const JACOBI_EPSILON: f64 = 1e-14;

/// Maximum Jacobi sweep multiplier (`MAX_SWEEP_FACTOR * dim * dim` rotations).
const MAX_JACOBI_SWEEPS: usize = 100;

/// Dense row-major complex matrix of shape `rows x cols`.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    entries: Vec<Complex>,
}

/// Result of diagonalizing a Hermitian matrix $H = U \operatorname{diag}(\lambda_i) U^\dagger$.
///
/// Eigenvalues are sorted in descending order alongside their corresponding column eigenvectors.
#[derive(Debug, Clone)]
pub struct EigenSpectrum {
    eigenvalues: Vec<f64>,
    eigenvectors: Matrix,
}

impl EigenSpectrum {
    /// Returns eigenvalues sorted in descending real order.
    ///
    /// @return Slice of real eigenvalues $\lambda_0 \ge \lambda_1 \ge \dots \ge \lambda_{d-1}$.
    pub fn get_eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// Returns the unitary matrix $U$ whose columns are normalized eigenvectors matching `eigenvalues`.
    ///
    /// @return Reference to unitary eigenvector `Matrix`.
    pub fn get_eigenvectors(&self) -> &Matrix {
        &self.eigenvectors
    }

    /// Extracts column `index` as an owned vector of complex entries.
    ///
    /// @param index Zero-based eigenpair index.
    /// @return Normalized eigenvector $|v_{\text{index}}\rangle$.
    pub fn get_eigenvector_column(&self, index: usize) -> Vec<Complex> {
        let dim = self.eigenvectors.get_rows();
        (0..dim)
            .map(|r| self.eigenvectors.get(r, index))
            .collect()
    }
}

impl Matrix {
    /// Creates an all-zero matrix of shape `rows x cols`.
    ///
    /// @param rows Row count.
    /// @param cols Column count.
    /// @return Zero `Matrix`.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            entries: vec![Complex::ZERO; rows * cols],
        }
    }

    /// Creates the $d \times d$ identity matrix $I_d$.
    ///
    /// @param dim Matrix dimension $d$.
    /// @return Identity `Matrix`.
    pub fn identity(dim: usize) -> Self {
        let mut mat = Self::zeros(dim, dim);
        for i in 0..dim {
            mat.set(i, i, Complex::ONE);
        }
        mat
    }

    /// Constructs a matrix from a flat row-major vector after validating length.
    ///
    /// @param rows Row count.
    /// @param cols Column count.
    /// @param entries Row-major complex entries of length `rows * cols`.
    /// @return `Ok(Matrix)` or `Err(String)` if dimensions do not match entry count.
    pub fn from_entries(rows: usize, cols: usize, entries: Vec<Complex>) -> Result<Self, String> {
        if entries.len() != rows * cols {
            return Err(format!(
                "Matrix entry count mismatch: expected {}x{} = {}, got {}",
                rows,
                cols,
                rows * cols,
                entries.len()
            ));
        }
        Ok(Self {
            rows,
            cols,
            entries,
        })
    }

    /// Constructs the outer product $|u\rangle\langle v|$ of two complex column vectors.
    ///
    /// @param ket Column vector $|u\rangle$ of length $m$.
    /// @param bra_ket Column vector $|v\rangle$ of length $n$ (conjugated internally).
    /// @return $m \times n$ rank-1 `Matrix`.
    pub fn outer_product(ket: &[Complex], bra_ket: &[Complex]) -> Self {
        let rows = ket.len();
        let cols = bra_ket.len();
        let mut out = Self::zeros(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                out.set(r, c, ket[r] * bra_ket[c].conj());
            }
        }
        out
    }

    /// Returns row count.
    ///
    /// @return Number of rows.
    pub fn get_rows(&self) -> usize {
        self.rows
    }

    /// Returns column count.
    ///
    /// @return Number of columns.
    pub fn get_cols(&self) -> usize {
        self.cols
    }

    /// Returns immutable slice of flat row-major entries.
    ///
    /// @return Slice of `Complex` entries.
    pub fn get_entries(&self) -> &[Complex] {
        &self.entries
    }

    /// Returns the entry at `(row, col)`.
    ///
    /// @param row Zero-based row index.
    /// @param col Zero-based column index.
    /// @return Copy of `Complex` at `(row, col)`.
    #[inline]
    pub fn get(&self, row: usize, col: usize) -> Complex {
        self.entries[row * self.cols + col]
    }

    /// Overwrites the entry at `(row, col)`.
    ///
    /// Side effect: mutates `self.entries` in-place.
    ///
    /// @param row Zero-based row index.
    /// @param col Zero-based column index.
    /// @param value New complex value.
    #[inline]
    pub fn set(&mut self, row: usize, col: usize, value: Complex) {
        self.entries[row * self.cols + col] = value;
    }

    /// Adds two matrices of identical dimensions.
    ///
    /// @param other Right-hand matrix.
    /// @return `Ok(self + other)` or `Err(String)` on shape mismatch.
    pub fn add(&self, other: &Self) -> Result<Self, String> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(format!(
                "Cannot add {}x{} and {}x{} matrices",
                self.rows, self.cols, other.rows, other.cols
            ));
        }
        let entries = self
            .entries
            .iter()
            .zip(other.entries.iter())
            .map(|(&a, &b)| a + b)
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            entries,
        })
    }

    /// Subtracts `other` from `self`.
    ///
    /// @param other Matrix to subtract.
    /// @return `Ok(self - other)` or `Err(String)` on shape mismatch.
    pub fn sub(&self, other: &Self) -> Result<Self, String> {
        if self.rows != other.rows || self.cols != other.cols {
            return Err(format!(
                "Cannot subtract {}x{} and {}x{} matrices",
                self.rows, self.cols, other.rows, other.cols
            ));
        }
        let entries = self
            .entries
            .iter()
            .zip(other.entries.iter())
            .map(|(&a, &b)| a - b)
            .collect();
        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            entries,
        })
    }

    /// Multiplies every entry by a complex scalar `scalar`.
    ///
    /// @param scalar Complex multiplier.
    /// @return Scaled `Matrix`.
    pub fn scale(&self, scalar: Complex) -> Self {
        let entries = self.entries.iter().map(|&x| x * scalar).collect();
        Self {
            rows: self.rows,
            cols: self.cols,
            entries,
        }
    }

    /// Computes standard matrix multiplication `self * other`.
    ///
    /// @param other Right-hand matrix with `other.rows == self.cols`.
    /// @return `Ok(product)` or `Err(String)` on dimension mismatch.
    pub fn mul(&self, other: &Self) -> Result<Self, String> {
        if self.cols != other.rows {
            return Err(format!(
                "Cannot multiply {}x{} matrix by {}x{} matrix",
                self.rows, self.cols, other.rows, other.cols
            ));
        }
        let mut out = Self::zeros(self.rows, other.cols);
        for r in 0..self.rows {
            for k in 0..self.cols {
                let a = self.get(r, k);
                if a == Complex::ZERO {
                    continue;
                }
                for c in 0..other.cols {
                    let cur = out.get(r, c);
                    out.set(r, c, cur + a * other.get(k, c));
                }
            }
        }
        Ok(out)
    }

    /// Returns the conjugate transpose (Hermitian adjoint) $A^\dagger$.
    ///
    /// @return `cols x rows` adjoint `Matrix`.
    pub fn dagger(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c).conj());
            }
        }
        out
    }

    /// Returns the entrywise complex conjugate $A^*$ without transposing.
    ///
    /// @return Conjugated `Matrix`.
    pub fn conjugate(&self) -> Self {
        let entries = self.entries.iter().map(|&x| x.conj()).collect();
        Self {
            rows: self.rows,
            cols: self.cols,
            entries,
        }
    }

    /// Returns the Kronecker (tensor) product $A \otimes B$.
    ///
    /// @param other Right-hand tensor factor $B$.
    /// @return `(self.rows * other.rows) x (self.cols * other.cols)` tensor product `Matrix`.
    pub fn tensor(&self, other: &Self) -> Self {
        let rows = self.rows * other.rows;
        let cols = self.cols * other.cols;
        let mut out = Self::zeros(rows, cols);
        for r1 in 0..self.rows {
            for c1 in 0..self.cols {
                let a = self.get(r1, c1);
                if a == Complex::ZERO {
                    continue;
                }
                for r2 in 0..other.rows {
                    for c2 in 0..other.cols {
                        out.set(r1 * other.rows + r2, c1 * other.cols + c2, a * other.get(r2, c2));
                    }
                }
            }
        }
        out
    }

    /// Computes the trace $\operatorname{Tr}(A) = \sum_i A_{ii}$ of a square matrix.
    ///
    /// @return `Ok(Complex)` trace or `Err(String)` if non-square.
    pub fn trace(&self) -> Result<Complex, String> {
        if self.rows != self.cols {
            return Err(format!(
                "Trace requires a square matrix, got {}x{}",
                self.rows, self.cols
            ));
        }
        let mut sum = Complex::ZERO;
        for i in 0..self.rows {
            sum += self.get(i, i);
        }
        Ok(sum)
    }

    /// Computes the Frobenius norm $\|A\|_F = \sqrt{\sum_{i,j} |A_{ij}|^2}$.
    ///
    /// @return Non-negative Frobenius norm.
    pub fn frobenius_norm(&self) -> f64 {
        self.entries.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt()
    }

    /// Tests whether `self` equals `other` entrywise within `tolerance`.
    ///
    /// @param other Comparison matrix.
    /// @param tolerance Maximum allowed Frobenius distance $\|A - B\|_F$.
    /// @return `true` if shapes match and $\|A - B\|_F \le \text{tolerance}$.
    pub fn approx_eq(&self, other: &Self, tolerance: f64) -> bool {
        if self.rows != other.rows || self.cols != other.cols {
            return false;
        }
        self.sub(other)
            .is_ok_and(|diff| diff.frobenius_norm() <= tolerance)
    }

    /// Checks whether `self` is Hermitian ($A = A^\dagger$) within `tolerance`.
    ///
    /// @param tolerance Maximum entrywise deviation.
    /// @return `true` if square and Hermitian.
    pub fn is_hermitian(&self, tolerance: f64) -> bool {
        if self.rows != self.cols {
            return false;
        }
        for r in 0..self.rows {
            if self.get(r, r).get_im().abs() > tolerance {
                return false;
            }
            for c in (r + 1)..self.cols {
                let diff = self.get(r, c) - self.get(c, r).conj();
                if diff.norm_sq().sqrt() > tolerance {
                    return false;
                }
            }
        }
        true
    }

    /// Computes the partial trace over the second subsystem $B$ of a bipartite matrix on $\mathcal{H}_A \otimes \mathcal{H}_B$.
    ///
    /// Computes $\operatorname{Tr}_B(M) = \sum_{j=0}^{d_B - 1} (I_A \otimes \langle j|) M (I_A \otimes |j\rangle)$.
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of traced-out subsystem $B$.
    /// @return `Ok(Matrix)` of shape `dim_a x dim_a`, or `Err(String)` on shape mismatch.
    pub fn partial_trace_b(&self, dim_a: usize, dim_b: usize) -> Result<Self, String> {
        let total = dim_a * dim_b;
        if self.rows != total || self.cols != total {
            return Err(format!(
                "partial_trace_b expected {}x{} matrix for dims ({}, {}), got {}x{}",
                total, total, dim_a, dim_b, self.rows, self.cols
            ));
        }
        let mut reduced = Self::zeros(dim_a, dim_a);
        for ia in 0..dim_a {
            for ka in 0..dim_a {
                let mut sum = Complex::ZERO;
                for jb in 0..dim_b {
                    sum += self.get(ia * dim_b + jb, ka * dim_b + jb);
                }
                reduced.set(ia, ka, sum);
            }
        }
        Ok(reduced)
    }

    /// Computes the partial trace over the first subsystem $A$ of a bipartite matrix on $\mathcal{H}_A \otimes \mathcal{H}_B$.
    ///
    /// Computes $\operatorname{Tr}_A(M) = \sum_{i=0}^{d_A - 1} (\langle i| \otimes I_B) M (|i\rangle \otimes I_B)$.
    ///
    /// @param dim_a Dimension of traced-out subsystem $A$.
    /// @param dim_b Dimension of surviving subsystem $B$.
    /// @return `Ok(Matrix)` of shape `dim_b x dim_b`, or `Err(String)` on shape mismatch.
    pub fn partial_trace_a(&self, dim_a: usize, dim_b: usize) -> Result<Self, String> {
        let total = dim_a * dim_b;
        if self.rows != total || self.cols != total {
            return Err(format!(
                "partial_trace_a expected {}x{} matrix for dims ({}, {}), got {}x{}",
                total, total, dim_a, dim_b, self.rows, self.cols
            ));
        }
        let mut reduced = Self::zeros(dim_b, dim_b);
        for ib in 0..dim_b {
            for kb in 0..dim_b {
                let mut sum = Complex::ZERO;
                for ja in 0..dim_a {
                    sum += self.get(ja * dim_b + ib, ja * dim_b + kb);
                }
                reduced.set(ib, kb, sum);
            }
        }
        Ok(reduced)
    }

    /// Computes the partial transpose $M^{T_B} = (\mathbb{1}_A \otimes T)(M)$ over subsystem $B$.
    ///
    /// Swaps indices $j \leftrightarrow l$ in $\sum_{ijkl} \gamma_{ijkl} |i, j\rangle\langle k, l|$.
    ///
    /// @param dim_a Dimension of subsystem $A$.
    /// @param dim_b Dimension of transposed subsystem $B$.
    /// @return `Ok(Matrix)` representing $M^{T_B}$, or `Err(String)` on shape mismatch.
    pub fn partial_transpose_b(&self, dim_a: usize, dim_b: usize) -> Result<Self, String> {
        let total = dim_a * dim_b;
        if self.rows != total || self.cols != total {
            return Err(format!(
                "partial_transpose_b expected {}x{} matrix for dims ({}, {}), got {}x{}",
                total, total, dim_a, dim_b, self.rows, self.cols
            ));
        }
        let mut out = Self::zeros(total, total);
        for ia in 0..dim_a {
            for ka in 0..dim_a {
                for jb in 0..dim_b {
                    for lb in 0..dim_b {
                        let val = self.get(ia * dim_b + jb, ka * dim_b + lb);
                        out.set(ia * dim_b + lb, ka * dim_b + jb, val);
                    }
                }
            }
        }
        Ok(out)
    }

    /// Diagonalizes a Hermitian matrix $H = U \operatorname{diag}(\lambda_i) U^\dagger$ via cyclic complex Jacobi rotations.
    ///
    /// Symmetrizes $\frac{1}{2}(H + H^\dagger)$ before diagonalization to eliminate floating-point drift,
    /// then applies unitary $2 \times 2$ complex Givens-Jacobi annihilations until all off-diagonal
    /// magnitudes fall below `JACOBI_EPSILON`.
    ///
    /// @return `Ok(EigenSpectrum)` with sorted descending real eigenvalues and unitary eigenvectors,
    ///         or `Err(String)` if the matrix is non-square or non-Hermitian.
    pub fn hermitian_eigen(&self) -> Result<EigenSpectrum, String> {
        if !self.is_hermitian(1e-7) {
            return Err("hermitian_eigen requires a square Hermitian matrix".to_string());
        }
        let n = self.rows;
        if n == 0 {
            return Ok(EigenSpectrum {
                eigenvalues: Vec::new(),
                eigenvectors: Self::zeros(0, 0),
            });
        }

        // Enforce exact Hermiticity: A = (H + H^dagger) / 2.
        let mut a = Self::zeros(n, n);
        for r in 0..n {
            a.set(r, r, Complex::new(self.get(r, r).get_re(), 0.0));
            for c in (r + 1)..n {
                let avg = (self.get(r, c) + self.get(c, r).conj()).scale(0.5);
                a.set(r, c, avg);
                a.set(c, r, avg.conj());
            }
        }
        let mut u = Self::identity(n);

        if n > 1 {
            let max_sweeps = MAX_JACOBI_SWEEPS;
            for _ in 0..max_sweeps {
                let mut max_off = 0.0f64;
                for p in 0..n {
                    for q in (p + 1)..n {
                        let apq = a.get(p, q);
                        let mag = apq.norm_sq().sqrt();
                        if mag > max_off {
                            max_off = mag;
                        }
                        if mag <= JACOBI_EPSILON {
                            continue;
                        }
                        apply_hermitian_jacobi_rotation(&mut a, &mut u, p, q, apq, mag);
                    }
                }
                if max_off <= JACOBI_EPSILON {
                    break;
                }
            }
        }

        // Sort eigenpairs in descending order of real eigenvalue.
        let mut pairs: Vec<(f64, usize)> = (0..n).map(|i| (a.get(i, i).get_re(), i)).collect();
        pairs.sort_by(|(lhs, _), (rhs, _)| rhs.total_cmp(lhs));

        let mut eigenvalues = Vec::with_capacity(n);
        let mut sorted_vecs = Self::zeros(n, n);
        for (new_col, &(val, old_col)) in pairs.iter().enumerate() {
            eigenvalues.push(val);
            for row in 0..n {
                sorted_vecs.set(row, new_col, u.get(row, old_col));
            }
        }

        Ok(EigenSpectrum {
            eigenvalues,
            eigenvectors: sorted_vecs,
        })
    }

    /// Computes the unique positive semidefinite matrix square root $\sqrt{A}$ for $A \ge 0$.
    ///
    /// @return `Ok(Matrix)` representing $\sqrt{A}$, or `Err(String)` if $A$ has a significantly negative eigenvalue.
    pub fn psd_sqrt(&self) -> Result<Self, String> {
        let spec = self.hermitian_eigen()?;
        let n = self.rows;
        for &lam in spec.get_eigenvalues() {
            if lam < -1e-7 {
                return Err(format!(
                    "psd_sqrt requires a positive semidefinite matrix, found eigenvalue {:.6e}",
                    lam
                ));
            }
        }
        let u = spec.get_eigenvectors();
        let mut diag_sqrt = Self::zeros(n, n);
        for (i, &lam) in spec.get_eigenvalues().iter().enumerate() {
            diag_sqrt.set(i, i, Complex::new(lam.max(0.0).sqrt(), 0.0));
        }
        u.mul(&diag_sqrt)?.mul(&u.dagger())
    }

    /// Serializes this matrix into a compact JSON representation (`rows`, `cols`, `entries`).
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        let entries_json: Vec<String> = self
            .entries
            .iter()
            .map(|z| format!("[{:.10},{:.10}]", z.get_re(), z.get_im()))
            .collect();
        format!(
            "{{\"rows\":{},\"cols\":{},\"entries\":[{}]}}",
            self.rows,
            self.cols,
            entries_json.join(",")
        )
    }
}

/// Applies one complex $2 \times 2$ unitary Jacobi rotation annihilating `a[p, q]` and `a[q, p]`.
///
/// Chooses phase $e^{i\phi} = a_{pq} / |a_{pq}|$ so $R^\dagger A R$ reduces to a real symmetric
/// $2 \times 2$ subproblem with $\tan(2\theta) = 2 |a_{pq}| / (a_{pp} - a_{qq})$.
/// Side effect: updates Hermitian matrix `a` and eigenvector accumulator `u` in-place.
///
/// @param a Working Hermitian matrix being diagonalized.
/// @param u Accumulated unitary eigenvector matrix.
/// @param p First pivot index ($p < q$).
/// @param q Second pivot index.
/// @param apq Complex off-diagonal entry $a_{pq}$.
/// @param mag Magnitude $|a_{pq}| > 0$.
fn apply_hermitian_jacobi_rotation(
    a: &mut Matrix,
    u: &mut Matrix,
    p: usize,
    q: usize,
    apq: Complex,
    mag: f64,
) {
    let n = a.get_rows();
    let app = a.get(p, p).get_re();
    let aqq = a.get(q, q).get_re();
    let tau = (aqq - app) / (2.0 * mag);
    let t = if tau >= 0.0 {
        1.0 / (tau + (1.0 + tau * tau).sqrt())
    } else {
        -1.0 / (-tau + (1.0 + tau * tau).sqrt())
    };
    let c = 1.0 / (1.0 + t * t).sqrt();
    let s = t * c;

    // Unit phase e^{i phi} = a_pq / |a_pq|; unitary 2x2 rotation R on (p, q):
    // R = [[c, s * e^{i phi}], [-s * e^{-i phi}, c]]
    let phase = apq.scale(1.0 / mag);
    let phase_conj = phase.conj();
    let r_pp = Complex::new(c, 0.0);
    let r_pq = phase.scale(s);
    let r_qp = phase_conj.scale(-s);
    let r_qq = Complex::new(c, 0.0);

    // Update rows/columns k != p, q for A' = R^dagger A R.
    for k in 0..n {
        if k == p || k == q {
            continue;
        }
        let akp = a.get(k, p);
        let akq = a.get(k, q);
        let new_kp = akp * r_pp + akq * r_qp;
        let new_kq = akp * r_pq + akq * r_qq;
        a.set(k, p, new_kp);
        a.set(p, k, new_kp.conj());
        a.set(k, q, new_kq);
        a.set(q, k, new_kq.conj());
    }

    // Diagonal updates: app' = app - t * |a_pq|, aqq' = aqq + t * |a_pq|, apq' = 0.
    a.set(p, p, Complex::new(app - t * mag, 0.0));
    a.set(q, q, Complex::new(aqq + t * mag, 0.0));
    a.set(p, q, Complex::ZERO);
    a.set(q, p, Complex::ZERO);

    // Accumulate eigenvectors: U' = U R.
    for k in 0..n {
        let ukp = u.get(k, p);
        let ukq = u.get(k, q);
        u.set(k, p, ukp * r_pp + ukq * r_qp);
        u.set(k, q, ukp * r_pq + ukq * r_qq);
    }
}
