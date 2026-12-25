//! Exact unitary synthesis, Möttönen state preparation, elementary lowering, and basis translation.
//!
//! Eliminates every opaque `Gate::UnitaryMatrix`, `Gate::StatePrep`, `Gate::Ccx`, `Gate::Swap`,
//! `Gate::CPhase`, `Gate::Phase`, and non-native gate into exact hardware-valid elementary gates:
//! - 1-qubit ZYZ Euler decomposition ($U = e^{i\alpha} R_z(\beta) R_y(\gamma) R_z(\delta)$)
//!   plus native `{Rz, Rx(pi/2), X}` pulse synthesis.
//! - 2-qubit Magic-Basis KAK/Cartan decomposition (Vatan & Williams 2004) using at most 3 CNOTs.
//! - $n$-qubit Möttönen uniformly-controlled $R_y/R_z$ state preparation (`StatePrep`).
//! - $n$-qubit Gray-code two-level Givens decomposition (`UnitaryMatrix`) for arbitrary $2^n \times 2^n$ unitaries.
//! - 1-qubit run fusion and native basis translation for `Elementary`, `IbmEagle`, `IbmHeron`, and `IonQ`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, ir::param, qit::matrix, simulator::complex, transpile::target

use crate::ir::circuit::{Amplitude, Circuit, Gate, Op, QubitId};
use crate::ir::param::AngleExpr;
use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;
use crate::transpile::target::NativeBasis;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, FRAC_PI_4, PI};

/// Numerical threshold below which rotation angles or matrix entries are treated as zero.
const SYNTH_EPSILON: f64 = 1e-12;

/// Unitarity validation tolerance $\|U^\dagger U - I\|_F$.
const UNITARITY_TOLERANCE: f64 = 1e-6;

/// Eigenvalue clustering tolerance during simultaneous real-orthogonal Jacobi diagonalization.
const CLUSTER_TOLERANCE: f64 = 1e-6;

/// Maximum Jacobi sweeps for $4 \times 4$ real symmetric diagonalization.
const MAX_REAL_JACOBI_SWEEPS: usize = 64;

/// Exact ZYZ Euler parameters satisfying $U = e^{i\alpha} R_z(\beta) R_y(\gamma) R_z(\delta)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZyzAngles {
    global_phase: f64,
    beta: f64,
    gamma: f64,
    delta: f64,
}

impl ZyzAngles {
    /// Returns global phase angle $\alpha$ in radians.
    ///
    /// @return $\alpha \in (-\pi, \pi]$.
    pub fn get_global_phase(self) -> f64 {
        self.global_phase
    }

    /// Returns outer Z-rotation angle $\beta$ in radians.
    ///
    /// @return $\beta$.
    pub fn get_beta(self) -> f64 {
        self.beta
    }

    /// Returns middle Y-rotation angle $\gamma \in [0, \pi]$ in radians.
    ///
    /// @return $\gamma$.
    pub fn get_gamma(self) -> f64 {
        self.gamma
    }

    /// Returns inner Z-rotation angle $\delta$ in radians.
    ///
    /// @return $\delta$.
    pub fn get_delta(self) -> f64 {
        self.delta
    }

    /// Reconstructs the $2 \times 2$ unitary matrix $e^{i\alpha} R_z(\beta) R_y(\gamma) R_z(\delta)$.
    ///
    /// @return Row-major `[u00, u01, u10, u11]`.
    pub fn to_matrix(self) -> [Complex; 4] {
        let phase = Complex::from_phase(self.global_phase);
        let (sin_h, cos_h) = (self.gamma * 0.5).sin_cos();
        let e_neg_sum = Complex::from_phase(-0.5 * (self.beta + self.delta));
        let e_pos_sum = Complex::from_phase(0.5 * (self.beta + self.delta));
        let e_neg_diff = Complex::from_phase(-0.5 * (self.beta - self.delta));
        let e_pos_diff = Complex::from_phase(0.5 * (self.beta - self.delta));
        [
            phase * e_neg_sum.scale(cos_h),
            phase * e_neg_diff.scale(-sin_h),
            phase * e_pos_diff.scale(sin_h),
            phase * e_pos_sum.scale(cos_h),
        ]
    }
}

/// Rotation axis selector for uniformly-controlled multiplexor synthesis.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RotationAxis {
    Y,
    Z,
}

/// Decomposes any $2 \times 2$ unitary $U$ into exact ZYZ Euler angles $e^{i\alpha} R_z(\beta) R_y(\gamma) R_z(\delta)$.
///
/// @param unitary Row-major $2 \times 2$ unitary matrix `[u00, u01, u10, u11]`.
/// @return `Ok(ZyzAngles)` accurate to machine precision, or `Err(String)` if non-unitary.
pub fn decompose_1q_zyz(unitary: &[Complex; 4]) -> Result<ZyzAngles, String> {
    verify_2x2_unitary(unitary)?;

    let det = unitary[0] * unitary[3] - unitary[1] * unitary[2];
    let global_phase = 0.5 * det.get_im().atan2(det.get_re());
    let inv_phase = Complex::from_phase(-global_phase);
    let v = [
        unitary[0] * inv_phase,
        unitary[1] * inv_phase,
        unitary[2] * inv_phase,
        unitary[3] * inv_phase,
    ];

    let mag_00 = v[0].norm_sq().sqrt();
    let mag_10 = v[2].norm_sq().sqrt();
    let gamma = 2.0 * mag_10.atan2(mag_00);

    let (mut beta, delta) = if mag_00 < SYNTH_EPSILON {
        (2.0 * v[2].get_im().atan2(v[2].get_re()), 0.0)
    } else if mag_10 < SYNTH_EPSILON {
        (-2.0 * v[0].get_im().atan2(v[0].get_re()), 0.0)
    } else {
        let phi0 = v[0].get_im().atan2(v[0].get_re());
        let phi1 = v[2].get_im().atan2(v[2].get_re());
        (phi1 - phi0, -phi1 - phi0)
    };

    // Ensure exact +1 sign matching against v (not -v) by checking inner product.
    let reconstructed = ZyzAngles {
        global_phase: 0.0,
        beta,
        gamma,
        delta,
    }
    .to_matrix();
    let dot_re = (v[0].conj() * reconstructed[0]
        + v[1].conj() * reconstructed[1]
        + v[2].conj() * reconstructed[2]
        + v[3].conj() * reconstructed[3])
        .get_re();
    if dot_re < 0.0 {
        beta += 2.0 * PI;
    }

    Ok(ZyzAngles {
        global_phase,
        beta,
        gamma,
        delta,
    })
}

/// Emits native single-qubit gates implementing `unitary` (up to global phase) in `basis`.
///
/// @param qubit Target `QubitId`.
/// @param unitary Row-major $2 \times 2$ unitary matrix.
/// @param basis Target `NativeBasis`.
/// @param out Destination gate vector (mutated in-place).
/// @return `Ok(())` or `Err(String)` if `unitary` is not unitary.
pub fn emit_1q_native(
    qubit: QubitId,
    unitary: &[Complex; 4],
    basis: NativeBasis,
    out: &mut Vec<Gate>,
) -> Result<(), String> {
    let angles = decompose_1q_zyz(unitary)?;
    let beta = wrap_angle_2pi(angles.beta);
    let gamma = angles.gamma;
    let delta = wrap_angle_2pi(angles.delta);

    match basis {
        NativeBasis::Elementary | NativeBasis::IonQ => {
            if gamma.abs() <= SYNTH_EPSILON {
                let total_z = wrap_angle_2pi(beta + delta);
                if total_z.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, total_z));
                }
            } else {
                if delta.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, delta));
                }
                if gamma.abs() > SYNTH_EPSILON {
                    out.push(Gate::Ry(qubit, gamma));
                }
                if beta.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, beta));
                }
            }
        }
        NativeBasis::IbmEagle | NativeBasis::IbmHeron => {
            // Native 1q set is strictly {Rz, Rx(pi/2), X}.
            if gamma.abs() <= SYNTH_EPSILON {
                let total_z = wrap_angle_2pi(beta + delta);
                if total_z.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, total_z));
                }
            } else if (gamma - PI).abs() <= SYNTH_EPSILON {
                // Rz(beta) Ry(pi) Rz(delta) = -i * Rz(beta - delta + pi) * X.
                out.push(Gate::X(qubit));
                let z_angle = wrap_angle_2pi(beta - delta + PI);
                if z_angle.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, z_angle));
                }
            } else if (gamma - FRAC_PI_2).abs() <= SYNTH_EPSILON {
                // Rz(beta) Ry(pi/2) Rz(delta) = Rz(beta + pi/2) Rx(pi/2) Rz(delta - pi/2).
                let z1 = wrap_angle_2pi(delta - FRAC_PI_2);
                let z2 = wrap_angle_2pi(beta + FRAC_PI_2);
                if z1.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, z1));
                }
                out.push(Gate::Rx(qubit, FRAC_PI_2));
                if z2.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, z2));
                }
            } else {
                // Exact identity: Ry(gamma) = Rx(pi/2) Rz(pi - gamma) Rx(pi/2) Rz(-pi).
                let z1 = wrap_angle_2pi(delta - PI);
                let z2 = wrap_angle_2pi(PI - gamma);
                let z3 = wrap_angle_2pi(beta);
                if z1.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, z1));
                }
                out.push(Gate::Rx(qubit, FRAC_PI_2));
                if z2.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, z2));
                }
                out.push(Gate::Rx(qubit, FRAC_PI_2));
                if z3.abs() > SYNTH_EPSILON {
                    out.push(Gate::Rz(qubit, z3));
                }
            }
        }
    }
    Ok(())
}

/// Decomposes any $4 \times 4$ unitary matrix into elementary gates using at most 3 CNOTs (KAK decomposition).
///
/// Follows the Magic-Basis Cartan decomposition (Vatan & Williams 2004):
/// $U = e^{i\phi} (A_1 \otimes B_1) \exp(i(\alpha X\otimes X + \beta Y\otimes Y + \gamma Z\otimes Z)) (A_2 \otimes B_2)$,
/// where `q0` is the least-significant qubit ($B$) and `q1` is the most-significant qubit ($A$).
///
/// @param unitary $4 \times 4$ unitary `Matrix` in `[q0 (LSB), q1 (MSB)]` basis order.
/// @param q0 Least-significant `QubitId`.
/// @param q1 Most-significant `QubitId`.
/// @return `Ok(Vec<Gate>)` using $\le 3$ `Gate::Cx` gates + 1-qubit `{Rx, Ry, Rz}` gates.
pub fn decompose_2q_kak(unitary: &Matrix, q0: QubitId, q1: QubitId) -> Result<Vec<Gate>, String> {
    if unitary.get_rows() != 4 || unitary.get_cols() != 4 {
        return Err(format!(
            "decompose_2q_kak requires a 4x4 matrix, got {}x{}",
            unitary.get_rows(),
            unitary.get_cols()
        ));
    }
    verify_matrix_unitary(unitary)?;

    // Scale U into SU(4) so det(U_su4) = +1.
    let det = determinant_4x4_complex(unitary);
    let det_phase = det.get_im().atan2(det.get_re());
    let u_su4 = unitary.scale(Complex::from_phase(-0.25 * det_phase));

    // Transform into Magic Basis: U_M = Q^dagger U_su4 Q.
    let q_magic = build_magic_basis_matrix();
    let q_dag = q_magic.dagger();
    let u_m = q_dag.mul(&u_su4)?.mul(&q_magic)?;

    // Symmetric unitary M = U_M^T U_M = R + i J with commuting real symmetric R and J.
    let u_m_t = transpose_matrix(&u_m);
    let m = u_m_t.mul(&u_m)?;
    let (r_real, j_real) = split_real_imag_symmetric_4x4(&m);

    // Simultaneously diagonalize R and J by a single real orthogonal matrix P in SO(4).
    let p_mat = simultaneous_real_diagonalize_4x4(&r_real, &j_real);

    // Compute diagonal D = P^T M P and square-root phases theta_k with sum(theta_k) == 0.
    let p_complex = real_4x4_to_matrix(&p_mat);
    let p_t_complex = transpose_matrix(&p_complex);
    let d_mat = p_t_complex.mul(&m)?.mul(&p_complex)?;

    let mut thetas = [0.0f64; 4];
    for (k, theta) in thetas.iter_mut().enumerate() {
        let diag = d_mat.get(k, k);
        *theta = 0.5 * diag.get_im().atan2(diag.get_re());
    }
    let sum_theta: f64 = thetas.iter().sum();
    let half_turns = (sum_theta / PI).round() as i64;
    if half_turns.rem_euclid(2) != 0 {
        thetas[0] += PI;
    }
    let adjusted_sum: f64 = thetas.iter().sum();
    thetas[0] -= adjusted_sum;

    // Build D_1 = diag(e^{i theta_k}) and K_1 = U_M P D_1^dagger in SO(4), K_2 = P^T in SO(4).
    let mut d1_dag = Matrix::zeros(4, 4);
    for (k, &th) in thetas.iter().enumerate() {
        d1_dag.set(k, k, Complex::from_phase(-th));
    }
    let k1_complex = u_m.mul(&p_complex)?.mul(&d1_dag)?;
    let k1_real = extract_real_4x4(&k1_complex);
    let k1_clean = real_4x4_to_matrix(&k1_real);
    let k2_clean = p_t_complex;

    // Factor Q K_1 Q^dagger = A_1 (x) B_1 and Q K_2 Q^dagger = A_2 (x) B_2.
    let local_left = q_magic.mul(&k1_clean)?.mul(&q_dag)?;
    let local_right = q_magic.mul(&k2_clean)?.mul(&q_dag)?;
    let (a1, b1) = factor_kronecker_4x4(&local_left)?;
    let (a2, b2) = factor_kronecker_4x4(&local_right)?;

    // Canonical Cartan coordinates for N(alpha, beta, gamma) = exp(i(a XX + b YY + g ZZ)).
    let alpha = 0.5 * (thetas[0] + thetas[1]);
    let beta = 0.5 * (thetas[1] + thetas[3]);
    let gamma = 0.5 * (thetas[0] + thetas[3]);

    let mut gates = Vec::with_capacity(24);
    // 1. Right local layer: A_2 on q1, B_2 on q0.
    emit_1q_native(q1, &a2, NativeBasis::Elementary, &mut gates)?;
    emit_1q_native(q0, &b2, NativeBasis::Elementary, &mut gates)?;

    // 2. Entangling interaction N(alpha, beta, gamma) using <= 3 CNOTs.
    if alpha.abs() <= SYNTH_EPSILON && beta.abs() <= SYNTH_EPSILON && gamma.abs() <= SYNTH_EPSILON {
        // 0 CNOTs: purely local product gate.
    } else if beta.abs() <= SYNTH_EPSILON {
        // 2 CNOTs: C_{10} (Rx(-2*alpha)_{q1} (x) Rz(-2*gamma)_{q0}) C_{10}.
        gates.push(Gate::Cx {
            control: q1,
            target: q0,
        });
        if alpha.abs() > SYNTH_EPSILON {
            gates.push(Gate::Rx(q1, -2.0 * alpha));
        }
        if gamma.abs() > SYNTH_EPSILON {
            gates.push(Gate::Rz(q0, -2.0 * gamma));
        }
        gates.push(Gate::Cx {
            control: q1,
            target: q0,
        });
    } else {
        // General 3-CNOT Vatan & Williams optimal entangler.
        gates.push(Gate::Rz(q0, -FRAC_PI_2));
        gates.push(Gate::Cx {
            control: q0,
            target: q1,
        });
        gates.push(Gate::Rz(q1, -2.0 * gamma - FRAC_PI_2));
        gates.push(Gate::Ry(q0, FRAC_PI_2 + 2.0 * alpha));
        gates.push(Gate::Cx {
            control: q1,
            target: q0,
        });
        gates.push(Gate::Ry(q0, -2.0 * beta - FRAC_PI_2));
        gates.push(Gate::Cx {
            control: q0,
            target: q1,
        });
        gates.push(Gate::Rz(q1, FRAC_PI_2));
    }

    // 3. Left local layer: A_1 on q1, B_1 on q0.
    emit_1q_native(q1, &a1, NativeBasis::Elementary, &mut gates)?;
    emit_1q_native(q0, &b1, NativeBasis::Elementary, &mut gates)?;

    Ok(gates)
}

/// Synthesizes an exact `StatePrep` circuit using the Möttönen multiplexed-rotation tree.
///
/// Produces only `{Ry, Rz, Cx}` gates preparing `amplitudes` from $|0\dots 0\rangle$ up to
/// an unobservable global phase (`qubits[0]` is LSB of `amplitudes`).
///
/// @param qubits Target qubit register (`qubits[0]` = LSB).
/// @param amplitudes Normalized complex amplitude slice of length $2^{|\text{qubits}|}$.
/// @return `Ok(Vec<Gate>)` or `Err(String)` on dimension or normalization failure.
pub fn synthesize_state_prep(
    qubits: &[QubitId],
    amplitudes: &[Amplitude],
) -> Result<Vec<Gate>, String> {
    let n = qubits.len();
    let expected = 1usize << n;
    if amplitudes.len() != expected {
        return Err(format!(
            "StatePrep expected {} amplitudes for {} qubits, got {}",
            expected,
            n,
            amplitudes.len()
        ));
    }
    let norm_sq: f64 = amplitudes
        .iter()
        .map(|a| a.get_real() * a.get_real() + a.get_imag() * a.get_imag())
        .sum();
    if (norm_sq - 1.0).abs() > 1e-4 {
        return Err(format!(
            "StatePrep amplitudes must be normalized (||psi||^2 = 1), got {:.8}",
            norm_sq
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }

    let mut mags: Vec<f64> = Vec::with_capacity(expected);
    let mut phases: Vec<f64> = Vec::with_capacity(expected);
    for amp in amplitudes {
        let re = amp.get_real();
        let im = amp.get_imag();
        let mag = (re * re + im * im).sqrt();
        mags.push(mag);
        phases.push(if mag > SYNTH_EPSILON {
            im.atan2(re)
        } else {
            0.0
        });
    }

    // Build disentangler mapping |psi> -> e^{i phi} |0...0>, then invert.
    let mut disentangler = Vec::new();

    // Step A: Phase stripping via bottom-up uniformly-controlled Rz.
    let mut cur_phases = phases;
    let mut phase_mags = mags.clone();
    for level in 0..n {
        let half = cur_phases.len() / 2;
        let mut thetas = vec![0.0f64; half];
        let mut next_phases = vec![0.0f64; half];
        let mut next_mags = vec![0.0f64; half];
        for j in 0..half {
            let m0 = phase_mags[2 * j];
            let m1 = phase_mags[2 * j + 1];
            let (p0, p1) = if m0 <= SYNTH_EPSILON && m1 <= SYNTH_EPSILON {
                (0.0, 0.0)
            } else if m0 <= SYNTH_EPSILON {
                (cur_phases[2 * j + 1], cur_phases[2 * j + 1])
            } else if m1 <= SYNTH_EPSILON {
                (cur_phases[2 * j], cur_phases[2 * j])
            } else {
                (cur_phases[2 * j], cur_phases[2 * j + 1])
            };
            thetas[j] = p0 - p1;
            next_phases[j] = 0.5 * (p0 + p1);
            next_mags[j] = (m0 * m0 + m1 * m1).sqrt();
        }
        emit_uniformly_controlled_rotation(
            &qubits[(level + 1)..],
            qubits[level],
            &thetas,
            RotationAxis::Z,
            &mut disentangler,
        );
        cur_phases = next_phases;
        phase_mags = next_mags;
    }

    // Step B: Magnitude folding via bottom-up uniformly-controlled Ry.
    let mut cur_mags = mags;
    for level in 0..n {
        let half = cur_mags.len() / 2;
        let mut thetas = vec![0.0f64; half];
        let mut next_mags = vec![0.0f64; half];
        for j in 0..half {
            let r0 = cur_mags[2 * j];
            let r1 = cur_mags[2 * j + 1];
            let rho = (r0 * r0 + r1 * r1).sqrt();
            next_mags[j] = rho;
            if rho > SYNTH_EPSILON {
                thetas[j] = -2.0 * r1.atan2(r0);
            }
        }
        emit_uniformly_controlled_rotation(
            &qubits[(level + 1)..],
            qubits[level],
            &thetas,
            RotationAxis::Y,
            &mut disentangler,
        );
        cur_mags = next_mags;
    }

    // Invert disentangler (reverse order, negate Ry/Rz angles; Cx is self-inverse).
    let mut prep_gates = Vec::with_capacity(disentangler.len());
    for gate in disentangler.into_iter().rev() {
        match gate {
            Gate::Ry(q, theta) => prep_gates.push(Gate::Ry(q, -theta)),
            Gate::Rz(q, theta) => prep_gates.push(Gate::Rz(q, -theta)),
            Gate::Cx { control, target } => prep_gates.push(Gate::Cx { control, target }),
            other => prep_gates.push(other),
        }
    }
    Ok(prep_gates)
}

/// Synthesizes an arbitrary $2^n \times 2^n$ `UnitaryMatrix` into elementary gates.
///
/// Dispatches by arity for optimal gate counts:
/// - $n = 1$: exact ZYZ Euler decomposition (`decompose_1q_zyz`).
/// - $n = 2$: exact 3-CNOT Magic-Basis KAK decomposition (`decompose_2q_kak`).
/// - $n \ge 3$: exact Gray-code Two-Level Givens decomposition into `{H, X, Ry, Rz, Cx}`.
///
/// @param qubits Ordered qubit register (`qubits[0]` = LSB of matrix index).
/// @param dimension Matrix dimension $D = 2^n$.
/// @param entries Row-major $D \times D$ complex entries.
/// @return `Ok(Vec<Gate>)` of purely elementary gates, or `Err(String)` if malformed/non-unitary.
pub fn synthesize_unitary_matrix(
    qubits: &[QubitId],
    dimension: usize,
    entries: &[Amplitude],
) -> Result<Vec<Gate>, String> {
    let n = qubits.len();
    let expected_dim = 1usize << n;
    if dimension != expected_dim || entries.len() != expected_dim * expected_dim {
        return Err(format!(
            "UnitaryMatrix dimension mismatch: {} qubits require {}x{} entries",
            n, expected_dim, expected_dim
        ));
    }
    if n == 0 {
        return Ok(Vec::new());
    }
    let complex_entries: Vec<Complex> = entries
        .iter()
        .map(|a| Complex::new(a.get_real(), a.get_imag()))
        .collect();

    if n == 1 {
        let mat = [
            complex_entries[0],
            complex_entries[1],
            complex_entries[2],
            complex_entries[3],
        ];
        let mut out = Vec::new();
        emit_1q_native(qubits[0], &mat, NativeBasis::Elementary, &mut out)?;
        return Ok(out);
    }

    let matrix = Matrix::from_entries(expected_dim, expected_dim, complex_entries)?;
    if n == 2 {
        return decompose_2q_kak(&matrix, qubits[0], qubits[1]);
    }

    synthesize_multi_qubit_givens(qubits, &matrix)
}

/// Lowers every opaque or composite gate in `circuit` into pure elementary gates `{H, X, Y, Z, S, Sdg, T, Tdg, Rx, Ry, Rz, Cx}`.
///
/// Recurses cleanly over structured `Op` control flow (`MeasureBit`, `Reset`, `IfBit`, `WhileBit`),
/// preserving classical bits, symbolic parameters, readouts, and uncomputed ancillas.
/// Emits zero `StatePrep`, `UnitaryMatrix`, `Ccx`, `Swap`, `CPhase`, `Phase`, or `Cz` gates.
///
/// @param circuit Input Core Quantum IR `Circuit` (static or dynamic).
/// @return `Ok(Circuit)` containing exclusively elementary gates, or `Err(String)` on non-unitary channels.
pub fn lower_to_elementary(circuit: &Circuit) -> Result<Circuit, String> {
    let lowered_ops = lower_ops_to_elementary(circuit.get_ops())?;
    Ok(Circuit::from_ops_with_ancillas(
        circuit.get_name().to_string(),
        circuit.get_num_qubits(),
        circuit.get_num_cbits(),
        lowered_ops,
        circuit.get_readouts().to_vec(),
        circuit.get_uncomputed_ancillas().to_vec(),
    )
    .with_params(circuit.get_params().to_vec()))
}

/// Recursively lowers every `Gate` inside `ops` into elementary gates while preserving dynamic control flow.
///
/// @param ops Slice of structured IR `Op` instructions.
/// @return `Ok(Vec<Op>)` with all composite/opaque gates lowered, or `Err(String)` on channels.
fn lower_ops_to_elementary(ops: &[Op]) -> Result<Vec<Op>, String> {
    let mut lowered = Vec::with_capacity(ops.len());
    for op in ops {
        match op {
            Op::Gate(gate) => {
                let mut elem_gates = Vec::new();
                lower_single_gate_to_elementary(gate, &mut elem_gates)?;
                lowered.extend(elem_gates.into_iter().map(Op::Gate));
            }
            Op::MeasureBit { qubit, target } => {
                lowered.push(Op::MeasureBit {
                    qubit: *qubit,
                    target: *target,
                });
            }
            Op::Reset(qubit) => {
                lowered.push(Op::Reset(*qubit));
            }
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                let lowered_then = lower_ops_to_elementary(then_ops)?;
                let lowered_else = lower_ops_to_elementary(else_ops)?;
                lowered.push(Op::IfBit {
                    condition: condition.clone(),
                    then_ops: lowered_then,
                    else_ops: lowered_else,
                });
            }
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => {
                let lowered_body = lower_ops_to_elementary(body)?;
                lowered.push(Op::WhileBit {
                    condition: condition.clone(),
                    max_iterations: *max_iterations,
                    body: lowered_body,
                });
            }
        }
    }
    Ok(lowered)
}

/// Lowers one `Gate` into elementary gates appended to `lowered`.
///
/// @param gate Input Core Quantum IR `Gate`.
/// @param lowered Destination elementary gate buffer.
/// @return `Ok(())` or `Err(String)` on non-unitary channels or invalid blocks.
fn lower_single_gate_to_elementary(gate: &Gate, lowered: &mut Vec<Gate>) -> Result<(), String> {
    match gate {
        Gate::H(_)
        | Gate::X(_)
        | Gate::Y(_)
        | Gate::Z(_)
        | Gate::S(_)
        | Gate::Sdg(_)
        | Gate::T(_)
        | Gate::Tdg(_)
        | Gate::Rx(_, _)
        | Gate::Ry(_, _)
        | Gate::Rz(_, _)
        | Gate::RxParam(_, _)
        | Gate::RyParam(_, _)
        | Gate::RzParam(_, _)
        | Gate::Cx { .. } => lowered.push(gate.clone()),

        Gate::Phase(q, theta) => {
            lowered.push(Gate::Rz(*q, *theta));
        }
        Gate::PhaseParam(q, angle) => {
            lowered.push(Gate::RzParam(*q, angle.clone()));
        }
        Gate::Cz { control, target } => {
            lowered.push(Gate::H(*target));
            lowered.push(Gate::Cx {
                control: *control,
                target: *target,
            });
            lowered.push(Gate::H(*target));
        }
        Gate::CPhase {
            control,
            target,
            angle,
        } => {
            emit_cphase_elementary(*control, *target, *angle, lowered);
        }
        Gate::CPhaseParam {
            control,
            target,
            angle,
        } => {
            emit_cphase_param_elementary(*control, *target, angle, lowered);
        }
        Gate::Swap(a, b) => {
            emit_swap_cx(*a, *b, lowered);
        }
        Gate::Ccx {
            control_a,
            control_b,
            target,
        } => {
            emit_toffoli_elementary(*control_a, *control_b, *target, lowered);
        }
        Gate::StatePrep {
            qubits, amplitudes, ..
        } => {
            let synth = synthesize_state_prep(qubits, amplitudes)?;
            lowered.extend(synth);
        }
        Gate::UnitaryMatrix {
            qubits,
            dimension,
            entries,
            ..
        } => {
            let synth = synthesize_unitary_matrix(qubits, *dimension, entries)?;
            lowered.extend(synth);
        }
        Gate::Channel { label, .. } => {
            return Err(format!(
                "Cannot transpile non-unitary channel '{}' to unitary hardware gates",
                label
            ));
        }
        Gate::DensityPrep { label, .. } => {
            return Err(format!(
                "Cannot transpile mixed-state DensityPrep '{}' to unitary hardware gates",
                label
            ));
        }
    }
    Ok(())
}

/// Translates an elementary/routed `circuit` strictly into `basis`, fusing adjacent 1-qubit runs per basic block.
///
/// Recurses over structured `Op` control flow without commuting gates across mid-circuit
/// measurements, resets, conditionals, or loops. Decomposes any remaining `Swap` gates into 3
/// native 2-qubit gates, converts `Cx <-> Cz` when targeting `IbmHeron`, collapses consecutive
/// 1-qubit gates per qubit into minimal native pulses, and cancels adjacent self-inverse 2-qubit pairs.
///
/// @param circuit Routed or elementary `Circuit` (static or dynamic).
/// @param basis Target `NativeBasis`.
/// @return `Ok(Circuit)` where every gate satisfies `basis.is_gate_native(gate)`.
pub fn translate_to_native_basis(circuit: &Circuit, basis: NativeBasis) -> Result<Circuit, String> {
    let num_qubits = circuit.get_num_qubits();
    let translated_ops = translate_ops_to_native_basis(circuit.get_ops(), num_qubits, basis)?;

    Ok(Circuit::from_ops_with_ancillas(
        circuit.get_name().to_string(),
        num_qubits,
        circuit.get_num_cbits(),
        translated_ops,
        circuit.get_readouts().to_vec(),
        circuit.get_uncomputed_ancillas().to_vec(),
    )
    .with_params(circuit.get_params().to_vec()))
}

/// Recursively translates contiguous `Op::Gate` basic blocks into `basis`, preserving dynamic ops.
///
/// @param ops Slice of structured IR `Op` instructions.
/// @param num_qubits Total qubit count for 1-qubit fusion buffers.
/// @param basis Target `NativeBasis`.
/// @return `Ok(Vec<Op>)` with every gate native to `basis`, or `Err(String)`.
fn translate_ops_to_native_basis(
    ops: &[Op],
    num_qubits: usize,
    basis: NativeBasis,
) -> Result<Vec<Op>, String> {
    let mut out = Vec::with_capacity(ops.len());
    let mut gate_block = Vec::new();

    for op in ops {
        match op {
            Op::Gate(gate) => gate_block.push(gate.clone()),
            Op::MeasureBit { qubit, target } => {
                if !gate_block.is_empty() {
                    let translated =
                        translate_gate_block_to_native_basis(&gate_block, num_qubits, basis)?;
                    out.extend(translated.into_iter().map(Op::Gate));
                    gate_block.clear();
                }
                out.push(Op::MeasureBit {
                    qubit: *qubit,
                    target: *target,
                });
            }
            Op::Reset(qubit) => {
                if !gate_block.is_empty() {
                    let translated =
                        translate_gate_block_to_native_basis(&gate_block, num_qubits, basis)?;
                    out.extend(translated.into_iter().map(Op::Gate));
                    gate_block.clear();
                }
                out.push(Op::Reset(*qubit));
            }
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                if !gate_block.is_empty() {
                    let translated =
                        translate_gate_block_to_native_basis(&gate_block, num_qubits, basis)?;
                    out.extend(translated.into_iter().map(Op::Gate));
                    gate_block.clear();
                }
                let trans_then = translate_ops_to_native_basis(then_ops, num_qubits, basis)?;
                let trans_else = translate_ops_to_native_basis(else_ops, num_qubits, basis)?;
                out.push(Op::IfBit {
                    condition: condition.clone(),
                    then_ops: trans_then,
                    else_ops: trans_else,
                });
            }
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => {
                if !gate_block.is_empty() {
                    let translated =
                        translate_gate_block_to_native_basis(&gate_block, num_qubits, basis)?;
                    out.extend(translated.into_iter().map(Op::Gate));
                    gate_block.clear();
                }
                let trans_body = translate_ops_to_native_basis(body, num_qubits, basis)?;
                out.push(Op::WhileBit {
                    condition: condition.clone(),
                    max_iterations: *max_iterations,
                    body: trans_body,
                });
            }
        }
    }

    if !gate_block.is_empty() {
        let translated = translate_gate_block_to_native_basis(&gate_block, num_qubits, basis)?;
        out.extend(translated.into_iter().map(Op::Gate));
    }

    Ok(out)
}

/// Translates one contiguous basic block of `Gate` instructions into `basis` with 1-qubit run fusion.
///
/// @param gates Contiguous `Gate` slice inside a single basic block.
/// @param num_qubits Total qubit count.
/// @param basis Target `NativeBasis`.
/// @return `Ok(Vec<Gate>)` where every gate satisfies `basis.is_gate_native`.
fn translate_gate_block_to_native_basis(
    gates: &[Gate],
    num_qubits: usize,
    basis: NativeBasis,
) -> Result<Vec<Gate>, String> {
    // 1. Expand Swap / composite gates and convert 2-qubit entangler to match basis.
    let mut expanded = Vec::with_capacity(gates.len());
    for gate in gates {
        match gate {
            Gate::Swap(a, b) => match basis {
                NativeBasis::IbmHeron => {
                    emit_cx_as_cz(*a, *b, &mut expanded);
                    emit_cx_as_cz(*b, *a, &mut expanded);
                    emit_cx_as_cz(*a, *b, &mut expanded);
                }
                _ => emit_swap_cx(*a, *b, &mut expanded),
            },
            Gate::Cx { control, target } => match basis {
                NativeBasis::IbmHeron => emit_cx_as_cz(*control, *target, &mut expanded),
                _ => expanded.push(gate.clone()),
            },
            Gate::Cz { control, target } => match basis {
                NativeBasis::IbmHeron | NativeBasis::Elementary => expanded.push(gate.clone()),
                NativeBasis::IbmEagle | NativeBasis::IonQ => {
                    expanded.push(Gate::H(*target));
                    expanded.push(Gate::Cx {
                        control: *control,
                        target: *target,
                    });
                    expanded.push(Gate::H(*target));
                }
            },
            Gate::CPhase {
                control,
                target,
                angle,
            } => {
                let mut tmp = Vec::new();
                emit_cphase_elementary(*control, *target, *angle, &mut tmp);
                for g in tmp {
                    if let Gate::Cx { control: c, target: t } = g {
                        if basis == NativeBasis::IbmHeron {
                            emit_cx_as_cz(c, t, &mut expanded);
                        } else {
                            expanded.push(Gate::Cx {
                                control: c,
                                target: t,
                            });
                        }
                    } else {
                        expanded.push(g);
                    }
                }
            }
            Gate::Ccx {
                control_a,
                control_b,
                target,
            } => {
                let mut tmp = Vec::new();
                emit_toffoli_elementary(*control_a, *control_b, *target, &mut tmp);
                for g in tmp {
                    if let Gate::Cx { control: c, target: t } = g {
                        if basis == NativeBasis::IbmHeron {
                            emit_cx_as_cz(c, t, &mut expanded);
                        } else {
                            expanded.push(Gate::Cx {
                                control: c,
                                target: t,
                            });
                        }
                    } else {
                        expanded.push(g);
                    }
                }
            }
            Gate::Phase(q, theta) => expanded.push(Gate::Rz(*q, *theta)),
            Gate::PhaseParam(q, angle) => expanded.push(Gate::RzParam(*q, angle.clone())),
            Gate::CPhaseParam {
                control,
                target,
                angle,
            } => {
                let mut tmp = Vec::new();
                emit_cphase_param_elementary(*control, *target, angle, &mut tmp);
                for g in tmp {
                    if let Gate::Cx {
                        control: c,
                        target: t,
                    } = g
                    {
                        if basis == NativeBasis::IbmHeron {
                            emit_cx_as_cz(c, t, &mut expanded);
                        } else {
                            expanded.push(Gate::Cx {
                                control: c,
                                target: t,
                            });
                        }
                    } else {
                        expanded.push(g);
                    }
                }
            }
            Gate::RxParam(q, angle) => match basis {
                NativeBasis::IbmEagle | NativeBasis::IbmHeron => {
                    // Exact identity: Rx(theta) = Rz(-pi/2) Rx(pi/2) Rz(pi - theta) Rx(pi/2) Rz(-pi/2).
                    expanded.push(Gate::Rz(*q, -FRAC_PI_2));
                    expanded.push(Gate::Rx(*q, FRAC_PI_2));
                    expanded.push(Gate::RzParam(*q, AngleExpr::constant(PI).sub(angle)));
                    expanded.push(Gate::Rx(*q, FRAC_PI_2));
                    expanded.push(Gate::Rz(*q, -FRAC_PI_2));
                }
                NativeBasis::Elementary | NativeBasis::IonQ => expanded.push(gate.clone()),
            },
            Gate::RyParam(q, angle) => match basis {
                NativeBasis::IbmEagle | NativeBasis::IbmHeron => {
                    // Exact identity: Ry(theta) = Rx(pi/2) Rz(pi - theta) Rx(pi/2) Rz(-pi).
                    expanded.push(Gate::Rz(*q, -PI));
                    expanded.push(Gate::Rx(*q, FRAC_PI_2));
                    expanded.push(Gate::RzParam(*q, AngleExpr::constant(PI).sub(angle)));
                    expanded.push(Gate::Rx(*q, FRAC_PI_2));
                }
                NativeBasis::Elementary | NativeBasis::IonQ => expanded.push(gate.clone()),
            },
            Gate::StatePrep { .. } | Gate::UnitaryMatrix { .. } => {
                return Err(
                    "translate_to_native_basis requires lower_to_elementary to run first".to_string(),
                );
            }
            Gate::Channel { label, .. } | Gate::DensityPrep { label, .. } => {
                return Err(format!(
                    "Cannot translate non-unitary instruction '{}' to native hardware gates",
                    label
                ));
            }
            _ => expanded.push(gate.clone()),
        }
    }

    // 2. Iteratively fuse 1-qubit runs and cancel adjacent self-inverse 2-qubit gates.
    let mut current = expanded;
    for _ in 0..4 {
        let fused = if basis == NativeBasis::Elementary {
            // Preserve readable elementary Clifford/T gates while dropping identities.
            cancel_adjacent_2q_gates(&current)
        } else {
            let fused_1q = fuse_1q_runs_to_basis(&current, num_qubits, basis)?;
            cancel_adjacent_2q_gates(&fused_1q)
        };
        if fused.len() == current.len() {
            current = fused;
            break;
        }
        current = fused;
    }

    // Final guaranteed basis emission pass for non-Elementary targets.
    if basis != NativeBasis::Elementary {
        current = fuse_1q_runs_to_basis(&current, num_qubits, basis)?;
    }

    Ok(current)
}

/// Synthesizes an $n$-qubit ($n \ge 3$) unitary via Gray-code Two-Level Givens decomposition.
///
/// Reduces `unitary` column-by-column in reflected binary Gray-code order so every two-level
/// Givens elimination acts on two basis states differing in exactly one bit (a single-qubit
/// multi-controlled $SU(2)$ gate), leaving a diagonal phase matrix synthesized via $UCR_z$.
///
/// @param qubits Ordered register of $n \ge 3$ qubits (`qubits[0]` = LSB).
/// @param unitary Unitary $2^n \times 2^n$ `Matrix`.
/// @return `Ok(Vec<Gate>)` of elementary gates, or `Err(String)` if non-unitary.
fn synthesize_multi_qubit_givens(qubits: &[QubitId], unitary: &Matrix) -> Result<Vec<Gate>, String> {
    verify_matrix_unitary(unitary)?;
    let n = qubits.len();
    let dim = 1usize << n;
    let gray: Vec<usize> = (0..dim).map(|k| k ^ (k >> 1)).collect();

    let mut work = unitary.clone();
    // Each recorded operation stores (target_bit, control_mask_bits, inverse_su2_on_target_bit).
    let mut operations: Vec<(usize, usize, [Complex; 4])> = Vec::new();

    for c_idx in 0..(dim - 1) {
        let col = gray[c_idx];
        for r_idx in ((c_idx + 1)..dim).rev() {
            let p = gray[r_idx - 1];
            let q = gray[r_idx];
            let x = work.get(p, col);
            let y = work.get(q, col);
            let mag_y = y.norm_sq().sqrt();
            if mag_y <= SYNTH_EPSILON {
                continue;
            }
            let rho = (x.norm_sq() + y.norm_sq()).sqrt();
            let inv_rho = 1.0 / rho;
            // G in SU(2): G * [x; y] = [rho; 0].
            let g00 = x.conj().scale(inv_rho);
            let g01 = y.conj().scale(inv_rho);
            let g10 = y.scale(-inv_rho);
            let g11 = x.scale(inv_rho);

            // Left-multiply rows (p, q) of `work` by G across all columns.
            for k in 0..dim {
                let wp = work.get(p, k);
                let wq = work.get(q, k);
                work.set(p, k, g00 * wp + g01 * wq);
                work.set(q, k, g10 * wp + g11 * wq);
            }

            // Record G^dagger ordered by bit value (0 -> row 0, 1 -> row 1) of the differing bit.
            let diff_bit = (p ^ q).trailing_zeros() as usize;
            let p_bit_is_one = ((p >> diff_bit) & 1) != 0;
            let g_dag = [g00.conj(), g10.conj(), g01.conj(), g11.conj()];
            let ordered_su2 = if p_bit_is_one {
                [g_dag[3], g_dag[2], g_dag[1], g_dag[0]]
            } else {
                g_dag
            };
            operations.push((diff_bit, p, ordered_su2));
        }
    }

    // Remaining `work` is diagonal: diag(e^{i phi_0}, ..., e^{i phi_{D-1}}).
    let mut diag_phases = vec![0.0f64; dim];
    for (idx, phase) in diag_phases.iter_mut().enumerate() {
        let diag = work.get(idx, idx);
        *phase = diag.get_im().atan2(diag.get_re());
    }

    // Circuit applies U = G_1^dag ... G_L^dag * Lambda, so emit Lambda first, then G_L^dag..G_1^dag.
    let mut gates = Vec::new();
    synthesize_diagonal_phases(qubits, &diag_phases, &mut gates);

    let mut controls = Vec::with_capacity(n - 1);
    let mut control_vals = Vec::with_capacity(n - 1);
    for (target_bit, pattern, su2) in operations.into_iter().rev() {
        controls.clear();
        control_vals.clear();
        for (bit, &q) in qubits.iter().enumerate() {
            if bit != target_bit {
                controls.push(q);
                control_vals.push(((pattern >> bit) & 1) != 0);
            }
        }
        emit_multi_controlled_su2(&controls, &control_vals, qubits[target_bit], &su2, &mut gates)?;
    }

    Ok(gates)
}

/// Emits an $n$-qubit diagonal phase gate $\operatorname{diag}(e^{i\phi_0}, \dots, e^{i\phi_{2^n-1}})$ up to global phase.
///
/// @param qubits Ordered target qubits (`qubits[0]` = LSB).
/// @param phases Phase angles $\phi_k$ in radians (length $2^n$).
/// @param out Destination gate vector (mutated in-place).
fn synthesize_diagonal_phases(qubits: &[QubitId], phases: &[f64], out: &mut Vec<Gate>) {
    let n = qubits.len();
    let mut cur = phases.to_vec();
    for level in 0..n {
        let half = cur.len() / 2;
        let mut thetas = vec![0.0f64; half];
        let mut next = vec![0.0f64; half];
        for j in 0..half {
            thetas[j] = cur[2 * j + 1] - cur[2 * j];
            next[j] = 0.5 * (cur[2 * j] + cur[2 * j + 1]);
        }
        emit_uniformly_controlled_rotation(
            &qubits[(level + 1)..],
            qubits[level],
            &thetas,
            RotationAxis::Z,
            out,
        );
        cur = next;
    }
}

/// Emits a multi-controlled $SU(2)$ gate using the exact Nielsen–Chuang $ABC = I$ decomposition.
///
/// @param controls Control qubit slice.
/// @param control_values Expected control bit values (`false` wraps qubit in `X`).
/// @param target Target qubit receiving `su2` when all controls match `control_values`.
/// @param su2 Row-major $2 \times 2$ matrix in $SU(2)$ ($\det = +1$).
/// @param out Destination gate vector (mutated in-place).
/// @return `Ok(())` or `Err(String)`.
fn emit_multi_controlled_su2(
    controls: &[QubitId],
    control_values: &[bool],
    target: QubitId,
    su2: &[Complex; 4],
    out: &mut Vec<Gate>,
) -> Result<(), String> {
    // Skip near-identity operators.
    if (su2[0] - Complex::ONE).norm_sq()
        + su2[1].norm_sq()
        + su2[2].norm_sq()
        + (su2[3] - Complex::ONE).norm_sq()
        <= SYNTH_EPSILON * SYNTH_EPSILON
    {
        return Ok(());
    }

    let zyz = decompose_1q_zyz(su2)?;
    let mut beta = zyz.beta;
    let gamma = zyz.gamma;
    let delta = zyz.delta;

    // Ensure Rz(beta) Ry(gamma) Rz(delta) == +su2 (exact +1 relative sign inside controlled subspace).
    let check = ZyzAngles {
        global_phase: 0.0,
        beta,
        gamma,
        delta,
    }
    .to_matrix();
    let dot_re = (su2[0].conj() * check[0]
        + su2[1].conj() * check[1]
        + su2[2].conj() * check[2]
        + su2[3].conj() * check[3])
        .get_re();
    if dot_re < 0.0 {
        beta += 2.0 * PI;
    }

    for (&c, &val) in controls.iter().zip(control_values.iter()) {
        if !val {
            out.push(Gate::X(c));
        }
    }

    // C = Rz((delta - beta) / 2)
    let angle_c = 0.5 * (delta - beta);
    if !is_zero_mod_4pi(angle_c) {
        out.push(Gate::Rz(target, angle_c));
    }

    emit_multi_controlled_x(controls, target, out);

    // B = Ry(-gamma/2) Rz(-(delta + beta)/2) -> emit Rz then Ry
    let angle_bz = -0.5 * (delta + beta);
    let angle_by = -0.5 * gamma;
    if !is_zero_mod_4pi(angle_bz) {
        out.push(Gate::Rz(target, angle_bz));
    }
    if !is_zero_mod_4pi(angle_by) {
        out.push(Gate::Ry(target, angle_by));
    }

    emit_multi_controlled_x(controls, target, out);

    // A = Rz(beta) Ry(gamma/2) -> emit Ry then Rz
    let angle_ay = 0.5 * gamma;
    if !is_zero_mod_4pi(angle_ay) {
        out.push(Gate::Ry(target, angle_ay));
    }
    if !is_zero_mod_4pi(beta) {
        out.push(Gate::Rz(target, beta));
    }

    for (&c, &val) in controls.iter().zip(control_values.iter()) {
        if !val {
            out.push(Gate::X(c));
        }
    }
    Ok(())
}

/// Emits an ancilla-free multi-controlled NOT gate $C^k(X)$ into `{H, T, Tdg, Rz, Cx}`.
///
/// @param controls Slice of $k$ control qubits.
/// @param target Target qubit flipped when all controls are $|1\rangle$.
/// @param out Destination gate vector (mutated in-place).
fn emit_multi_controlled_x(controls: &[QubitId], target: QubitId, out: &mut Vec<Gate>) {
    match controls.len() {
        0 => out.push(Gate::X(target)),
        1 => out.push(Gate::Cx {
            control: controls[0],
            target,
        }),
        2 => emit_toffoli_elementary(controls[0], controls[1], target, out),
        _ => {
            // Exact ancilla-free C^k(X) = H_t * C^k(Z) * H_t using diagonal phase synthesis.
            let mut all_qubits = Vec::with_capacity(controls.len() + 1);
            all_qubits.extend_from_slice(controls);
            all_qubits.push(target);
            let dim = 1usize << all_qubits.len();
            let mut phases = vec![0.0f64; dim];
            phases[dim - 1] = PI;

            out.push(Gate::H(target));
            synthesize_diagonal_phases(&all_qubits, &phases, out);
            out.push(Gate::H(target));
        }
    }
}

/// Emits a uniformly-controlled rotation $UCR_a(\vec{\theta})$ via Gray-code Walsh–Hadamard decomposition.
///
/// @param controls Control qubits (`controls[0]` = LSB of angle index).
/// @param target Target qubit receiving $R_y$ or $R_z$.
/// @param angles Rotation angles of length $2^{|\text{controls}|}$.
/// @param axis `RotationAxis::Y` or `RotationAxis::Z`.
/// @param out Destination gate vector (mutated in-place).
fn emit_uniformly_controlled_rotation(
    controls: &[QubitId],
    target: QubitId,
    angles: &[f64],
    axis: RotationAxis,
    out: &mut Vec<Gate>,
) {
    if angles.iter().all(|a| a.abs() <= SYNTH_EPSILON) {
        return;
    }
    if controls.is_empty() {
        emit_axis_rotation(target, angles[0], axis, out);
        return;
    }

    let m = controls.len();
    let count = 1usize << m;
    let inv_count = 1.0 / (count as f64);

    for j in 0..count {
        let gray_j = j ^ (j >> 1);
        let mut transformed = 0.0f64;
        for (x, &theta_x) in angles.iter().enumerate() {
            let parity = (x & gray_j).count_ones() & 1;
            if parity == 0 {
                transformed += theta_x;
            } else {
                transformed -= theta_x;
            }
        }
        transformed *= inv_count;

        if transformed.abs() > SYNTH_EPSILON {
            emit_axis_rotation(target, transformed, axis, out);
        }

        let next_j = (j + 1) % count;
        let gray_next = next_j ^ (next_j >> 1);
        let ctrl_bit = (gray_j ^ gray_next).trailing_zeros() as usize;
        out.push(Gate::Cx {
            control: controls[ctrl_bit],
            target,
        });
    }
}

/// Appends a single `Ry` or `Rz` gate on `target`.
///
/// @param target Target `QubitId`.
/// @param angle Rotation angle in radians.
/// @param axis Rotation axis (`Y` or `Z`).
/// @param out Destination gate vector (mutated in-place).
fn emit_axis_rotation(target: QubitId, angle: f64, axis: RotationAxis, out: &mut Vec<Gate>) {
    match axis {
        RotationAxis::Y => out.push(Gate::Ry(target, angle)),
        RotationAxis::Z => out.push(Gate::Rz(target, angle)),
    }
}

/// Emits the exact 6-CNOT Barenco/Nielsen–Chuang Toffoli decomposition into `{H, T, Tdg, Cx}`.
///
/// @param c0 First control qubit.
/// @param c1 Second control qubit.
/// @param target Target qubit.
/// @param out Destination gate vector (mutated in-place).
fn emit_toffoli_elementary(c0: QubitId, c1: QubitId, target: QubitId, out: &mut Vec<Gate>) {
    out.push(Gate::H(target));
    out.push(Gate::Cx {
        control: c1,
        target,
    });
    out.push(Gate::Tdg(target));
    out.push(Gate::Cx {
        control: c0,
        target,
    });
    out.push(Gate::T(target));
    out.push(Gate::Cx {
        control: c1,
        target,
    });
    out.push(Gate::Tdg(target));
    out.push(Gate::Cx {
        control: c0,
        target,
    });
    out.push(Gate::T(c1));
    out.push(Gate::T(target));
    out.push(Gate::H(target));
    out.push(Gate::Cx {
        control: c0,
        target: c1,
    });
    out.push(Gate::T(c0));
    out.push(Gate::Tdg(c1));
    out.push(Gate::Cx {
        control: c0,
        target: c1,
    });
}

/// Emits a 3-CNOT SWAP decomposition (`CX(a,b), CX(b,a), CX(a,b)`).
///
/// @param a First `QubitId`.
/// @param b Second `QubitId`.
/// @param out Destination gate vector (mutated in-place).
fn emit_swap_cx(a: QubitId, b: QubitId, out: &mut Vec<Gate>) {
    out.push(Gate::Cx {
        control: a,
        target: b,
    });
    out.push(Gate::Cx {
        control: b,
        target: a,
    });
    out.push(Gate::Cx {
        control: a,
        target: b,
    });
}

/// Emits `CX(control, target)` translated to `H(target), CZ(control, target), H(target)`.
///
/// @param control Control `QubitId`.
/// @param target Target `QubitId`.
/// @param out Destination gate vector (mutated in-place).
fn emit_cx_as_cz(control: QubitId, target: QubitId, out: &mut Vec<Gate>) {
    out.push(Gate::H(target));
    out.push(Gate::Cz { control, target });
    out.push(Gate::H(target));
}

/// Emits an exact 2-CNOT `CPhase(angle)` decomposition into `{Rz, Cx}`.
///
/// @param control Control `QubitId`.
/// @param target Target `QubitId`.
/// @param angle Phase angle $\theta$ in radians.
/// @param out Destination gate vector (mutated in-place).
fn emit_cphase_elementary(control: QubitId, target: QubitId, angle: f64, out: &mut Vec<Gate>) {
    let half = 0.5 * angle;
    out.push(Gate::Cx { control, target });
    out.push(Gate::Rz(target, -half));
    out.push(Gate::Cx { control, target });
    out.push(Gate::Rz(control, half));
    out.push(Gate::Rz(target, half));
}

/// Emits an exact symbolic 2-CNOT `CPhaseParam(angle)` decomposition into `{RzParam, Cx}`.
///
/// Exact up to global phase $e^{i\theta/4}$:
/// $CP(\theta) \simeq R_z(\theta/2)_c R_z(\theta/2)_t \text{CX}_{c,t} R_z(-\theta/2)_t \text{CX}_{c,t}$.
///
/// @param control Control `QubitId`.
/// @param target Target `QubitId`.
/// @param angle Symbolic `AngleExpr`.
/// @param out Destination gate vector (mutated in-place).
fn emit_cphase_param_elementary(
    control: QubitId,
    target: QubitId,
    angle: &AngleExpr,
    out: &mut Vec<Gate>,
) {
    let half = angle.scale(0.5);
    let neg_half = angle.scale(-0.5);
    out.push(Gate::Cx { control, target });
    out.push(Gate::RzParam(target, neg_half));
    out.push(Gate::Cx { control, target });
    out.push(Gate::RzParam(control, half.clone()));
    out.push(Gate::RzParam(target, half));
}

/// Fuses every consecutive run of 1-qubit gates on each wire into minimal native 1-qubit gates.
///
/// @param gates Input gate slice containing only 1-qubit gates and native 2-qubit gates.
/// @param num_qubits Total allocated qubits in the circuit.
/// @param basis Target `NativeBasis`.
/// @return `Ok(Vec<Gate>)` with every 1-qubit gate strictly native to `basis`.
fn fuse_1q_runs_to_basis(
    gates: &[Gate],
    num_qubits: usize,
    basis: NativeBasis,
) -> Result<Vec<Gate>, String> {
    let identity = [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ONE];
    let mut accum: Vec<[Complex; 4]> = vec![identity; num_qubits];
    let mut dirty = vec![false; num_qubits];
    let mut out = Vec::with_capacity(gates.len());

    for gate in gates {
        if let Some((q, mat)) = single_qubit_gate_matrix(gate) {
            let idx = q.get_index();
            // New gate applies on the left of accumulated matrix: M_new = mat * M_old.
            accum[idx] = mul_2x2(&mat, &accum[idx]);
            dirty[idx] = true;
        } else {
            for q in gate.get_qubits() {
                let idx = q.get_index();
                if dirty[idx] {
                    emit_1q_native(q, &accum[idx], basis, &mut out)?;
                    accum[idx] = identity;
                    dirty[idx] = false;
                }
            }
            out.push(gate.clone());
        }
    }

    for idx in 0..num_qubits {
        if dirty[idx] {
            emit_1q_native(QubitId::new(idx), &accum[idx], basis, &mut out)?;
        }
    }
    Ok(out)
}

/// Cancels logically adjacent identical self-inverse 2-qubit gates (`Cx+Cx`, `Cz+Cz`).
///
/// @param gates Input gate slice.
/// @return Simplified gate vector with adjacent duplicate 2-qubit gates removed.
fn cancel_adjacent_2q_gates(gates: &[Gate]) -> Vec<Gate> {
    let len = gates.len();
    let mut active: Vec<Option<Gate>> = gates.iter().cloned().map(Some).collect();
    for i in 0..len {
        let Some(gate_i) = active[i].clone() else {
            continue;
        };
        if !matches!(gate_i, Gate::Cx { .. } | Gate::Cz { .. }) {
            continue;
        }
        let qi = gate_i.get_qubits();
        let mut partner = None;
        for (j, slot) in active.iter().enumerate().skip(i + 1) {
            let Some(gate_j) = slot else {
                continue;
            };
            let qj = gate_j.get_qubits();
            if qi.iter().any(|q| qj.contains(q)) {
                partner = Some(j);
                break;
            }
        }
        if let Some(j) = partner {
            if let Some(gate_j) = &active[j] {
                let cancels = match (&gate_i, gate_j) {
                    (
                        Gate::Cx {
                            control: c1,
                            target: t1,
                        },
                        Gate::Cx {
                            control: c2,
                            target: t2,
                        },
                    ) => c1 == c2 && t1 == t2,
                    (
                        Gate::Cz {
                            control: c1,
                            target: t1,
                        },
                        Gate::Cz {
                            control: c2,
                            target: t2,
                        },
                    ) => (c1 == c2 && t1 == t2) || (c1 == t2 && t1 == c2),
                    _ => false,
                };
                if cancels {
                    active[i] = None;
                    active[j] = None;
                }
            }
        }
    }
    active.into_iter().flatten().collect()
}

/// Returns `(qubit, 2x2 matrix)` if `gate` is a single-qubit unitary gate, otherwise `None`.
///
/// @param gate Core Quantum IR `Gate`.
/// @return `Some((QubitId, [Complex; 4]))` for 1-qubit gates, else `None`.
pub fn single_qubit_gate_matrix(gate: &Gate) -> Option<(QubitId, [Complex; 4])> {
    match *gate {
        Gate::H(q) => Some((
            q,
            [
                Complex::new(FRAC_1_SQRT_2, 0.0),
                Complex::new(FRAC_1_SQRT_2, 0.0),
                Complex::new(FRAC_1_SQRT_2, 0.0),
                Complex::new(-FRAC_1_SQRT_2, 0.0),
            ],
        )),
        Gate::X(q) => Some((q, [Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO])),
        Gate::Y(q) => Some((
            q,
            [
                Complex::ZERO,
                Complex::new(0.0, -1.0),
                Complex::I,
                Complex::ZERO,
            ],
        )),
        Gate::Z(q) => Some((
            q,
            [
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(-1.0, 0.0),
            ],
        )),
        Gate::S(q) => Some((q, [Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::I])),
        Gate::Sdg(q) => Some((
            q,
            [
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::new(0.0, -1.0),
            ],
        )),
        Gate::T(q) => Some((
            q,
            [
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_phase(FRAC_PI_4),
            ],
        )),
        Gate::Tdg(q) => Some((
            q,
            [
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_phase(-FRAC_PI_4),
            ],
        )),
        Gate::Phase(q, theta) => Some((
            q,
            [
                Complex::ONE,
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_phase(theta),
            ],
        )),
        Gate::Rx(q, theta) => {
            let (s, c) = (0.5 * theta).sin_cos();
            Some((
                q,
                [
                    Complex::new(c, 0.0),
                    Complex::new(0.0, -s),
                    Complex::new(0.0, -s),
                    Complex::new(c, 0.0),
                ],
            ))
        }
        Gate::Ry(q, theta) => {
            let (s, c) = (0.5 * theta).sin_cos();
            Some((
                q,
                [
                    Complex::new(c, 0.0),
                    Complex::new(-s, 0.0),
                    Complex::new(s, 0.0),
                    Complex::new(c, 0.0),
                ],
            ))
        }
        Gate::Rz(q, theta) => Some((
            q,
            [
                Complex::from_phase(-0.5 * theta),
                Complex::ZERO,
                Complex::ZERO,
                Complex::from_phase(0.5 * theta),
            ],
        )),
        _ => None,
    }
}

/// Multiplies two row-major $2 \times 2$ complex matrices `lhs * rhs`.
///
/// @param lhs Left $2 \times 2$ matrix.
/// @param rhs Right $2 \times 2$ matrix.
/// @return Product $2 \times 2$ matrix.
fn mul_2x2(lhs: &[Complex; 4], rhs: &[Complex; 4]) -> [Complex; 4] {
    [
        lhs[0] * rhs[0] + lhs[1] * rhs[2],
        lhs[0] * rhs[1] + lhs[1] * rhs[3],
        lhs[2] * rhs[0] + lhs[3] * rhs[2],
        lhs[2] * rhs[1] + lhs[3] * rhs[3],
    ]
}

/// Verifies that a $2 \times 2$ matrix is unitary within `UNITARITY_TOLERANCE`.
///
/// @param u Candidate $2 \times 2$ matrix.
/// @return `Ok(())` or `Err(String)`.
fn verify_2x2_unitary(u: &[Complex; 4]) -> Result<(), String> {
    let dag = [u[0].conj(), u[2].conj(), u[1].conj(), u[3].conj()];
    let prod = mul_2x2(&dag, u);
    let err = ((prod[0] - Complex::ONE).norm_sq()
        + prod[1].norm_sq()
        + prod[2].norm_sq()
        + (prod[3] - Complex::ONE).norm_sq())
    .sqrt();
    if err > UNITARITY_TOLERANCE {
        return Err(format!(
            "2x2 matrix is not unitary: ||U^dag U - I||_F = {:.6e}",
            err
        ));
    }
    Ok(())
}

/// Verifies that a square `Matrix` is unitary within `UNITARITY_TOLERANCE`.
///
/// @param u Candidate square `Matrix`.
/// @return `Ok(())` or `Err(String)`.
fn verify_matrix_unitary(u: &Matrix) -> Result<(), String> {
    let n = u.get_rows();
    if n != u.get_cols() {
        return Err(format!(
            "Unitary matrix must be square, got {}x{}",
            n,
            u.get_cols()
        ));
    }
    let prod = u.dagger().mul(u)?;
    let diff = prod.sub(&Matrix::identity(n))?;
    let err = diff.frobenius_norm();
    if err > UNITARITY_TOLERANCE * (n as f64) {
        return Err(format!(
            "Matrix is not unitary: ||U^dag U - I||_F = {:.6e}",
            err
        ));
    }
    Ok(())
}

/// Builds the $4 \times 4$ Magic Basis unitary $Q$.
///
/// @return Magic Basis `Matrix`.
fn build_magic_basis_matrix() -> Matrix {
    let s = FRAC_1_SQRT_2;
    Matrix::from_entries(
        4,
        4,
        vec![
            Complex::new(s, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(0.0, s),
            Complex::ZERO,
            Complex::new(0.0, s),
            Complex::new(s, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(0.0, s),
            Complex::new(-s, 0.0),
            Complex::ZERO,
            Complex::new(s, 0.0),
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(0.0, -s),
        ],
    )
    .expect("4x4 magic basis matrix is well-formed")
}

/// Computes the ordinary (unconjugated) transpose $A^T$ of a square `Matrix`.
///
/// @param mat Input matrix.
/// @return Transposed `Matrix`.
fn transpose_matrix(mat: &Matrix) -> Matrix {
    let rows = mat.get_rows();
    let cols = mat.get_cols();
    let mut out = Matrix::zeros(cols, rows);
    for r in 0..rows {
        for c in 0..cols {
            out.set(c, r, mat.get(r, c));
        }
    }
    out
}

/// Computes the exact complex determinant of a $4 \times 4$ matrix via cofactor expansion.
///
/// @param m $4 \times 4$ complex `Matrix`.
/// @return Complex determinant $\det(m)$.
fn determinant_4x4_complex(m: &Matrix) -> Complex {
    let mut det = Complex::ZERO;
    for c in 0..4 {
        let minor = minor_3x3_complex(m, 0, c);
        let term = m.get(0, c) * minor;
        if c % 2 == 0 {
            det += term;
        } else {
            det = det - term;
        }
    }
    det
}

/// Computes the $3 \times 3$ minor determinant omitting row `skip_r` and column `skip_c`.
///
/// @param m $4 \times 4$ complex `Matrix`.
/// @param skip_r Row index to omit.
/// @param skip_c Column index to omit.
/// @return Complex $3 \times 3$ minor determinant.
fn minor_3x3_complex(m: &Matrix, skip_r: usize, skip_c: usize) -> Complex {
    let mut sub = [[Complex::ZERO; 3]; 3];
    let mut sr = 0;
    for r in 0..4 {
        if r == skip_r {
            continue;
        }
        let mut sc = 0;
        for c in 0..4 {
            if c == skip_c {
                continue;
            }
            sub[sr][sc] = m.get(r, c);
            sc += 1;
        }
        sr += 1;
    }
    sub[0][0] * (sub[1][1] * sub[2][2] - sub[1][2] * sub[2][1])
        - sub[0][1] * (sub[1][0] * sub[2][2] - sub[1][2] * sub[2][0])
        + sub[0][2] * (sub[1][0] * sub[2][1] - sub[1][1] * sub[2][0])
}

/// Splits a complex symmetric $4 \times 4$ matrix into symmetrized real and imaginary parts.
///
/// @param m Complex symmetric $4 \times 4$ matrix.
/// @return Pair `(Re(m), Im(m))` of $4 \times 4$ real symmetric arrays.
fn split_real_imag_symmetric_4x4(m: &Matrix) -> ([[f64; 4]; 4], [[f64; 4]; 4]) {
    let mut re = [[0.0f64; 4]; 4];
    let mut im = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let avg = (m.get(r, c) + m.get(c, r)).scale(0.5);
            re[r][c] = avg.get_re();
            im[r][c] = avg.get_im();
        }
    }
    (re, im)
}

/// Simultaneously diagonalizes commuting real symmetric $4 \times 4$ matrices `r_mat` and `j_mat` in $SO(4)$.
///
/// First diagonalizes `r_mat` via real Jacobi rotations, sorts eigenvalues to group degenerate
/// subspaces, diagonalizes `j_mat` within each degenerate cluster, and enforces $\det(P) = +1$.
///
/// @param r_mat Real symmetric $4 \times 4$ matrix $R$.
/// @param j_mat Real symmetric $4 \times 4$ matrix $J$ commuting with $R$.
/// @return Real special orthogonal matrix $P \in SO(4)$.
fn simultaneous_real_diagonalize_4x4(r_mat: &[[f64; 4]; 4], j_mat: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let (r_vals, mut p) = real_symmetric_jacobi_4x4(r_mat);

    // Sort columns by eigenvalue of R so degenerate clusters are contiguous.
    let mut order = [0usize, 1, 2, 3];
    order.sort_by(|&a, &b| r_vals[a].total_cmp(&r_vals[b]));
    let mut p_sorted = [[0.0f64; 4]; 4];
    let mut r_sorted = [0.0f64; 4];
    for new_c in 0..4 {
        r_sorted[new_c] = r_vals[order[new_c]];
        for row in 0..4 {
            p_sorted[row][new_c] = p[row][order[new_c]];
        }
    }
    p = p_sorted;

    // Project J into P's eigenbasis: J' = P^T J P.
    let j_proj = conjugate_real_4x4(&p, j_mat);

    // Within each degenerate eigenvalue cluster of R, diagonalize the corresponding block of J'.
    let mut start = 0usize;
    while start < 4 {
        let mut end = start + 1;
        while end < 4 && (r_sorted[end] - r_sorted[start]).abs() <= CLUSTER_TOLERANCE {
            end += 1;
        }
        let block_len = end - start;
        if block_len >= 2 {
            let mut sub = vec![vec![0.0f64; block_len]; block_len];
            for i in 0..block_len {
                for k in 0..block_len {
                    sub[i][k] = 0.5 * (j_proj[start + i][start + k] + j_proj[start + k][start + i]);
                }
            }
            let sub_eig = real_symmetric_jacobi_small(&sub);
            // Multiply columns [start..end] of P by sub_eig.
            let old_p = p;
            for row in 0..4 {
                for c in 0..block_len {
                    let mut sum = 0.0;
                    for k in 0..block_len {
                        sum += old_p[row][start + k] * sub_eig[k][c];
                    }
                    p[row][start + c] = sum;
                }
            }
        }
        start = end;
    }

    // Enforce det(P) = +1 so P in SO(4).
    if determinant_4x4_real(&p) < 0.0 {
        for row in &mut p {
            row[0] = -row[0];
        }
    }
    p
}

/// Diagonalizes a real symmetric $4 \times 4$ matrix via cyclic Jacobi rotations.
///
/// @param mat Real symmetric $4 \times 4$ input.
/// @return Pair `(eigenvalues, eigenvectors)` with orthogonal columns.
fn real_symmetric_jacobi_4x4(mat: &[[f64; 4]; 4]) -> ([f64; 4], [[f64; 4]; 4]) {
    let mut a = *mat;
    let mut v = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..MAX_REAL_JACOBI_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..4 {
            for q in (p + 1)..4 {
                let apq = a[p][q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= 1e-14 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                let app = a[p][p] - t * apq;
                let aqq = a[q][q] + t * apq;
                a[p][p] = app;
                a[q][q] = aqq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..4 {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }
    ([a[0][0], a[1][1], a[2][2], a[3][3]], v)
}

/// Diagonalizes a small $d \times d$ ($d \le 4$) real symmetric matrix via Jacobi rotations.
///
/// @param mat Square symmetric matrix.
/// @return Orthogonal eigenvector matrix $V$ with columns as eigenvectors.
fn real_symmetric_jacobi_small(mat: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = mat.len();
    let mut a = mat.to_vec();
    let mut v = vec![vec![0.0f64; n]; n];
    for (i, row) in v.iter_mut().enumerate() {
        row[i] = 1.0;
    }
    for _ in 0..MAX_REAL_JACOBI_SWEEPS {
        let mut max_off = 0.0f64;
        for p in 0..n {
            for q in (p + 1)..n {
                let apq = a[p][q];
                if apq.abs() > max_off {
                    max_off = apq.abs();
                }
                if apq.abs() <= 1e-14 {
                    continue;
                }
                let tau = (a[q][q] - a[p][p]) / (2.0 * apq);
                let t = if tau >= 0.0 {
                    1.0 / (tau + (1.0 + tau * tau).sqrt())
                } else {
                    -1.0 / (-tau + (1.0 + tau * tau).sqrt())
                };
                let c = 1.0 / (1.0 + t * t).sqrt();
                let s = t * c;

                a[p][p] -= t * apq;
                a[q][q] += t * apq;
                a[p][q] = 0.0;
                a[q][p] = 0.0;
                for k in 0..n {
                    if k != p && k != q {
                        let akp = a[k][p];
                        let akq = a[k][q];
                        a[k][p] = c * akp - s * akq;
                        a[p][k] = a[k][p];
                        a[k][q] = s * akp + c * akq;
                        a[q][k] = a[k][q];
                    }
                }
                for row in &mut v {
                    let vp = row[p];
                    let vq = row[q];
                    row[p] = c * vp - s * vq;
                    row[q] = s * vp + c * vq;
                }
            }
        }
        if max_off <= 1e-14 {
            break;
        }
    }
    v
}

/// Computes $P^T M P$ for $4 \times 4$ real matrices.
///
/// @param p Orthogonal basis matrix $P$.
/// @param m Real matrix $M$.
/// @return Conjugated $4 \times 4$ real matrix.
fn conjugate_real_4x4(p: &[[f64; 4]; 4], m: &[[f64; 4]; 4]) -> [[f64; 4]; 4] {
    let mut tmp = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += m[r][k] * p[k][c];
            }
            tmp[r][c] = sum;
        }
    }
    let mut out = [[0.0f64; 4]; 4];
    for r in 0..4 {
        for c in 0..4 {
            let mut sum = 0.0;
            for k in 0..4 {
                sum += p[k][r] * tmp[k][c];
            }
            out[r][c] = sum;
        }
    }
    out
}

/// Computes the exact real determinant of a $4 \times 4$ matrix.
///
/// @param m $4 \times 4$ real array.
/// @return Real determinant.
fn determinant_4x4_real(m: &[[f64; 4]; 4]) -> f64 {
    let mut det = 0.0;
    for c in 0..4 {
        let mut sub = [[0.0f64; 3]; 3];
        for r in 1..4 {
            let mut sc = 0;
            for cc in 0..4 {
                if cc == c {
                    continue;
                }
                sub[r - 1][sc] = m[r][cc];
                sc += 1;
            }
        }
        let minor = sub[0][0] * (sub[1][1] * sub[2][2] - sub[1][2] * sub[2][1])
            - sub[0][1] * (sub[1][0] * sub[2][2] - sub[1][2] * sub[2][0])
            + sub[0][2] * (sub[1][0] * sub[2][1] - sub[1][1] * sub[2][0]);
        if c % 2 == 0 {
            det += m[0][c] * minor;
        } else {
            det -= m[0][c] * minor;
        }
    }
    det
}

/// Converts a $4 \times 4$ real array into a complex `Matrix`.
///
/// @param m $4 \times 4$ real array.
/// @return Complex $4 \times 4$ `Matrix`.
fn real_4x4_to_matrix(m: &[[f64; 4]; 4]) -> Matrix {
    let mut entries = Vec::with_capacity(16);
    for row in m {
        for &val in row {
            entries.push(Complex::new(val, 0.0));
        }
    }
    Matrix::from_entries(4, 4, entries).expect("4x4 real matrix has 16 entries")
}

/// Extracts the real parts of a $4 \times 4$ complex `Matrix`.
///
/// @param m $4 \times 4$ complex `Matrix`.
/// @return $4 \times 4$ real array.
fn extract_real_4x4(m: &Matrix) -> [[f64; 4]; 4] {
    let mut out = [[0.0f64; 4]; 4];
    for (r, row) in out.iter_mut().enumerate() {
        for (c, cell) in row.iter_mut().enumerate() {
            *cell = m.get(r, c).get_re();
        }
    }
    out
}

/// Factors a $4 \times 4$ local tensor-product unitary $M = A \otimes B$ into $(A, B) \in U(2) \times U(2)$.
///
/// Selects the maximum-norm $2 \times 2$ block of $M$ to normalize $B$ cleanly without SVD,
/// then recovers every entry $A_{rc} = \frac{1}{2} \operatorname{Tr}(B^\dagger M_{rc})$.
///
/// @param m $4 \times 4$ separable unitary `Matrix` ($A \otimes B$).
/// @return `Ok(([Complex; 4], [Complex; 4]))` representing `(A, B)`, or `Err(String)`.
fn factor_kronecker_4x4(m: &Matrix) -> Result<([Complex; 4], [Complex; 4]), String> {
    let mut best_block = [Complex::ZERO; 4];
    let mut best_norm_sq = -1.0f64;

    for br in 0..2 {
        for bc in 0..2 {
            let block = [
                m.get(2 * br, 2 * bc),
                m.get(2 * br, 2 * bc + 1),
                m.get(2 * br + 1, 2 * bc),
                m.get(2 * br + 1, 2 * bc + 1),
            ];
            let norm_sq: f64 = block.iter().map(|z| z.norm_sq()).sum();
            if norm_sq > best_norm_sq {
                best_norm_sq = norm_sq;
                best_block = block;
            }
        }
    }

    if best_norm_sq <= SYNTH_EPSILON {
        return Err("Cannot factor zero 4x4 matrix into Kronecker product".to_string());
    }

    // Any 2x2 unitary B satisfies ||B||_F^2 = 2.
    let scale = (2.0 / best_norm_sq).sqrt();
    let b = [
        best_block[0].scale(scale),
        best_block[1].scale(scale),
        best_block[2].scale(scale),
        best_block[3].scale(scale),
    ];

    let mut a = [Complex::ZERO; 4];
    for br in 0..2 {
        for bc in 0..2 {
            let block = [
                m.get(2 * br, 2 * bc),
                m.get(2 * br, 2 * bc + 1),
                m.get(2 * br + 1, 2 * bc),
                m.get(2 * br + 1, 2 * bc + 1),
            ];
            // (1/2) Tr(B^dag * block) = (1/2) sum_k conj(B_k) * block_k
            let tr = (b[0].conj() * block[0]
                + b[1].conj() * block[1]
                + b[2].conj() * block[2]
                + b[3].conj() * block[3])
                .scale(0.5);
            a[2 * br + bc] = tr;
        }
    }
    verify_2x2_unitary(&a)?;
    verify_2x2_unitary(&b)?;
    Ok((a, b))
}

/// Wraps an angle into `(-pi, pi]` (for top-level 1-qubit gates where global phase is unobservable).
///
/// @param angle Angle in radians.
/// @return Reduced angle in `(-pi, pi]`.
fn wrap_angle_2pi(angle: f64) -> f64 {
    let mut reduced = angle.rem_euclid(2.0 * PI);
    if reduced > PI {
        reduced -= 2.0 * PI;
    }
    reduced
}

/// Checks whether `angle` is an integer multiple of $4\pi$ within `SYNTH_EPSILON`.
///
/// @param angle Angle in radians.
/// @return `true` when $R(\text{angle}) = +I$ exactly.
fn is_zero_mod_4pi(angle: f64) -> bool {
    let mut reduced = angle.rem_euclid(4.0 * PI);
    if reduced > 2.0 * PI {
        reduced -= 4.0 * PI;
    }
    reduced.abs() <= SYNTH_EPSILON
}
