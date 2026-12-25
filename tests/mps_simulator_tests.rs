//! Comprehensive tests for Milestone 8: Matrix Product State (MPS) tensor-network simulator.
//!
//! Validates:
//! - Zero-dependency one-sided complex Jacobi Thin SVD accuracy, orthonormality, and truncation
//! - Differential oracle parity against exact `Statevector` across Bell, GHZ, QFT, Grover, IQP,
//!   non-adjacent Toffoli, and random non-Clifford circuits ($n = 2..10$)
//! - Exact bipartite von Neumann entanglement entropy against `DensityMatrix::partial_trace_b`
//! - 64-qubit non-Clifford VQE and 50-qubit non-Clifford IQP/chain simulation well under 1 second
//! - Honest SVD truncation tracking, fidelity lower bounds, and warning emission
//! - Dynamic mid-circuit measurement/reset feedback (`examples/dynamic_teleportation.ql`)
//! - CLI dispatch (`qlang mps` and `qlang eval --backend mps`) on 50-qubit and parametric programs
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::compile_source;
use q_lang::dispatch::dispatch_command;
use q_lang::iqp::circuit::build_iqp_circuit;
use q_lang::iqp::hypergraph::Hypergraph;
use q_lang::ir::circuit::{Circuit, Gate, QubitId, Readout, ReadoutKind};
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::mps::{
    run_mps_simulation, thin_svd, MpsState, DEFAULT_MPS_SVD_CUTOFF,
};
use q_lang::simulator::sampler::Sampler;
use q_lang::simulator::statevector::{verify_statevector_equivalence, Statevector};
use std::f64::consts::PI;
use std::fs;
use std::time::Instant;

/// Computes exact $\langle Z_q \rangle$ from a dense `Statevector` as a differential reference.
///
/// @param state Reference `Statevector`.
/// @param qubit Qubit index in `0..n`.
/// @return Exact $\langle Z_{\text{qubit}} \rangle \in [-1.0, 1.0]$.
fn statevector_expectation_z(state: &Statevector, qubit: usize) -> f64 {
    let mask = 1usize << qubit;
    state
        .get_amplitudes()
        .iter()
        .enumerate()
        .map(|(idx, amp)| {
            let p = amp.norm_sq();
            if (idx & mask) == 0 { p } else { -p }
        })
        .sum()
}

/// Computes Frobenius norm $\|A - B\|_F$ of two equal-length complex slices.
///
/// @param a First complex buffer.
/// @param b Second complex buffer.
/// @return Non-negative Frobenius distance.
fn frobenius_diff(a: &[Complex], b: &[Complex]) -> f64 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (x - y).norm_sq())
        .sum::<f64>()
        .sqrt()
}

#[test]
fn thin_svd_handles_tall_wide_square_complex_and_rank_deficient_matrices() {
    let test_shapes = [(6usize, 3usize), (3, 6), (5, 5), (4, 4)];
    let mut rng = Sampler::from_seed(0xC0FFEE_57D);

    for &(rows, cols) in &test_shapes {
        let mut mat = Vec::with_capacity(rows * cols);
        for _ in 0..(rows * cols) {
            let re = rng.next_unit_f64() * 2.0 - 1.0;
            let im = rng.next_unit_f64() * 2.0 - 1.0;
            mat.push(Complex::new(re, im));
        }

        let svd = thin_svd(&mat, rows, cols).expect("thin_svd must succeed");
        let rank = svd.get_rank();
        assert_eq!(rank, rows.min(cols));

        // Singular values must be non-negative and descending.
        let s = svd.get_singular_values();
        for w in s.windows(2) {
            assert!(w[0] >= w[1] - 1e-13, "singular values not sorted: {:?}", s);
        }

        // Reconstruct M_hat = U * Sigma * V^dagger and verify exact equality.
        let u = svd.get_u();
        let vt = svd.get_vt();
        let mut recon = vec![Complex::ZERO; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let mut acc = Complex::ZERO;
                for k in 0..rank {
                    acc += u[r * rank + k].scale(s[k]) * vt[k * cols + c];
                }
                recon[r * cols + c] = acc;
            }
        }
        let err = frobenius_diff(&mat, &recon);
        assert!(
            err < 1e-12,
            "SVD reconstruction error {:.3e} too large for {}x{}",
            err,
            rows,
            cols
        );

        // Verify U^dagger U = I_rank.
        let mut u_gram_err = 0.0f64;
        for i in 0..rank {
            for j in 0..rank {
                let mut dot = Complex::ZERO;
                for r in 0..rows {
                    dot += u[r * rank + i].conj() * u[r * rank + j];
                }
                let expected = if i == j { Complex::ONE } else { Complex::ZERO };
                u_gram_err += (dot - expected).norm_sq();
            }
        }
        assert!(
            u_gram_err.sqrt() < 1e-12,
            "U not orthonormal for {}x{}: {:.3e}",
            rows,
            cols,
            u_gram_err.sqrt()
        );

        // Verify V^dagger V = I_rank (rows of vt are orthonormal).
        let mut v_gram_err = 0.0f64;
        for i in 0..rank {
            for j in 0..rank {
                let mut dot = Complex::ZERO;
                for c in 0..cols {
                    dot += vt[i * cols + c] * vt[j * cols + c].conj();
                }
                let expected = if i == j { Complex::ONE } else { Complex::ZERO };
                v_gram_err += (dot - expected).norm_sq();
            }
        }
        assert!(
            v_gram_err.sqrt() < 1e-12,
            "V not orthonormal for {}x{}: {:.3e}",
            rows,
            cols,
            v_gram_err.sqrt()
        );
    }

    // Rank-1 complex matrix (3 degenerate zero singular values).
    let rows = 4;
    let cols = 4;
    let left = [
        Complex::new(1.0, 0.5),
        Complex::new(-0.3, 0.7),
        Complex::new(0.2, -0.9),
        Complex::new(0.4, 0.1),
    ];
    let right = [
        Complex::new(0.5, -0.2),
        Complex::new(0.8, 0.3),
        Complex::new(-0.1, 0.6),
        Complex::new(0.2, -0.4),
    ];
    let mut rank1 = vec![Complex::ZERO; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            rank1[r * cols + c] = left[r] * right[c].conj();
        }
    }
    let svd_r1 = thin_svd(&rank1, rows, cols).expect("rank-1 thin_svd");
    assert!(svd_r1.get_singular_values()[0] > 1.0);
    for &zero_s in &svd_r1.get_singular_values()[1..] {
        assert!(zero_s < 1e-12, "expected zero singular value, got {}", zero_s);
    }
    let trunc = svd_r1.truncate(1, 1e-12, true);
    assert_eq!(trunc.get_kept_rank(), 1);
    assert!(trunc.get_discarded_weight() < 1e-24);
    assert!(!trunc.was_bond_capped());
}

#[test]
fn differential_oracle_mps_matches_exact_statevector_across_algorithms() {
    // 1. Bell state (n = 2).
    let bell = Circuit::from_parts(
        "bell",
        2,
        vec![
            Gate::H(QubitId::new(0)),
            Gate::Cx {
                control: QubitId::new(0),
                target: QubitId::new(1),
            },
        ],
        vec![],
    );
    assert_mps_matches_statevector(&bell, 16);

    // 2. GHZ state (n = 6).
    let mut ghz_gates = vec![Gate::H(QubitId::new(0))];
    for i in 0..5 {
        ghz_gates.push(Gate::Cx {
            control: QubitId::new(i),
            target: QubitId::new(i + 1),
        });
    }
    let ghz = Circuit::from_parts("ghz6", 6, ghz_gates, vec![]);
    assert_mps_matches_statevector(&ghz, 16);

    // 3. 5-qubit QFT (non-adjacent CPhase + non-adjacent Swaps on non-trivial input state).
    let mut qft_gates = vec![
        Gate::Ry(QubitId::new(0), 0.7),
        Gate::Rx(QubitId::new(1), 1.3),
        Gate::T(QubitId::new(2)),
        Gate::H(QubitId::new(3)),
        Gate::Phase(QubitId::new(4), 0.42),
    ];
    let n_qft = 5usize;
    for i in 0..n_qft {
        qft_gates.push(Gate::H(QubitId::new(i)));
        for j in (i + 1)..n_qft {
            let angle = PI / ((1usize << (j - i)) as f64);
            qft_gates.push(Gate::CPhase {
                control: QubitId::new(j),
                target: QubitId::new(i),
                angle,
            });
        }
    }
    for i in 0..(n_qft / 2) {
        qft_gates.push(Gate::Swap(QubitId::new(i), QubitId::new(n_qft - 1 - i)));
    }
    let qft = Circuit::from_parts("qft5", n_qft, qft_gates, vec![]);
    assert_mps_matches_statevector(&qft, 32);

    // 4. 4-qubit Grover search compiled from .ql source.
    let grover_src = r#"
        let database: Array<Int> = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let found: SearchResult = database.quantumSearch(marked: [11]);
    "#;
    let grover_compiled = compile_source("grover4", grover_src).expect("compile grover4");
    assert_eq!(grover_compiled.get_optimized_circuit().get_num_qubits(), 4);
    assert_mps_matches_statevector(grover_compiled.get_optimized_circuit(), 32);

    // 5. 6-qubit IQP hypergraph circuit.
    let hg = Hypergraph::from_generators(
        6,
        &[
            vec![0, 1],
            vec![1, 2, 3],
            vec![2, 4],
            vec![0, 3, 5],
            vec![4, 5],
        ],
        "custom_iqp6",
    )
    .expect("valid hypergraph");
    let thetas = vec![0.31, -0.77, 1.12, 0.55, -0.43];
    let iqp_circ = build_iqp_circuit("iqp6", &hg, &thetas).expect("build iqp6");
    assert_mps_matches_statevector(&iqp_circ, 64);

    // 6. Non-adjacent Toffoli (Ccx) across distant qubits on n = 6 qubits.
    let ccx_gates = vec![
        Gate::Ry(QubitId::new(0), 1.1),
        Gate::H(QubitId::new(1)),
        Gate::Rx(QubitId::new(2), 0.9),
        Gate::Ry(QubitId::new(3), 1.7),
        Gate::H(QubitId::new(4)),
        Gate::Rz(QubitId::new(5), 0.6),
        Gate::Ccx {
            control_a: QubitId::new(0),
            control_b: QubitId::new(5),
            target: QubitId::new(2),
        },
        Gate::Ccx {
            control_a: QubitId::new(4),
            control_b: QubitId::new(1),
            target: QubitId::new(3),
        },
        Gate::Swap(QubitId::new(0), QubitId::new(4)),
    ];
    let ccx_circ = Circuit::from_parts("nonadj_ccx6", 6, ccx_gates, vec![]);
    assert_mps_matches_statevector(&ccx_circ, 64);

    // 7. Random 8-qubit non-Clifford parameterized circuit (Rx, Ry, Rz, T, Tdg, S, Sdg, Phase, Cx, Cz, CPhase).
    let mut rng = Sampler::from_seed(0xDEC0DE_88);
    let n_rand = 8usize;
    let mut rand_gates = Vec::new();
    for layer in 0..4 {
        for q in 0..n_rand {
            let theta = (rng.next_unit_f64() - 0.5) * 2.0 * PI;
            let phi = (rng.next_unit_f64() - 0.5) * 2.0 * PI;
            rand_gates.push(Gate::Ry(QubitId::new(q), theta));
            rand_gates.push(Gate::Rz(QubitId::new(q), phi));
            match (layer + q) % 5 {
                0 => rand_gates.push(Gate::T(QubitId::new(q))),
                1 => rand_gates.push(Gate::Tdg(QubitId::new(q))),
                2 => rand_gates.push(Gate::S(QubitId::new(q))),
                3 => rand_gates.push(Gate::Sdg(QubitId::new(q))),
                _ => rand_gates.push(Gate::Rx(QubitId::new(q), 0.37 * (q as f64 + 1.0))),
            }
        }
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n_rand {
            match (layer + q) % 3 {
                0 => rand_gates.push(Gate::Cx {
                    control: QubitId::new(q),
                    target: QubitId::new(q + 1),
                }),
                1 => rand_gates.push(Gate::Cz {
                    control: QubitId::new(q + 1),
                    target: QubitId::new(q),
                }),
                _ => rand_gates.push(Gate::CPhase {
                    control: QubitId::new(q),
                    target: QubitId::new(q + 1),
                    angle: 0.45 * (layer as f64 + 1.0),
                }),
            }
            q += 2;
        }
    }
    let rand_circ = Circuit::from_parts("random_nonclifford_8", n_rand, rand_gates, vec![]);
    assert_mps_matches_statevector(&rand_circ, 64);

    // 8. 10-qubit non-Clifford circuit (covers full n = 2..10 differential range).
    let n10 = 10usize;
    let mut gates10 = Vec::new();
    for q in 0..n10 {
        gates10.push(Gate::Ry(QubitId::new(q), 0.25 + 0.17 * (q as f64)));
        gates10.push(Gate::T(QubitId::new(q)));
    }
    for q in 0..(n10 - 1) {
        gates10.push(Gate::Cx {
            control: QubitId::new(q),
            target: QubitId::new(q + 1),
        });
    }
    for q in 0..n10 {
        gates10.push(Gate::Rx(QubitId::new(q), 0.4 + 0.09 * (q as f64)));
        gates10.push(Gate::Rz(QubitId::new(q), -0.3 + 0.11 * (q as f64)));
    }
    gates10.push(Gate::CPhase {
        control: QubitId::new(1),
        target: QubitId::new(8),
        angle: 0.73,
    });
    let circ10 = Circuit::from_parts("nonclifford_10", n10, gates10, vec![]);
    assert_mps_matches_statevector(&circ10, 64);
}

/// Asserts that `MpsState::simulate` matches `Statevector::simulate` to $> 0.9999999999$ fidelity
/// and agrees on every single-qubit $\langle Z_i \rangle$ expectation to $< 10^{-10}$.
///
/// @param circuit Reference static circuit ($n \le 16$).
/// @param max_bond Bond dimension cap large enough for exact representation.
fn assert_mps_matches_statevector(circuit: &Circuit, max_bond: usize) {
    let exact = Statevector::simulate(circuit).expect("Statevector simulate");
    let mut mps =
        MpsState::simulate(circuit, max_bond, DEFAULT_MPS_SVD_CUTOFF).expect("MPS simulate");
    let mps_sv = mps.to_statevector().expect("MPS to_statevector");

    let fidelity = verify_statevector_equivalence(&exact, &mps_sv, 1e-10).unwrap_or_else(|e| {
        panic!("Circuit '{}' diverged from Statevector: {}", circuit.get_name(), e)
    });
    assert!(
        fidelity > 0.9999999999,
        "Circuit '{}' fidelity {:.12} below threshold",
        circuit.get_name(),
        fidelity
    );
    assert!(
        mps.get_fidelity_lower_bound() > 0.9999999999,
        "Circuit '{}' unexpected truncation bound {:.12}",
        circuit.get_name(),
        mps.get_fidelity_lower_bound()
    );

    let mps_z = mps.all_z_expectations();
    for q in 0..circuit.get_num_qubits() {
        let exact_z = statevector_expectation_z(&exact, q);
        assert!(
            (mps_z[q] - exact_z).abs() < 1e-10,
            "Circuit '{}' <Z_{}> mismatch: mps={:.12}, exact={:.12}",
            circuit.get_name(),
            q,
            mps_z[q],
            exact_z
        );
    }
}

#[test]
fn exact_bipartite_entanglement_entropy_matches_density_matrix_partial_trace() {
    // 1. Product state |+>^{\otimes 4}: S = 0.0 on every bond.
    let prod = Circuit::from_parts(
        "product4",
        4,
        (0..4).map(|q| Gate::H(QubitId::new(q))).collect(),
        vec![],
    );
    let mut mps_prod = MpsState::simulate(&prod, 16, DEFAULT_MPS_SVD_CUTOFF).unwrap();
    for bond in 0..3 {
        assert!(
            mps_prod.bond_entanglement_entropy(bond).abs() < 1e-12,
            "Product state should have 0 entropy on bond {}",
            bond
        );
    }

    // 2. Bell pair: S = 1.0 bit.
    let bell = Circuit::from_parts(
        "bell",
        2,
        vec![
            Gate::H(QubitId::new(0)),
            Gate::Cx {
                control: QubitId::new(0),
                target: QubitId::new(1),
            },
        ],
        vec![],
    );
    let mut mps_bell = MpsState::simulate(&bell, 16, DEFAULT_MPS_SVD_CUTOFF).unwrap();
    assert!((mps_bell.bond_entanglement_entropy(0) - 1.0).abs() < 1e-12);

    // 3. 6-qubit GHZ state: S = 1.0 bit across EVERY cut 0..5.
    let mut ghz_gates = vec![Gate::H(QubitId::new(0))];
    for i in 0..5 {
        ghz_gates.push(Gate::Cx {
            control: QubitId::new(i),
            target: QubitId::new(i + 1),
        });
    }
    let ghz = Circuit::from_parts("ghz6", 6, ghz_gates, vec![]);
    let mut mps_ghz = MpsState::simulate(&ghz, 16, DEFAULT_MPS_SVD_CUTOFF).unwrap();
    for bond in 0..5 {
        let s = mps_ghz.bond_entanglement_entropy(bond);
        assert!(
            (s - 1.0).abs() < 1e-12,
            "GHZ bond {} entropy expected 1.0, got {:.12}",
            bond,
            s
        );
    }

    // 4. 4-qubit non-Clifford entangled ladder/cluster state compared against DensityMatrix::partial_trace_b.
    let cluster_gates = vec![
        Gate::Ry(QubitId::new(0), 0.9),
        Gate::Ry(QubitId::new(1), 1.4),
        Gate::Ry(QubitId::new(2), 0.7),
        Gate::Ry(QubitId::new(3), 1.2),
        Gate::Cz {
            control: QubitId::new(0),
            target: QubitId::new(1),
        },
        Gate::CPhase {
            control: QubitId::new(1),
            target: QubitId::new(2),
            angle: 1.85,
        },
        Gate::Cx {
            control: QubitId::new(2),
            target: QubitId::new(3),
        },
        Gate::Ry(QubitId::new(1), 0.8),
        Gate::Rx(QubitId::new(2), 1.1),
        Gate::Cx {
            control: QubitId::new(0),
            target: QubitId::new(1),
        },
        Gate::CPhase {
            control: QubitId::new(1),
            target: QubitId::new(2),
            angle: 0.95,
        },
        Gate::T(QubitId::new(3)),
        Gate::Cz {
            control: QubitId::new(2),
            target: QubitId::new(3),
        },
    ];
    let cluster = Circuit::from_parts("cluster4", 4, cluster_gates, vec![]);
    let exact_sv = Statevector::simulate(&cluster).unwrap();
    let rho = DensityMatrix::from_statevector(&exact_sv).unwrap();
    let mut mps_cluster = MpsState::simulate(&cluster, 16, DEFAULT_MPS_SVD_CUTOFF).unwrap();

    // Statevector uses little-endian (qubit 0 = LSB), whereas Matrix::partial_trace_b(dim_a, dim_b)
    // traces out the least-significant `dim_b` subsystem (qubits 0..=bond), leaving qubits (bond+1..n).
    for bond in 0..3 {
        let dim_b = 1usize << (bond + 1);
        let dim_a = 1usize << (4 - (bond + 1));
        let reduced = rho.partial_trace_b(dim_a, dim_b).unwrap();
        let exact_s = reduced.von_neumann_entropy().unwrap();
        let mps_s = mps_cluster.bond_entanglement_entropy(bond);
        assert!(
            (mps_s - exact_s).abs() < 1e-10,
            "Bond {} entropy mismatch: mps={:.12}, exact_dm={:.12}",
            bond,
            mps_s,
            exact_s
        );
    }
}

#[test]
fn simulates_64_qubit_non_clifford_vqe_and_50_qubit_iqp_chain_fast_and_exact() {
    let n = 64usize;
    let thetas: Vec<f64> = (0..n).map(|i| 0.15 + 0.011 * (i as f64)).collect();
    let phis: Vec<f64> = (0..n).map(|i| 0.25 + 0.03 * (i as f64)).collect();

    // 64-qubit non-Clifford hardware-efficient VQE layer:
    // Ry(theta_i) + Rz(phi_i) -> CX chain (0->1->...->63) -> T(q_i) -> Rz(phi_i/2).
    // Analytic expectations:
    //   <Z_0>  = cos(theta_0)
    //   <Z_63> = prod_{i=0}^{63} cos(theta_i)
    let mut gates = Vec::with_capacity(n * 4);
    for i in 0..n {
        gates.push(Gate::Ry(QubitId::new(i), thetas[i]));
        gates.push(Gate::Rz(QubitId::new(i), phis[i]));
    }
    for i in 0..(n - 1) {
        gates.push(Gate::Cx {
            control: QubitId::new(i),
            target: QubitId::new(i + 1),
        });
    }
    for i in 0..n {
        gates.push(Gate::T(QubitId::new(i)));
        gates.push(Gate::Rz(QubitId::new(i), 0.5 * phis[i]));
    }
    let circuit_64 = Circuit::from_parts(
        "vqe_64_nonclifford",
        n,
        gates,
        vec![Readout::new(
            "ends",
            vec![QubitId::new(0), QubitId::new(63)],
            ReadoutKind::Bitstring,
        )],
    );

    let start = Instant::now();
    let report = run_mps_simulation(&circuit_64, 16, DEFAULT_MPS_SVD_CUTOFF, 1024, 1337)
        .expect("64-qubit MPS simulation must succeed");
    let elapsed = start.elapsed();

    assert!(
        elapsed.as_secs_f64() < 1.0,
        "64-qubit non-Clifford MPS took {:.3}s (expected < 1.0s)",
        elapsed.as_secs_f64()
    );
    assert_eq!(report.get_num_qubits(), 64);
    assert!(
        report.get_fidelity_lower_bound() > 0.999999,
        "Expected near-unit fidelity bound, got {:.12}",
        report.get_fidelity_lower_bound()
    );
    assert!(report.get_warnings().is_empty());

    let expected_z0 = thetas[0].cos();
    let expected_z63: f64 = thetas.iter().map(|t| t.cos()).product();
    let z = report.get_z_expectations();
    assert!(
        (z[0] - expected_z0).abs() < 1e-11,
        "<Z_0> mismatch: got {:.12}, expected {:.12}",
        z[0],
        expected_z0
    );
    assert!(
        (z[63] - expected_z63).abs() < 1e-11,
        "<Z_63> mismatch: got {:.12}, expected {:.12}",
        z[63],
        expected_z63
    );

    // Check multi-shot sampling consistency with exact <Z_0> (1024 shots -> SE <= 0.032).
    let ro = &report.get_readouts()[0];
    let mut emp_z0 = 0.0f64;
    let total_shots: usize = ro.get_counts().values().sum();
    assert_eq!(total_shots, 1024);
    for (bitstr, &cnt) in ro.get_counts() {
        // MSB-first over [q0, q63]: last char is q0!
        let q0_char = bitstr.chars().last().unwrap();
        emp_z0 += (cnt as f64) * if q0_char == '0' { 1.0 } else { -1.0 };
    }
    emp_z0 /= total_shots as f64;
    assert!(
        (emp_z0 - expected_z0).abs() < 0.12,
        "Sampled <Z_0> = {:.4} diverged from exact {:.4}",
        emp_z0,
        expected_z0
    );

    // 50-qubit non-Clifford IQP / adiabatic transverse-field chain (2 layers, higher entanglement).
    let n50 = 50usize;
    let mut gates50 = Vec::new();
    for q in 0..n50 {
        gates50.push(Gate::H(QubitId::new(q)));
    }
    for step in 0..2 {
        let s = (step as f64 + 1.0) / 2.0;
        for q in 0..(n50 - 1) {
            gates50.push(Gate::CPhase {
                control: QubitId::new(q),
                target: QubitId::new(q + 1),
                angle: 1.25 * s,
            });
        }
        for q in 0..n50 {
            gates50.push(Gate::Rx(QubitId::new(q), 0.7 * (1.0 - 0.5 * s)));
            gates50.push(Gate::T(QubitId::new(q)));
        }
    }
    let circ50 = Circuit::from_parts("adiabatic_iqp_50", n50, gates50, vec![]);
    let t50 = Instant::now();
    let rep50 = run_mps_simulation(&circ50, 16, DEFAULT_MPS_SVD_CUTOFF, 256, 2025)
        .expect("50-qubit non-Clifford MPS must succeed");
    assert!(
        t50.elapsed().as_secs_f64() < 1.0,
        "50-qubit non-Clifford chain took {:.3}s (expected < 1.0s)",
        t50.elapsed().as_secs_f64()
    );
    assert_eq!(rep50.get_num_qubits(), 50);
    assert!(rep50.get_fidelity_lower_bound() > 0.999999);
    assert!(rep50.get_max_bond_reached() >= 4);
    assert!(rep50.get_max_entanglement_entropy() > 0.1);

    // 100-qubit non-Clifford chain verifying 100+ qubit scalability in < 1s.
    let n100 = 100usize;
    let mut gates100 = Vec::with_capacity(n100 * 3);
    for q in 0..n100 {
        gates100.push(Gate::Ry(QubitId::new(q), 0.2 + 0.005 * (q as f64)));
        gates100.push(Gate::T(QubitId::new(q)));
    }
    for q in 0..(n100 - 1) {
        gates100.push(Gate::Cx {
            control: QubitId::new(q),
            target: QubitId::new(q + 1),
        });
    }
    let circ100 = Circuit::from_parts("nonclifford_100", n100, gates100, vec![]);
    let t100 = Instant::now();
    let rep100 = run_mps_simulation(&circ100, 16, DEFAULT_MPS_SVD_CUTOFF, 128, 100)
        .expect("100-qubit non-Clifford MPS must succeed");
    assert!(
        t100.elapsed().as_secs_f64() < 1.0,
        "100-qubit non-Clifford chain took {:.3}s (expected < 1.0s)",
        t100.elapsed().as_secs_f64()
    );
    assert_eq!(rep100.get_num_qubits(), 100);
    assert!(rep100.get_fidelity_lower_bound() > 0.999999);
    let expected_z0_100 = (0.2f64).cos();
    let expected_z99_100: f64 = (0..n100).map(|q| (0.2 + 0.005 * (q as f64)).cos()).product();
    assert!((rep100.get_z_expectations()[0] - expected_z0_100).abs() < 1e-11);
    assert!((rep100.get_z_expectations()[99] - expected_z99_100).abs() < 1e-11);
}

#[test]
fn honest_truncation_tracks_fidelity_lower_bound_emits_warning_and_recovers() {
    // 6-qubit high-entanglement non-Clifford brick-wall circuit (max Schmidt rank = 8 at center cut).
    let n = 6usize;
    let mut gates = Vec::new();
    let mut rng = Sampler::from_seed(0xBAD_B0AD);
    for layer in 0..5 {
        for q in 0..n {
            gates.push(Gate::Ry(QubitId::new(q), 0.6 + 1.7 * rng.next_unit_f64()));
            gates.push(Gate::Rz(QubitId::new(q), 0.4 + 1.9 * rng.next_unit_f64()));
            gates.push(Gate::T(QubitId::new(q)));
        }
        let start = layer % 2;
        let mut q = start;
        while q + 1 < n {
            gates.push(Gate::Cx {
                control: QubitId::new(q),
                target: QubitId::new(q + 1),
            });
            gates.push(Gate::CPhase {
                control: QubitId::new(q),
                target: QubitId::new(q + 1),
                angle: 0.85,
            });
            q += 2;
        }
    }
    let circuit = Circuit::from_parts("high_entanglement_6", n, gates, vec![]);
    let exact = Statevector::simulate(&circuit).expect("exact statevector");

    // Tiny bond cap chi = 2 must truncate heavily and emit an honest warning.
    let mps_capped = MpsState::simulate(&circuit, 2, DEFAULT_MPS_SVD_CUTOFF).unwrap();
    let report_capped =
        run_mps_simulation(&circuit, 2, DEFAULT_MPS_SVD_CUTOFF, 128, 42).unwrap();

    assert!(
        report_capped.get_truncation_count() > 0,
        "Expected truncation_count > 0 at max_bond=2"
    );
    assert!(
        report_capped.get_fidelity_lower_bound() < 0.99,
        "Expected fidelity_lower_bound < 0.99 at max_bond=2, got {:.6}",
        report_capped.get_fidelity_lower_bound()
    );
    assert!(
        !report_capped.get_warnings().is_empty(),
        "Expected truncation warning when fidelity_lower_bound < 0.99"
    );
    assert!(
        report_capped.get_warnings()[0].contains("truncated significant entanglement"),
        "Unexpected warning text: {}",
        report_capped.get_warnings()[0]
    );

    let sv_capped = mps_capped.to_statevector().unwrap();
    let mut overlap = Complex::ZERO;
    for (&a, &b) in exact.get_amplitudes().iter().zip(sv_capped.get_amplitudes().iter()) {
        overlap += a.conj() * b;
    }
    let true_fidelity_capped = overlap.norm_sq();
    assert!(
        true_fidelity_capped < 0.99,
        "Capped chi=2 state should genuinely lose fidelity (got {:.6})",
        true_fidelity_capped
    );
    assert!(
        true_fidelity_capped >= report_capped.get_fidelity_lower_bound() - 0.15,
        "Tracked lower bound {:.6} should track true overlap {:.6} honestly",
        report_capped.get_fidelity_lower_bound(),
        true_fidelity_capped
    );

    // Exact single-truncation identity test: for a single truncated SVD cut,
    // true overlap |<psi_exact | psi_mps>|^2 == 1 - discarded_weight == fidelity_lower_bound!
    let single_cut_gates = vec![
        Gate::Ry(QubitId::new(0), 1.1),
        Gate::Cx {
            control: QubitId::new(0),
            target: QubitId::new(2),
        },
        Gate::Ry(QubitId::new(1), 1.3),
        Gate::Cx {
            control: QubitId::new(1),
            target: QubitId::new(3),
        },
        // Adjacent 2-qubit gate on center cut (1, 2) with exact Schmidt rank 4 -> capped to chi = 2.
        Gate::CPhase {
            control: QubitId::new(1),
            target: QubitId::new(2),
            angle: 0.7,
        },
    ];
    let exact_cut = Circuit::from_parts("single_cut", 4, single_cut_gates, vec![]);
    let exact_cut_sv = Statevector::simulate(&exact_cut).unwrap();
    let mut mps_single_cut = MpsState::new(4, 8, DEFAULT_MPS_SVD_CUTOFF);
    for g in &exact_cut.get_gates()[..4] {
        mps_single_cut.apply_gate(g).unwrap();
    }
    assert_eq!(mps_single_cut.get_truncation_count(), 0);
    mps_single_cut.set_max_bond(2);
    mps_single_cut.apply_gate(&exact_cut.get_gates()[4]).unwrap();
    assert_eq!(mps_single_cut.get_truncation_count(), 1);
    let single_cut_sv = mps_single_cut.to_statevector().unwrap();
    let mut single_overlap = Complex::ZERO;
    for (&a, &b) in exact_cut_sv
        .get_amplitudes()
        .iter()
        .zip(single_cut_sv.get_amplitudes().iter())
    {
        single_overlap += a.conj() * b;
    }
    let single_true_fid = single_overlap.norm_sq();
    assert!(
        (single_true_fid - mps_single_cut.get_fidelity_lower_bound()).abs() < 1e-11,
        "Single-cut exact identity failed: true_fid={:.12}, tracked_bound={:.12}",
        single_true_fid,
        mps_single_cut.get_fidelity_lower_bound()
    );

    // Raising max_bond to 16 recovers exact fidelity 1.0 with zero truncations and zero warnings!
    let mps_exact = MpsState::simulate(&circuit, 16, DEFAULT_MPS_SVD_CUTOFF).unwrap();
    let report_exact =
        run_mps_simulation(&circuit, 16, DEFAULT_MPS_SVD_CUTOFF, 128, 42).unwrap();
    assert_eq!(report_exact.get_truncation_count(), 0);
    assert!(report_exact.get_fidelity_lower_bound() > 0.9999999999);
    assert!(report_exact.get_warnings().is_empty());

    let sv_recovered = mps_exact.to_statevector().unwrap();
    let fid_recovered =
        verify_statevector_equivalence(&exact, &sv_recovered, 1e-10).expect("exact recovery");
    assert!(fid_recovered > 0.9999999999);
}

#[test]
fn dynamic_mid_circuit_teleportation_reproduces_exact_outcomes_in_mps() {
    let source = fs::read_to_string("examples/dynamic_teleportation.ql")
        .expect("read examples/dynamic_teleportation.ql");
    let compiled = compile_source("dynamic_teleportation", &source).expect("compile teleportation");
    let circuit = compiled.get_optimized_circuit();
    assert!(circuit.is_dynamic());

    let report =
        run_mps_simulation(circuit, 16, DEFAULT_MPS_SVD_CUTOFF, 64, 42).expect("MPS dynamic run");
    assert!(report.is_dynamic());
    assert_eq!(report.get_shots(), 64);
    assert!(report.get_fidelity_lower_bound() > 0.999999);
    assert!(report.get_warnings().is_empty());

    let teleport = report
        .get_readouts()
        .iter()
        .find(|r| r.get_name() == "teleport_verified")
        .expect("teleport_verified readout");
    assert_eq!(teleport.get_most_likely_bitstring(), "0");
    assert_eq!(teleport.get_counts().get("0").copied(), Some(64));

    let reused = report
        .get_readouts()
        .iter()
        .find(|r| r.get_name() == "reused_q0")
        .expect("reused_q0 readout");
    assert_eq!(reused.get_most_likely_bitstring(), "1");
    assert_eq!(reused.get_counts().get("1").copied(), Some(64));
}

#[test]
fn cli_dispatch_mps_and_eval_backend_mps_work_on_50_qubit_and_parametric_vqe() {
    // 1. 50-qubit non-Clifford program via `qlang mps` and `qlang eval --backend mps`.
    let code_50 = r#"
        let q = QRegister(50);
        for i in 0..50 {
            ry(q[i], 0.35);
            t(q[i]);
        }
        for i in 0..49 {
            cx(q[i], q[i + 1]);
        }
        let r = q.measureAll();
    "#;

    let mps_json = dispatch_command(&[
        "mps".to_string(),
        "--code".to_string(),
        code_50.to_string(),
        "--max-bond".to_string(),
        "16".to_string(),
        "--shots".to_string(),
        "128".to_string(),
        "--seed".to_string(),
        "7".to_string(),
    ])
    .expect("qlang mps 50-qubit dispatch");

    assert!(mps_json.contains("\"backend\":\"mps_tensor_network\""));
    assert!(mps_json.contains("\"numQubits\":50"));
    assert!(mps_json.contains("\"maxBondConfig\":16"));
    assert!(mps_json.contains("\"truncationCount\":0"));
    assert!(mps_json.contains("\"fidelityLowerBound\":1.000000000000"));
    assert!(mps_json.contains("\"warnings\":[]"));

    let eval_mps_json = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        code_50.to_string(),
        "--backend".to_string(),
        "mps".to_string(),
        "--max-bond".to_string(),
        "16".to_string(),
        "--shots".to_string(),
        "128".to_string(),
        "--seed".to_string(),
        "7".to_string(),
    ])
    .expect("qlang eval --backend mps 50-qubit dispatch");
    assert_eq!(mps_json, eval_mps_json);

    // 2. Parametric VQE example with --bind via `qlang mps`.
    let vqe_source = fs::read_to_string("examples/parametric_vqe.ql")
        .expect("read examples/parametric_vqe.ql");
    let vqe_json = dispatch_command(&[
        "mps".to_string(),
        "--code".to_string(),
        vqe_source.clone(),
        "--bind".to_string(),
        "0.4,0.8,1.2,1.6".to_string(),
        "--max-bond".to_string(),
        "16".to_string(),
        "--shots".to_string(),
        "256".to_string(),
        "--seed".to_string(),
        "99".to_string(),
    ])
    .expect("qlang mps parametric_vqe dispatch");

    assert!(vqe_json.contains("\"backend\":\"mps_tensor_network\""));
    assert!(vqe_json.contains("\"numQubits\":4"));
    assert!(vqe_json.contains("\"fidelityLowerBound\":1.000000000000"));
    assert!(vqe_json.contains("\"warnings\":[]"));

    // Cross-check bound VQE MPS directly against exact Statevector.
    let compiled_vqe = compile_source("parametric_vqe", &vqe_source).unwrap();
    let bound_vqe = compiled_vqe
        .get_optimized_circuit()
        .bind(&[0.4, 0.8, 1.2, 1.6])
        .unwrap();
    assert_mps_matches_statevector(&bound_vqe, 16);

    // 3. Verify native `qlang` CLI binary handles `qlang mps` and `qlang run --backend mps`.
    let bin = env!("CARGO_BIN_EXE_qlang");
    let out_mps = std::process::Command::new(bin)
        .args([
            "mps",
            "examples/parametric_vqe.ql",
            "--bind",
            "0.4,0.8,1.2,1.6",
            "--max-bond",
            "16",
            "--shots",
            "64",
            "--seed",
            "11",
        ])
        .output()
        .expect("run qlang mps binary");
    assert!(
        out_mps.status.success(),
        "qlang mps failed: {}",
        String::from_utf8_lossy(&out_mps.stderr)
    );
    let stdout_mps = String::from_utf8_lossy(&out_mps.stdout);
    assert!(stdout_mps.contains("\"backend\":\"mps_tensor_network\""));
    assert!(stdout_mps.contains("\"numQubits\":4"));

    let out_run = std::process::Command::new(bin)
        .args([
            "run",
            "examples/dynamic_teleportation.ql",
            "--backend",
            "mps",
            "--max-bond",
            "16",
            "--shots",
            "32",
            "--seed",
            "19",
        ])
        .output()
        .expect("run qlang run --backend mps binary");
    assert!(
        out_run.status.success(),
        "qlang run --backend mps failed: {}",
        String::from_utf8_lossy(&out_run.stderr)
    );
    let stdout_run = String::from_utf8_lossy(&out_run.stdout);
    assert!(stdout_run.contains("\"backend\":\"mps_tensor_network\""));
    assert!(stdout_run.contains("\"isDynamic\":true"));
    assert!(stdout_run.contains("\"name\":\"teleport_verified\""));
}

#[test]
fn measurement_collapses_ghz_entanglement_and_handles_edge_cases() {
    // 1. Measuring any qubit of a 5-qubit GHZ state collapses entanglement entropy on EVERY bond to 0.
    let mut ghz = MpsState::new(5, 16, DEFAULT_MPS_SVD_CUTOFF);
    ghz.apply_gate(&Gate::H(QubitId::new(0))).unwrap();
    for i in 0..4 {
        ghz.apply_gate(&Gate::Cx {
            control: QubitId::new(i),
            target: QubitId::new(i + 1),
        })
        .unwrap();
    }
    for bond in 0..4 {
        assert!((ghz.bond_entanglement_entropy(bond) - 1.0).abs() < 1e-12);
    }
    let mut rng = Sampler::from_seed(42);
    let outcome = ghz.measure_qubit(2, &mut rng);
    for bond in 0..4 {
        assert!(
            ghz.bond_entanglement_entropy(bond) < 1e-12,
            "Collapsed GHZ bond {} still had entropy {:.6}",
            bond,
            ghz.bond_entanglement_entropy(bond)
        );
    }
    let expected_z = if outcome == 0 { 1.0 } else { -1.0 };
    for q in 0..5 {
        assert!((ghz.expectation_z(q) - expected_z).abs() < 1e-12);
    }

    // 2. 1-qubit and 0-qubit edge cases and error guards.
    let c1 = Circuit::from_parts("one_q", 1, vec![Gate::Ry(QubitId::new(0), 1.2)], vec![]);
    assert_mps_matches_statevector(&c1, 4);

    let c0 = Circuit::from_parts("zero_q", 0, vec![], vec![]);
    let rep0 = run_mps_simulation(&c0, 4, DEFAULT_MPS_SVD_CUTOFF, 16, 1).unwrap();
    assert_eq!(rep0.get_num_qubits(), 0);
    assert!(rep0.get_z_expectations().is_empty());

    assert!(run_mps_simulation(&c1, 0, DEFAULT_MPS_SVD_CUTOFF, 16, 1).is_err());
    let big = MpsState::new(17, 4, DEFAULT_MPS_SVD_CUTOFF);
    assert!(big.to_statevector().is_err());
}
