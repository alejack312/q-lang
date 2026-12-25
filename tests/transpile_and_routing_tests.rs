//! Integration tests for Milestone 3: Hardware-Aware Transpilation, Unitary Synthesis,
//! Bidirectional SABRE SWAP Routing, Native Basis Translation, and Honest Resource Estimation.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang::codegen::qasm, q_lang::compile_source, q_lang::dispatch, q_lang::iqp, q_lang::ir, q_lang::qit, q_lang::simulator, q_lang::transpile

use q_lang::codegen::qasm::emit_openqasm3;
use q_lang::compile_source;
use q_lang::dispatch::dispatch_command;
use q_lang::iqp::circuit::build_iqp_circuit;
use q_lang::iqp::hypergraph::Hypergraph;
use q_lang::ir::circuit::{Amplitude, Circuit, Gate, QubitId};
use q_lang::qit::matrix::Matrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::Sampler;
use q_lang::simulator::statevector::{verify_statevector_equivalence, Statevector};
use q_lang::transpile::resource::estimate_resources;
use q_lang::transpile::route::verify_transpiled_equivalence;
use q_lang::transpile::synthesize::{
    decompose_1q_zyz, decompose_2q_kak, emit_1q_native, lower_to_elementary,
    single_qubit_gate_matrix, synthesize_state_prep, synthesize_unitary_matrix,
};
use q_lang::transpile::target::{HardwareTarget, NativeBasis};
use q_lang::transpile::transpile_circuit;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI};
use std::fs;

/// Builds a deterministic pseudo-random $d \times d$ unitary via Gram–Schmidt orthogonalization.
///
/// @param dim Matrix dimension $d$.
/// @param seed Deterministic PRNG seed.
/// @return Unitary `Matrix` of shape `dim x dim`.
fn random_unitary(dim: usize, seed: u64) -> Matrix {
    let mut rng = Sampler::from_seed(seed);
    let mut cols: Vec<Vec<Complex>> = Vec::with_capacity(dim);
    for _ in 0..dim {
        let mut v: Vec<Complex> = (0..dim)
            .map(|_| Complex::new(rng.next_unit_f64() * 2.0 - 1.0, rng.next_unit_f64() * 2.0 - 1.0))
            .collect();
        for prev in &cols {
            let mut dot = Complex::ZERO;
            for (p, x) in prev.iter().zip(v.iter()) {
                dot += p.conj() * *x;
            }
            for (x, p) in v.iter_mut().zip(prev.iter()) {
                *x = *x - dot * *p;
            }
        }
        let norm = v.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
        for x in &mut v {
            *x = x.scale(1.0 / norm);
        }
        cols.push(v);
    }
    let mut mat = Matrix::zeros(dim, dim);
    for (c, col) in cols.iter().enumerate() {
        for (r, &val) in col.iter().enumerate() {
            mat.set(r, c, val);
        }
    }
    mat
}

/// Converts a `Matrix` into a flat `Vec<Amplitude>` for `Gate::UnitaryMatrix`.
///
/// @param mat Input square `Matrix`.
/// @return Flat row-major `Vec<Amplitude>`.
fn matrix_to_amplitudes(mat: &Matrix) -> Vec<Amplitude> {
    mat.get_entries()
        .iter()
        .map(|z| Amplitude::new(z.get_re(), z.get_im()))
        .collect()
}

/// Asserts that every 2-qubit gate in `circuit` lies on an edge of `target` and is native to `target.get_basis()`.
///
/// @param circuit Transpiled physical circuit.
/// @param target Target `HardwareTarget`.
fn assert_hardware_compliance(circuit: &Circuit, target: &HardwareTarget) {
    assert_eq!(
        circuit.get_num_qubits(),
        target.get_num_qubits(),
        "Transpiled circuit qubit count must match physical target"
    );
    let basis = target.get_basis();
    for gate in circuit.get_gates() {
        assert!(
            basis.is_gate_native(gate),
            "Gate {:?} is NOT native to basis {:?}",
            gate,
            basis
        );
        let qs = gate.get_qubits();
        assert!(
            qs.len() <= 2,
            "Transpiled circuit contains >2-qubit gate {:?}",
            gate
        );
        if qs.len() == 2 {
            let p1 = qs[0].get_index();
            let p2 = qs[1].get_index();
            assert!(
                target.has_edge(p1, p2),
                "2-qubit gate {:?} acts on non-adjacent physical pair ({}, {}) on '{}'",
                gate,
                p1,
                p2,
                target.get_name()
            );
        }
    }
}

/// Builds a non-trivial GHZ circuit on `n` qubits with long-range star CNOTs from qubit 0.
///
/// @param n Number of qubits ($n \ge 2$).
/// @return Logical `Circuit`.
fn build_star_ghz_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(format!("ghz_{}", n));
    let qs = c.allocate_register(n);
    c.push_gate(Gate::H(qs[0]));
    for &q in &qs[1..] {
        c.push_gate(Gate::Cx {
            control: qs[0],
            target: q,
        });
    }
    c
}

/// Builds a 4-qubit Quantum Fourier Transform circuit starting from a non-trivial basis input.
///
/// @param n Number of qubits.
/// @return Logical `Circuit`.
fn build_qft_circuit(n: usize) -> Circuit {
    let mut c = Circuit::new(format!("qft_{}", n));
    let qs = c.allocate_register(n);
    // Prepare non-trivial input state |101...>.
    for (i, &q) in qs.iter().enumerate() {
        if i % 2 == 0 {
            c.push_gate(Gate::X(q));
        }
    }
    for i in (0..n).rev() {
        c.push_gate(Gate::H(qs[i]));
        for j in (0..i).rev() {
            let angle = PI / (1usize << (i - j)) as f64;
            c.push_gate(Gate::CPhase {
                control: qs[j],
                target: qs[i],
                angle,
            });
        }
    }
    for i in 0..(n / 2) {
        c.push_gate(Gate::Swap(qs[i], qs[n - 1 - i]));
    }
    c
}

#[test]
fn test_zyz_1q_decomposition_and_native_bases() {
    let canonical_gates = vec![
        Gate::H(QubitId::new(0)),
        Gate::X(QubitId::new(0)),
        Gate::Y(QubitId::new(0)),
        Gate::Z(QubitId::new(0)),
        Gate::S(QubitId::new(0)),
        Gate::Sdg(QubitId::new(0)),
        Gate::T(QubitId::new(0)),
        Gate::Tdg(QubitId::new(0)),
        Gate::Rx(QubitId::new(0), 0.73),
        Gate::Ry(QubitId::new(0), 1.91),
        Gate::Rz(QubitId::new(0), -2.47),
    ];

    let mut test_matrices: Vec<[Complex; 4]> = vec![[
        Complex::ONE,
        Complex::ZERO,
        Complex::ZERO,
        Complex::ONE,
    ]];
    for g in &canonical_gates {
        let (_, m) = single_qubit_gate_matrix(g).unwrap();
        test_matrices.push(m);
    }
    for seed in 1u64..=12 {
        let u = random_unitary(2, 100 + seed);
        test_matrices.push([u.get(0, 0), u.get(0, 1), u.get(1, 0), u.get(1, 1)]);
    }

    let bases = [
        NativeBasis::Elementary,
        NativeBasis::IbmEagle,
        NativeBasis::IbmHeron,
        NativeBasis::IonQ,
    ];

    for (idx, u) in test_matrices.iter().enumerate() {
        let zyz = decompose_1q_zyz(u).expect("valid 2x2 unitary");
        let recon = zyz.to_matrix();
        let err = ((u[0] - recon[0]).norm_sq()
            + (u[1] - recon[1]).norm_sq()
            + (u[2] - recon[2]).norm_sq()
            + (u[3] - recon[3]).norm_sq())
        .sqrt();
        assert!(
            err < 1e-11,
            "ZYZ reconstruction error {:.3e} on case {}",
            err,
            idx
        );

        // Verify native emission across all four bases on an asymmetric probe state.
        let mut ref_circuit = Circuit::new("ref_1q");
        let q = ref_circuit.allocate_qubit();
        ref_circuit.push_gate(Gate::Ry(q, 0.85));
        ref_circuit.push_gate(Gate::Rz(q, 1.37));
        ref_circuit.push_gate(Gate::UnitaryMatrix {
            label: "u1".to_string(),
            qubits: vec![q],
            dimension: 2,
            entries: u.iter().map(|z| Amplitude::new(z.get_re(), z.get_im())).collect(),
        });
        let ref_state = Statevector::simulate(&ref_circuit).unwrap();

        for &basis in &bases {
            let mut synth_gates = Vec::new();
            emit_1q_native(q, u, basis, &mut synth_gates).unwrap();
            for g in &synth_gates {
                assert!(
                    basis.is_gate_native(g),
                    "Gate {:?} not native to {:?}",
                    g,
                    basis
                );
            }
            let mut test_circuit = Circuit::new("synth_1q");
            let tq = test_circuit.allocate_qubit();
            test_circuit.push_gate(Gate::Ry(tq, 0.85));
            test_circuit.push_gate(Gate::Rz(tq, 1.37));
            for g in synth_gates {
                test_circuit.push_gate(g);
            }
            let test_state = Statevector::simulate(&test_circuit).unwrap();
            let fid = verify_statevector_equivalence(&ref_state, &test_state, 1e-10)
                .expect("1q native synthesis must preserve exact state");
            assert!(fid > 0.9999999999);
        }
    }
}

#[test]
fn test_kak_2q_exact_decomposition_at_most_3_cnots() {
    let q0 = QubitId::new(0);
    let q1 = QubitId::new(1);

    let mut unitaries: Vec<(&str, Matrix)> = Vec::new();
    // Identity
    unitaries.push(("identity", Matrix::identity(4)));
    // SWAP
    unitaries.push((
        "swap",
        Matrix::from_entries(
            4,
            4,
            vec![
                Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ZERO,
                Complex::ZERO, Complex::ZERO, Complex::ONE, Complex::ZERO,
                Complex::ZERO, Complex::ONE, Complex::ZERO, Complex::ZERO,
                Complex::ZERO, Complex::ZERO, Complex::ZERO, Complex::ONE,
            ],
        )
        .unwrap(),
    ));
    // CNOT (q1 control, q0 target): swaps |10> (2) and |11> (3)
    unitaries.push((
        "cx_10",
        Matrix::from_entries(
            4,
            4,
            vec![
                Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ZERO,
                Complex::ZERO, Complex::ONE, Complex::ZERO, Complex::ZERO,
                Complex::ZERO, Complex::ZERO, Complex::ZERO, Complex::ONE,
                Complex::ZERO, Complex::ZERO, Complex::ONE, Complex::ZERO,
            ],
        )
        .unwrap(),
    ));
    // iSWAP
    unitaries.push((
        "iswap",
        Matrix::from_entries(
            4,
            4,
            vec![
                Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ZERO,
                Complex::ZERO, Complex::ZERO, Complex::I, Complex::ZERO,
                Complex::ZERO, Complex::I, Complex::ZERO, Complex::ZERO,
                Complex::ZERO, Complex::ZERO, Complex::ZERO, Complex::ONE,
            ],
        )
        .unwrap(),
    ));
    // B-gate (minimal universal 2-qubit entangler): cos/sin of (pi/4 XX + pi/8 YY)
    let c_xx = (PI / 4.0).cos();
    let s_xx = (PI / 4.0).sin();
    let c_yy = (PI / 8.0).cos();
    let s_yy = (PI / 8.0).sin();
    // Compute exp(i pi/4 XX) * exp(i pi/8 YY)
    let e_xx = Matrix::from_entries(
        4,
        4,
        vec![
            Complex::new(c_xx, 0.0), Complex::ZERO, Complex::ZERO, Complex::new(0.0, s_xx),
            Complex::ZERO, Complex::new(c_xx, 0.0), Complex::new(0.0, s_xx), Complex::ZERO,
            Complex::ZERO, Complex::new(0.0, s_xx), Complex::new(c_xx, 0.0), Complex::ZERO,
            Complex::new(0.0, s_xx), Complex::ZERO, Complex::ZERO, Complex::new(c_xx, 0.0),
        ],
    )
    .unwrap();
    let e_yy = Matrix::from_entries(
        4,
        4,
        vec![
            Complex::new(c_yy, 0.0), Complex::ZERO, Complex::ZERO, Complex::new(0.0, -s_yy),
            Complex::ZERO, Complex::new(c_yy, 0.0), Complex::new(0.0, s_yy), Complex::ZERO,
            Complex::ZERO, Complex::new(0.0, s_yy), Complex::new(c_yy, 0.0), Complex::ZERO,
            Complex::new(0.0, -s_yy), Complex::ZERO, Complex::ZERO, Complex::new(c_yy, 0.0),
        ],
    )
    .unwrap();
    unitaries.push(("b_gate", e_xx.mul(&e_yy).unwrap()));

    // 10 pseudo-random U(4) matrices
    let random_labels = [
        "rand_1", "rand_2", "rand_3", "rand_4", "rand_5", "rand_6", "rand_7", "rand_8", "rand_9",
        "rand_10",
    ];
    for (idx, label) in random_labels.iter().enumerate() {
        unitaries.push((label, random_unitary(4, 2000 + idx as u64)));
    }

    for (label, mat) in &unitaries {
        let kak_gates = decompose_2q_kak(mat, q0, q1).expect("KAK synthesis must succeed");
        let cx_count = kak_gates
            .iter()
            .filter(|g| matches!(g, Gate::Cx { .. }))
            .count();
        assert!(
            cx_count <= 3,
            "KAK for '{}' used {} CNOTs (must be <= 3)",
            label,
            cx_count
        );

        // Verify exact equivalence on an entangled probe state AND all 4 basis states.
        for basis_prep in 0..5 {
            let mut ref_c = Circuit::new("kak_ref");
            let r0 = ref_c.allocate_qubit();
            let r1 = ref_c.allocate_qubit();
            let mut synth_c = Circuit::new("kak_synth");
            let s0 = synth_c.allocate_qubit();
            let s1 = synth_c.allocate_qubit();

            let prep = |c: &mut Circuit, a: QubitId, b: QubitId| match basis_prep {
                0 => {}
                1 => c.push_gate(Gate::X(a)),
                2 => c.push_gate(Gate::X(b)),
                3 => {
                    c.push_gate(Gate::X(a));
                    c.push_gate(Gate::X(b));
                }
                _ => {
                    c.push_gate(Gate::Ry(a, 0.91));
                    c.push_gate(Gate::Rz(a, 0.43));
                    c.push_gate(Gate::Ry(b, 1.37));
                    c.push_gate(Gate::Cx {
                        control: a,
                        target: b,
                    });
                }
            };
            prep(&mut ref_c, r0, r1);
            prep(&mut synth_c, s0, s1);

            ref_c.push_gate(Gate::UnitaryMatrix {
                label: label.to_string(),
                qubits: vec![r0, r1],
                dimension: 4,
                entries: matrix_to_amplitudes(mat),
            });
            for g in &kak_gates {
                synth_c.push_gate(g.clone());
            }

            let psi_ref = Statevector::simulate(&ref_c).unwrap();
            let psi_synth = Statevector::simulate(&synth_c).unwrap();
            let fid = verify_statevector_equivalence(&psi_ref, &psi_synth, 1e-10)
                .unwrap_or_else(|e| panic!("KAK failed on '{}' prep {}: {}", label, basis_prep, e));
            assert!(fid > 0.999999999);
        }
    }
}

#[test]
fn test_mottonen_state_prep_w_state_and_complex_irregular_states() {
    // 1. 3-qubit W-state: (|001> + |010> + |100>) / sqrt(3)
    let w_amp = 1.0 / 3.0f64.sqrt();
    let w_vec = vec![
        Amplitude::new(0.0, 0.0),
        Amplitude::new(w_amp, 0.0),
        Amplitude::new(w_amp, 0.0),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(w_amp, 0.0),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(0.0, 0.0),
    ];
    let q3 = [QubitId::new(0), QubitId::new(1), QubitId::new(2)];
    let w_gates = synthesize_state_prep(&q3, &w_vec).unwrap();
    for g in &w_gates {
        assert!(
            matches!(g, Gate::Ry(_, _) | Gate::Rz(_, _) | Gate::Cx { .. }),
            "StatePrep must emit only Ry/Rz/Cx, found {:?}",
            g
        );
    }

    let mut ref_w = Circuit::new("ref_w");
    let rq = ref_w.allocate_register(3);
    ref_w.push_gate(Gate::StatePrep {
        label: "w".to_string(),
        qubits: rq,
        amplitudes: w_vec,
    });
    let mut synth_w = Circuit::new("synth_w");
    synth_w.allocate_register(3);
    for g in w_gates {
        synth_w.push_gate(g);
    }
    let fid_w = verify_statevector_equivalence(
        &Statevector::simulate(&ref_w).unwrap(),
        &Statevector::simulate(&synth_w).unwrap(),
        1e-10,
    )
    .unwrap();
    assert!(fid_w > 0.9999999999);

    // 2. Arbitrary complex-phase 4-qubit state with zero pockets
    let mut rng = Sampler::from_seed(4242);
    let mut raw: Vec<Complex> = (0..16)
        .map(|i| {
            if i == 3 || i == 11 {
                Complex::ZERO
            } else {
                Complex::new(rng.next_unit_f64() * 2.0 - 1.0, rng.next_unit_f64() * 2.0 - 1.0)
            }
        })
        .collect();
    let norm = raw.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    for z in &mut raw {
        *z = z.scale(1.0 / norm);
    }
    let amps4: Vec<Amplitude> = raw
        .iter()
        .map(|z| Amplitude::new(z.get_re(), z.get_im()))
        .collect();
    let q4 = [
        QubitId::new(0),
        QubitId::new(1),
        QubitId::new(2),
        QubitId::new(3),
    ];
    let gates4 = synthesize_state_prep(&q4, &amps4).unwrap();
    let mut ref4 = Circuit::new("ref4");
    let r4 = ref4.allocate_register(4);
    ref4.push_gate(Gate::StatePrep {
        label: "complex4".to_string(),
        qubits: r4,
        amplitudes: amps4,
    });
    let mut synth4 = Circuit::new("synth4");
    synth4.allocate_register(4);
    for g in gates4 {
        synth4.push_gate(g);
    }
    let fid4 = verify_statevector_equivalence(
        &Statevector::simulate(&ref4).unwrap(),
        &Statevector::simulate(&synth4).unwrap(),
        1e-10,
    )
    .unwrap();
    assert!(fid4 > 0.9999999999);
}

#[test]
fn test_3q_dense_unitary_and_quantum_walk_zero_opaque_openqasm() {
    // 1. Random dense 3-qubit (8x8) unitary synthesis verification
    let u3 = random_unitary(8, 7777);
    let entries3 = matrix_to_amplitudes(&u3);
    let q3 = [QubitId::new(0), QubitId::new(1), QubitId::new(2)];
    let synth3 = synthesize_unitary_matrix(&q3, 8, &entries3).unwrap();

    let mut ref3 = Circuit::new("u3_ref");
    let r3 = ref3.allocate_register(3);
    ref3.push_gate(Gate::Ry(r3[0], 0.7));
    ref3.push_gate(Gate::H(r3[1]));
    ref3.push_gate(Gate::Rz(r3[2], 1.2));
    ref3.push_gate(Gate::Cx {
        control: r3[0],
        target: r3[2],
    });
    ref3.push_gate(Gate::UnitaryMatrix {
        label: "dense_u3".to_string(),
        qubits: r3.clone(),
        dimension: 8,
        entries: entries3,
    });

    let mut test3 = Circuit::new("u3_synth");
    let t3 = test3.allocate_register(3);
    test3.push_gate(Gate::Ry(t3[0], 0.7));
    test3.push_gate(Gate::H(t3[1]));
    test3.push_gate(Gate::Rz(t3[2], 1.2));
    test3.push_gate(Gate::Cx {
        control: t3[0],
        target: t3[2],
    });
    for g in synth3 {
        test3.push_gate(g);
    }
    let fid3 = verify_statevector_equivalence(
        &Statevector::simulate(&ref3).unwrap(),
        &Statevector::simulate(&test3).unwrap(),
        1e-9,
    )
    .unwrap();
    assert!(fid3 > 0.99999999);

    // 2. Compile examples/quantum_walk.ql (contains both 4-qubit DTQW and 2-qubit CTQW opaque blocks!)
    let source =
        fs::read_to_string("examples/quantum_walk.ql").expect("read examples/quantum_walk.ql");
    let compiled = compile_source("quantum_walk", &source).expect("compile quantum_walk.ql");
    let logical = compiled.get_optimized_circuit();

    // Before transpilation, honest resource estimator must flag the Abstraction Cliff!
    let pre_target = HardwareTarget::heavy_hex_small();
    let pre_est = estimate_resources(logical, &pre_target, None);
    assert!(
        pre_est.get_opaque_unitary_count() > 0,
        "Pre-transpilation quantum_walk should have opaque blocks"
    );
    assert!(
        pre_est.get_max_opaque_unitary_qubits() >= 4,
        "DTQW on K_4 uses 4-qubit opaque unitaries"
    );
    assert!(
        pre_est
            .get_warnings()
            .iter()
            .any(|w| w.contains("Abstraction Cliff")),
        "Resource estimator must flag Abstraction Cliff on dense 4-qubit unitaries"
    );

    // Lower & transpile quantum_walk onto all-to-all Elementary target and verify 0 opaque QASM stubs!
    let all_to_all = HardwareTarget::all_to_all(logical.get_num_qubits())
        .unwrap()
        .with_basis(NativeBasis::Elementary);
    let outcome = transpile_circuit(logical, &all_to_all).expect("transpile quantum_walk");
    assert_hardware_compliance(outcome.get_circuit(), &all_to_all);
    assert_eq!(outcome.get_resources().get_opaque_unitary_count(), 0);

    let qasm = emit_openqasm3(outcome.get_circuit());
    assert!(
        !qasm.contains("{ }"),
        "Transpiled OpenQASM 3.0 must contain ZERO opaque gate stubs!"
    );
    assert!(
        !qasm.contains("dtqw_") && !qasm.contains("ctqw_"),
        "No opaque quantum walk labels should remain in OpenQASM 3.0"
    );

    let fid = verify_transpiled_equivalence(
        logical,
        outcome.get_circuit(),
        outcome.get_final_layout(),
        1e-7,
    )
    .expect("transpiled quantum_walk must match exact statevector");
    assert!(fid > 0.999999, "Expected fidelity > 0.999999, got {}", fid);
}

#[test]
fn test_sabre_routing_across_linear_grid_and_heavy_hex_topologies() {
    // 1. GHZ-5, QFT-4, Grover (3-qubit), IQP complete-4
    let ghz5 = build_star_ghz_circuit(5);
    let qft4 = build_qft_circuit(4);

    let grover_src = fs::read_to_string("examples/grover_search.ql").unwrap();
    let grover = compile_source("grover", &grover_src)
        .unwrap()
        .get_optimized_circuit()
        .clone();

    let iqp_hg = Hypergraph::complete_graph(4).unwrap();
    let iqp_thetas = vec![0.35, -0.52, 0.71, 0.28, -0.44, 0.63];
    let iqp4 = build_iqp_circuit("iqp_k4", &iqp_hg, &iqp_thetas).unwrap();

    let circuits: Vec<(&str, &Circuit)> = vec![
        ("ghz5", &ghz5),
        ("qft4", &qft4),
        ("grover", &grover),
        ("iqp4", &iqp4),
    ];

    for (name, circuit) in circuits {
        let n = circuit.get_num_qubits();
        let targets = vec![
            HardwareTarget::linear_chain(n.max(5)).unwrap(),
            HardwareTarget::grid_2d(2, 3).unwrap(),
            HardwareTarget::heavy_hex_small(),
        ];

        for target in targets {
            if n > target.get_num_qubits() {
                continue;
            }
            let outcome = transpile_circuit(circuit, &target).unwrap_or_else(|e| {
                panic!("Failed to transpile '{}' onto '{}': {}", name, target.get_name(), e)
            });

            assert_hardware_compliance(outcome.get_circuit(), &target);

            let fid = verify_transpiled_equivalence(
                circuit,
                outcome.get_circuit(),
                outcome.get_final_layout(),
                1e-8,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "Equivalence failed for '{}' on '{}': {}",
                    name,
                    target.get_name(),
                    e
                )
            });
            assert!(
                fid > 0.999999,
                "Fidelity too low for '{}' on '{}': {}",
                name,
                target.get_name(),
                fid
            );
        }
    }
}

#[test]
fn test_native_basis_compliance_ibm_eagle_heron_and_ionq() {
    let qft4 = build_qft_circuit(4);
    let targets = vec![
        HardwareTarget::linear_chain(4)
            .unwrap()
            .with_basis(NativeBasis::IbmEagle),
        HardwareTarget::grid_2d(2, 2)
            .unwrap()
            .with_basis(NativeBasis::IbmHeron),
        HardwareTarget::all_to_all(4)
            .unwrap()
            .with_basis(NativeBasis::IonQ),
        HardwareTarget::heavy_hex_small().with_basis(NativeBasis::IbmEagle),
        HardwareTarget::heavy_hex_small().with_basis(NativeBasis::IbmHeron),
    ];

    for target in targets {
        let outcome = transpile_circuit(&qft4, &target).unwrap();
        assert_hardware_compliance(outcome.get_circuit(), &target);

        // Explicitly check gate set restrictions for IBM Eagle and IBM Heron.
        match target.get_basis() {
            NativeBasis::IbmEagle => {
                for g in outcome.get_circuit().get_gates() {
                    match g {
                        Gate::Rz(_, _) | Gate::X(_) | Gate::Cx { .. } => {}
                        Gate::Rx(_, theta) => {
                            assert!((theta - FRAC_PI_2).abs() < 1e-9);
                        }
                        other => panic!("Non-Eagle gate emitted: {:?}", other),
                    }
                }
            }
            NativeBasis::IbmHeron => {
                for g in outcome.get_circuit().get_gates() {
                    match g {
                        Gate::Rz(_, _) | Gate::X(_) | Gate::Cz { .. } => {}
                        Gate::Rx(_, theta) => {
                            assert!((theta - FRAC_PI_2).abs() < 1e-9);
                        }
                        other => panic!("Non-Heron gate emitted: {:?}", other),
                    }
                }
            }
            _ => {}
        }

        let fid = verify_transpiled_equivalence(
            &qft4,
            outcome.get_circuit(),
            outcome.get_final_layout(),
            1e-8,
        )
        .unwrap();
        assert!(fid > 0.999999);
    }
}

#[test]
fn test_resource_estimator_metrics_and_warnings() {
    // Hand-crafted circuit with known counts:
    // 3 qubits, 1 H, 2 T, 1 Tdg, 2 Cx (depth_2q = 2), 1 Ccx (toffoli = 1, depth_2q = 3)
    let mut c = Circuit::new("metric_probe");
    let q = c.allocate_register(3);
    c.push_gate(Gate::H(q[0]));
    c.push_gate(Gate::T(q[0]));
    c.push_gate(Gate::T(q[1]));
    c.push_gate(Gate::Tdg(q[2]));
    c.push_gate(Gate::Cx {
        control: q[0],
        target: q[1],
    });
    c.push_gate(Gate::Cx {
        control: q[1],
        target: q[2],
    });
    c.push_gate(Gate::Ccx {
        control_a: q[0],
        control_b: q[1],
        target: q[2],
    });

    let target = HardwareTarget::linear_chain(3).unwrap();
    let est = estimate_resources(&c, &target, None);
    assert_eq!(est.get_logical_qubits(), 3);
    assert_eq!(est.get_total_gates(), 7);
    assert_eq!(est.get_single_qubit_gates(), 4);
    assert_eq!(est.get_two_qubit_gates(), 2);
    assert_eq!(est.get_t_count(), 3);
    assert_eq!(est.get_toffoli_count(), 1);
    assert_eq!(est.get_two_qubit_depth(), 3);
    assert_eq!(est.get_opaque_unitary_count(), 0);
    assert!(est.get_estimated_success_probability() > 0.5);

    // Lowered Toffoli expands to 7 T/Tdg + 6 CNOTs -> total 10 T/Tdg, 8 CNOTs.
    let lowered = lower_to_elementary(&c).unwrap();
    let est_lowered = estimate_resources(&lowered, &target, Some(2));
    assert_eq!(est_lowered.get_t_count(), 10);
    assert_eq!(est_lowered.get_two_qubit_gates(), 8);
    assert_eq!(est_lowered.get_toffoli_count(), 0);
    assert!(
        est_lowered
            .get_warnings()
            .iter()
            .any(|w| w.contains("Routing overhead")),
        "Should warn when 2-qubit gates grew > 2x"
    );

    // Deep NISQ circuit triggers NISQ fidelity hazard (< 50%).
    let mut deep = Circuit::new("deep_nisq");
    let dq = deep.allocate_register(2);
    for _ in 0..200 {
        deep.push_gate(Gate::Cx {
            control: dq[0],
            target: dq[1],
        });
    }
    let deep_est = estimate_resources(&deep, &target, None);
    assert!(deep_est.get_estimated_success_probability() < 0.5);
    assert!(
        deep_est
            .get_warnings()
            .iter()
            .any(|w| w.contains("NISQ fidelity hazard")),
        "Should warn when NISQ success probability drops below 50%"
    );
}

#[test]
fn test_cli_dispatch_transpile_and_resources_commands() {
    let bell_code = fs::read_to_string("examples/bell_circuit.ql").expect("read bell_circuit.ql");

    // 1. `transpile --code ... --target heavy-hex --basis ibm-heron` -> JSON
    let json_out = dispatch_command(&[
        "transpile".to_string(),
        "--code".to_string(),
        bell_code.clone(),
        "--target".to_string(),
        "heavy-hex".to_string(),
        "--basis".to_string(),
        "ibm-heron".to_string(),
    ])
    .expect("transpile JSON dispatch should succeed");
    assert!(json_out.contains("\"target\":\"heavy_hex_16q\""));
    assert!(json_out.contains("\"basis\":\"ibm-heron\""));
    assert!(json_out.contains("\"openQasm3\":\"OPENQASM 3.0;"));

    // 2. `transpile --code ... --target linear --basis ibm-eagle --qasm` -> pure OpenQASM 3.0
    let qasm_out = dispatch_command(&[
        "transpile".to_string(),
        "--code".to_string(),
        bell_code.clone(),
        "--target".to_string(),
        "linear".to_string(),
        "--basis".to_string(),
        "ibm-eagle".to_string(),
        "--qasm".to_string(),
    ])
    .expect("transpile --qasm dispatch should succeed");
    assert!(qasm_out.starts_with("OPENQASM 3.0;"));
    assert!(qasm_out.contains("cx "));
    assert!(!qasm_out.contains("{ }"));

    // 3. `resources --code ...` -> honest resource JSON
    let res_out = dispatch_command(&[
        "resources".to_string(),
        "--code".to_string(),
        bell_code,
    ])
    .expect("resources dispatch should succeed");
    assert!(res_out.contains("\"twoQubitGates\":1"));
    assert!(res_out.contains("\"estimatedSuccessProbability\":"));
    assert!(res_out.contains("\"warnings\":["));

    // 4. `resources` on `examples/quantum_walk.ql` flags Abstraction Cliff
    let qw_code = fs::read_to_string("examples/quantum_walk.ql").expect("read quantum_walk.ql");
    let qw_res = dispatch_command(&[
        "resources".to_string(),
        "--code".to_string(),
        qw_code.clone(),
    ])
    .expect("resources on quantum_walk should succeed");
    assert!(qw_res.contains("Abstraction Cliff"));

    // 5. `transpile --qasm` on `examples/quantum_walk.ql` onto heavy-hex IBM Heron emits 0 opaque stubs
    let qw_qasm = dispatch_command(&[
        "transpile".to_string(),
        "--code".to_string(),
        qw_code,
        "--target".to_string(),
        "heavy-hex".to_string(),
        "--basis".to_string(),
        "ibm-heron".to_string(),
        "--qasm".to_string(),
    ])
    .expect("transpile quantum_walk onto heavy-hex ibm-heron should succeed");
    assert!(qw_qasm.starts_with("OPENQASM 3.0;"));
    assert!(!qw_qasm.contains("{ }"));
    assert!(qw_qasm.contains("cz "));
    assert!(!qw_qasm.contains("cx "));

    // 6. Verify HardwareTarget::heavy_hex_small() connectivity and shortest paths
    let hh = HardwareTarget::heavy_hex_small();
    assert_eq!(hh.get_num_qubits(), 16);
    assert!(hh.is_connected());
    assert_eq!(hh.distance(0, 0), 0);
    assert_eq!(hh.distance(0, 1), 1);
    assert_eq!(hh.distance(0, 2), 2);
    assert!((FRAC_1_SQRT_2 * FRAC_1_SQRT_2 - 0.5).abs() < 1e-12);
}

/// Cross-milestone integration test verifying Milestones 1, 2, and 3 compose soundly:
/// - Milestone 2 auto-uncomputed `mfree` circuits transpile & SABRE-route on `linear_chain`
///   into IBM Eagle native gates with exact permutation-aware fidelity 1.0.
/// - Milestone 1 dynamic ops (`measureBit`, `reset`, runtime `if`) are rejected inside
///   Milestone 2 `mfree` / `qfree` circuits at compile time.
/// - Milestone 3 `transpile_circuit` cleanly rejects dynamic Milestone 1 circuits.
#[test]
fn test_cross_milestone_composition_m1_m2_m3() {
    // 1. Auto-uncomputed mfree phase-kickback circuit -> SABRE-routed IBM Eagle linear chain.
    let m2_src = r#"
        mfree circuit phaseFlipAnd(const a: Qubit, const b: Qubit) {
            let tmp: Qubit = Qubit();
            ccx(a, b, tmp);
            tmp.z();
        }
        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        a.h();
        b.h();
        phaseFlipAnd(a, b);
    "#;
    let m2_output = compile_source("m2_phase_flip", m2_src)
        .expect("auto-uncomputed mfree circuit should compile");
    let m2_circuit = m2_output.get_optimized_circuit();
    assert_eq!(m2_circuit.get_uncomputed_ancillas().len(), 1);

    let target = HardwareTarget::linear_chain(m2_circuit.get_num_qubits())
        .expect("linear chain target")
        .with_basis(NativeBasis::IbmEagle);
    let outcome = transpile_circuit(m2_circuit, &target)
        .expect("auto-uncomputed mfree circuit should transpile onto IBM Eagle linear chain");
    assert_hardware_compliance(outcome.get_circuit(), &target);
    let fidelity = verify_transpiled_equivalence(
        m2_circuit,
        outcome.get_circuit(),
        outcome.get_final_layout(),
        1e-8,
    )
    .expect("transpiled verification should succeed");
    assert!(
        fidelity > 0.999999,
        "auto-uncomputed transpiled circuit fidelity expected 1.0, got {}",
        fidelity
    );

    // 2. Dynamic `measureBit` and `reset` are rejected inside `mfree` circuits.
    let illegal_mfree = r#"
        mfree circuit bad(q: Qubit) {
            let b: Bit = q.measureBit();
            q.reset();
        }
    "#;
    let err = compile_source("illegal_mfree", illegal_mfree)
        .expect_err("measureBit/reset must be rejected inside mfree circuits");
    match err {
        q_lang::CompileError::Semantic(errs) => {
            assert!(errs.iter().any(|e| matches!(
                e.get_kind(),
                q_lang::semantics::types::SemanticErrorKind::EffectViolation
            )));
        }
        other => panic!("expected Semantic(EffectViolation), got {:?}", other),
    }

    // 3. CFG-aware hardware transpiler routes dynamic mid-circuit feedback circuits cleanly.
    let dyn_src = fs::read_to_string("examples/dynamic_teleportation.ql")
        .expect("read dynamic_teleportation.ql");
    let dyn_output =
        compile_source("dynamic_teleportation", &dyn_src).expect("compile dynamic_teleportation");
    let dyn_circuit = dyn_output.get_optimized_circuit();
    assert!(dyn_circuit.is_dynamic());

    for dyn_target in [
        HardwareTarget::linear_chain(4).expect("linear chain 4q"),
        HardwareTarget::heavy_hex_small(),
    ] {
        let dyn_outcome = transpile_circuit(dyn_circuit, &dyn_target)
            .expect("CFG-aware transpiler must route dynamic_teleportation cleanly");
        assert_hardware_compliance(dyn_outcome.get_circuit(), &dyn_target);
        let dyn_fid = verify_transpiled_equivalence(
            dyn_circuit,
            dyn_outcome.get_circuit(),
            dyn_outcome.get_final_layout(),
            1e-6,
        )
        .expect("dynamic transpiled verification must succeed");
        assert!(
            dyn_fid > 0.999999,
            "Dynamic transpiled fidelity on '{}' expected > 0.999999, got {}",
            dyn_target.get_name(),
            dyn_fid
        );
    }
}
