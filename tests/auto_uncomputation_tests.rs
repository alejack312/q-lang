//! End-to-end tests for Milestone 2: Silq-style automatic uncomputation
//! (`qfree`, `mfree`, `const` borrowing, `Gate::adjoint`, and `adjoint` calls).
//!
//! Verifies:
//! 1. Exact statevector phases and full ancilla disentanglement (probability 1.0
//!    in $|0\rangle$ and reduced-state purity 1.0) on superposition inputs.
//! 2. Chained multi-ancilla uncomputation in LIFO order (both individual `Qubit`
//!    and `QRegister` ancillas, and nested `qfree` circuit calls).
//! 3. Exact unitary inversion for `Gate::adjoint()` and `adjoint circuit(...)`.
//! 4. Static compile-time rejection of `EffectViolation`, `ConstViolation`,
//!    `UnsafeUncomputation`, and `NoCloningViolation`.
//! 5. Differential optimization equivalence (`optimize_circuit` fidelity = 1.0).
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::ir::circuit::{Amplitude, Circuit, Gate, QubitId};
use q_lang::qit::state::DensityMatrix;
use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::simulator::statevector::{verify_circuit_equivalence, Statevector};
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source, CompileError};
use std::f64::consts::{FRAC_1_SQRT_2, PI};
use std::fs;
use std::path::PathBuf;

/// Numerical tolerance for amplitude, probability, and purity assertions.
const EPS: f64 = 1e-10;

/// Computes the reduced density matrix purity $\operatorname{Tr}(\rho_S^2)$ for a subset
/// of qubits from a pure statevector `sv`, verifying zero entanglement with remaining ancillas.
///
/// @param sv Full pure `Statevector` including both system and ancilla qubits.
/// @param system_qubits Ordered slice of system `QubitId`s to keep (ancillas traced out).
/// @return Purity $\operatorname{Tr}(\rho_S^2) \in (0, 1]$ (equals `1.0` iff disentangled).
fn reduced_subsystem_purity(sv: &Statevector, system_qubits: &[QubitId]) -> f64 {
    let sub_dim = 1usize << system_qubits.len();
    let amps = sv.get_amplitudes();
    let mut sys_mask = 0usize;
    for q in system_qubits {
        sys_mask |= 1usize << q.get_index();
    }

    let mut rho = vec![Complex::ZERO; sub_dim * sub_dim];
    for base in 0..amps.len() {
        if (base & sys_mask) != 0 {
            continue;
        }
        let mut slice = vec![Complex::ZERO; sub_dim];
        for (s, slot) in slice.iter_mut().enumerate() {
            let mut idx = base;
            for (bit, q) in system_qubits.iter().enumerate() {
                if ((s >> bit) & 1) != 0 {
                    idx |= 1usize << q.get_index();
                }
            }
            *slot = amps[idx];
        }
        for r in 0..sub_dim {
            for c in 0..sub_dim {
                rho[r * sub_dim + c] = rho[r * sub_dim + c] + slice[r] * slice[c].conj();
            }
        }
    }

    let mut purity = 0.0;
    for r in 0..sub_dim {
        for c in 0..sub_dim {
            purity += (rho[r * sub_dim + c] * rho[c * sub_dim + r]).get_re();
        }
    }
    purity
}

/// Asserts that `check_source(source)` fails with at least one `SemanticError` of `expected_kind`.
///
/// @param source Invalid `.ql` program source.
/// @param expected_kind Required `SemanticErrorKind`.
fn assert_semantic_error(source: &str, expected_kind: SemanticErrorKind) {
    let err = check_source(source)
        .expect_err(&format!("Expected {:?}, but program passed check:\n{}", expected_kind, source));
    match err {
        CompileError::Semantic(errors) => {
            assert!(
                errors.iter().any(|e| *e.get_kind() == expected_kind),
                "Expected {:?}, got {:?}",
                expected_kind,
                errors
            );
        }
        other => panic!("Expected CompileError::Semantic({:?}), got {:?}", expected_kind, other),
    }
}

/// Verifies `phaseFlipAnd` on $|++\rangle$: exact phase kickback $\frac{1}{2}(|00\rangle+|01\rangle+|10\rangle-|11\rangle)$,
/// ancilla strictly in $|0\rangle$ with probability 1.0, and reduced-state purity 1.0.
#[test]
fn test_phase_flip_and_superposition_exact_statevector_and_purity() {
    let source = r#"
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

    let (compiled, fidelity) =
        compile_and_verify("phase_flip_and", source).expect("phaseFlipAnd should compile & verify");
    assert!((fidelity - 1.0).abs() < EPS);

    let circuit = compiled.get_optimized_circuit();
    assert_eq!(circuit.get_num_qubits(), 3);
    assert_eq!(circuit.get_uncomputed_ancillas(), &[QubitId::new(2)]);

    let sv = Statevector::simulate(circuit).expect("statevector simulation");
    let amps = sv.get_amplitudes();

    // Basis ordering: bit 0 = a (q0), bit 1 = b (q1), bit 2 = tmp (q2).
    let expected = [
        0.5,  // |tmp=0, b=0, a=0>
        0.5,  // |tmp=0, b=0, a=1>
        0.5,  // |tmp=0, b=1, a=0>
        -0.5, // |tmp=0, b=1, a=1>  <-- kicked-back -1 phase!
        0.0,  // |tmp=1, b=0, a=0>
        0.0,  // |tmp=1, b=0, a=1>
        0.0,  // |tmp=1, b=1, a=0>
        0.0,  // |tmp=1, b=1, a=1>
    ];
    for (idx, &exp) in expected.iter().enumerate() {
        assert!(
            (amps[idx].get_re() - exp).abs() < EPS && amps[idx].get_im().abs() < EPS,
            "Amplitude mismatch at basis {}: expected {}, got {:?}",
            idx,
            exp,
            amps[idx]
        );
    }

    // Marginal probability of ancilla tmp = q[2] must be 1.0 in |0>.
    let anc_probs = sv.get_marginal_probabilities(&[QubitId::new(2)]);
    assert!((anc_probs[0] - 1.0).abs() < EPS, "Ancilla P(0) must be 1.0");
    assert!(anc_probs[1].abs() < EPS, "Ancilla P(1) must be 0.0");

    // Reduced state on (a, b) must be completely pure (zero entanglement with tmp).
    let purity = reduced_subsystem_purity(&sv, &[QubitId::new(0), QubitId::new(1)]);
    assert!(
        (purity - 1.0).abs() < EPS,
        "Reduced state purity on (a, b) must be 1.0, got {}",
        purity
    );
}

/// Verifies chained 3-qubit AND oracle (`a & b & c`) with two local ancillas `tmp1` and `tmp2`
/// across the full $|+++\rangle$ superposition, checking truth table and complete disentanglement.
#[test]
fn test_chained_three_qubit_and_oracle_and_phase_kickback() {
    let oracle_source = r#"
        qfree circuit and3Oracle(const a: Qubit, const b: Qubit, const c: Qubit, target: Qubit) {
            let tmp1: Qubit = Qubit();
            let tmp2: Qubit = Qubit();
            ccx(a, b, tmp1);
            ccx(tmp1, c, tmp2);
            cx(tmp2, target);
        }

        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        let c: Qubit = Qubit();
        let out: Qubit = Qubit();
        a.h();
        b.h();
        c.h();
        and3Oracle(a, b, c, out);
    "#;

    let (compiled, fidelity) =
        compile_and_verify("and3_oracle", oracle_source).expect("and3Oracle should verify");
    assert!((fidelity - 1.0).abs() < EPS);

    let circuit = compiled.get_optimized_circuit();
    assert_eq!(circuit.get_num_qubits(), 6);
    // LIFO uncomputation order: tmp2 (q5) first, then tmp1 (q4).
    assert_eq!(
        circuit.get_uncomputed_ancillas(),
        &[QubitId::new(5), QubitId::new(4)]
    );

    let sv = Statevector::simulate(circuit).expect("simulate and3Oracle");
    let anc_probs = sv.get_marginal_probabilities(&[QubitId::new(4), QubitId::new(5)]);
    assert!(
        (anc_probs[0] - 1.0).abs() < EPS,
        "Both ancillas (tmp1, tmp2) must return to |00> with probability 1.0, got {:?}",
        anc_probs
    );

    // Check exact truth table across all 8 inputs (a, b, c) -> out = a & b & c.
    let norm = (8.0_f64).sqrt().recip();
    for x in 0..8usize {
        let a_bit = x & 1;
        let b_bit = (x >> 1) & 1;
        let c_bit = (x >> 2) & 1;
        let expected_out = a_bit & b_bit & c_bit;
        let basis_with_expected = x | (expected_out << 3);
        let basis_with_wrong = x | ((expected_out ^ 1) << 3);
        assert!(
            (sv.get_amplitudes()[basis_with_expected].get_re() - norm).abs() < EPS,
            "Expected amplitude {} at input {:03b} out={}",
            norm,
            x,
            expected_out
        );
        assert!(
            sv.get_amplitudes()[basis_with_wrong].norm_sq() < EPS,
            "Wrong output amplitude must be 0 at input {:03b}",
            x
        );
    }

    let purity = reduced_subsystem_purity(
        &sv,
        &[
            QubitId::new(0),
            QubitId::new(1),
            QubitId::new(2),
            QubitId::new(3),
        ],
    );
    assert!((purity - 1.0).abs() < EPS, "Purity must be 1.0, got {}", purity);

    // Also test 3-qubit phase kickback with chained QRegister ancillas (reverse index order!).
    let phase_reg_source = r#"
        mfree circuit phaseAnd3Reg(const a: Qubit, const b: Qubit, const c: Qubit) {
            let anc: QRegister = QRegister(2);
            ccx(a, b, anc[1]);
            ccx(anc[1], c, anc[0]);
            anc[0].z();
        }

        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        let c: Qubit = Qubit();
        a.h();
        b.h();
        c.h();
        phaseAnd3Reg(a, b, c);
    "#;

    let (compiled_reg, fid_reg) =
        compile_and_verify("phase_and3_reg", phase_reg_source).expect("phaseAnd3Reg verify");
    assert!((fid_reg - 1.0).abs() < EPS);
    let sv_reg = Statevector::simulate(compiled_reg.get_optimized_circuit()).expect("sim reg");
    for x in 0..8usize {
        let exp = if x == 7 { -norm } else { norm };
        assert!(
            (sv_reg.get_amplitudes()[x].get_re() - exp).abs() < EPS,
            "CCZ amplitude mismatch at basis {}: expected {}, got {:?}",
            x,
            exp,
            sv_reg.get_amplitudes()[x]
        );
    }
    let reg_anc_probs = sv_reg.get_marginal_probabilities(&[QubitId::new(3), QubitId::new(4)]);
    assert!((reg_anc_probs[0] - 1.0).abs() < EPS);
}

/// Verifies nested `qfree` circuit calls inside `mfree` circuits (both out-parameter style
/// and return-value Silq style `let tmp = computeAnd(a, b); tmp.z();`).
#[test]
fn test_nested_qfree_calls_inside_mfree_circuits() {
    let out_param_source = r#"
        qfree circuit andOracle(const a: Qubit, const b: Qubit, target: Qubit) {
            let inner: Qubit = Qubit();
            ccx(a, b, inner);
            cx(inner, target);
        }

        mfree circuit nestedPhaseAnd3(const a: Qubit, const b: Qubit, const c: Qubit) {
            let tmp1: Qubit = Qubit();
            let tmp2: Qubit = Qubit();
            andOracle(a, b, tmp1);
            andOracle(tmp1, c, tmp2);
            tmp2.z();
        }

        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        let c: Qubit = Qubit();
        a.h();
        b.h();
        c.h();
        nestedPhaseAnd3(a, b, c);
    "#;

    let (compiled, fidelity) =
        compile_and_verify("nested_qfree", out_param_source).expect("nested qfree verify");
    assert!((fidelity - 1.0).abs() < EPS);
    let circuit = compiled.get_optimized_circuit();
    let sv = Statevector::simulate(circuit).expect("simulate nested qfree");

    // All 4 ancillas (q3..q6) must be strictly |0000>.
    let anc_probs = sv.get_marginal_probabilities(&[
        QubitId::new(3),
        QubitId::new(4),
        QubitId::new(5),
        QubitId::new(6),
    ]);
    assert!(
        (anc_probs[0] - 1.0).abs() < EPS,
        "All nested ancillas must return to |0000>, got P(0000)={}",
        anc_probs[0]
    );
    let purity =
        reduced_subsystem_purity(&sv, &[QubitId::new(0), QubitId::new(1), QubitId::new(2)]);
    assert!((purity - 1.0).abs() < EPS);

    let norm = (8.0_f64).sqrt().recip();
    for x in 0..8usize {
        let exp = if x == 7 { -norm } else { norm };
        assert!((sv.get_amplitudes()[x].get_re() - exp).abs() < EPS);
    }

    // Silq return-value style: `let tmp = computeAnd(a, b); tmp.z();`
    let return_style_source = r#"
        qfree circuit computeAnd(const a: Qubit, const b: Qubit): Qubit {
            let tmp: Qubit = Qubit();
            ccx(a, b, tmp);
            return tmp;
        }

        mfree circuit phaseViaReturn(const a: Qubit, const b: Qubit) {
            let flag: Qubit = computeAnd(a, b);
            flag.z();
        }

        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        a.h();
        b.h();
        phaseViaReturn(a, b);
    "#;

    let (compiled_ret, fid_ret) =
        compile_and_verify("return_qfree", return_style_source).expect("return-style qfree verify");
    assert!((fid_ret - 1.0).abs() < EPS);
    let sv_ret = Statevector::simulate(compiled_ret.get_optimized_circuit()).expect("sim return");
    let expected = [0.5, 0.5, 0.5, -0.5, 0.0, 0.0, 0.0, 0.0];
    for (idx, &exp) in expected.iter().enumerate() {
        assert!((sv_ret.get_amplitudes()[idx].get_re() - exp).abs() < EPS);
    }
    let ret_purity = reduced_subsystem_purity(&sv_ret, &[QubitId::new(0), QubitId::new(1)]);
    assert!((ret_purity - 1.0).abs() < EPS);
}

/// Verifies `const` parameters are borrowed (usable multiple times across calls without being
/// consumed), and verifies loop-scoped ancillas inside a `qfree` circuit.
#[test]
fn test_const_borrowing_reuse_and_loop_scoped_ancillas() {
    let source = r#"
        qfree circuit parityOracle(const reg: QRegister, target: Qubit) {
            let acc: Qubit = Qubit();
            for (let i = 0; i < reg.size(); i++) {
                cx(reg[i], acc);
            }
            cx(acc, target);
        }

        mfree circuit phaseFlipAnd(const a: Qubit, const b: Qubit) {
            let tmp: Qubit = Qubit();
            ccx(a, b, tmp);
            tmp.z();
        }

        let reg: QRegister = QRegister(3);
        reg[0].x();
        reg[2].x();
        let par: Qubit = Qubit();
        // Applying parityOracle twice on const reg keeps reg alive and computes par ^= parity ^= parity = 0.
        parityOracle(reg, par);
        // Reuse const parameters in phaseFlipAnd and then measure.
        phaseFlipAnd(reg[0], reg[2]);
        let m_par: Measurement = measure(par);
        let m_reg: Measurement = reg.measureAll();
    "#;

    let (compiled, fidelity) =
        compile_and_verify("const_reuse_loop", source).expect("const reuse and loop ancilla");
    assert!((fidelity - 1.0).abs() < EPS);

    let (_, report) =
        compile_and_run("const_reuse_loop", source, 256, DEFAULT_SEED).expect("run failed");
    // reg = |101> has even parity (1 ^ 0 ^ 1 = 0), so par = 0 with probability 1.0.
    let par_probs = report.get_outcomes()[0].get_probabilities();
    assert!((par_probs[0] - 1.0).abs() < EPS);
    assert!(!compiled.get_optimized_circuit().get_uncomputed_ancillas().is_empty());
}

/// Verifies `Gate::adjoint()` for every unitary gate variant and `None` for non-unitary ops,
/// plus `adjoint circuitName(...)` exact unitary inversion.
#[test]
fn test_gate_adjoint_and_adjoint_circuit_call() {
    let q0 = QubitId::new(0);
    let q1 = QubitId::new(1);
    let q2 = QubitId::new(2);

    // Build a 1-qubit non-trivial unitary matrix (e^{i*0.3} * Ry(0.7))
    let phase = Complex::from_phase(0.3);
    let (s, c) = (0.35_f64).sin_cos();
    let u_entries = vec![
        Amplitude::new((phase * Complex::new(c, 0.0)).get_re(), (phase * Complex::new(c, 0.0)).get_im()),
        Amplitude::new((phase * Complex::new(-s, 0.0)).get_re(), (phase * Complex::new(-s, 0.0)).get_im()),
        Amplitude::new((phase * Complex::new(s, 0.0)).get_re(), (phase * Complex::new(s, 0.0)).get_im()),
        Amplitude::new((phase * Complex::new(c, 0.0)).get_re(), (phase * Complex::new(c, 0.0)).get_im()),
    ];

    let unitary_gates = vec![
        Gate::H(q0),
        Gate::X(q0),
        Gate::Y(q0),
        Gate::Z(q0),
        Gate::S(q0),
        Gate::Sdg(q0),
        Gate::T(q0),
        Gate::Tdg(q0),
        Gate::Rx(q0, 0.73),
        Gate::Ry(q1, -1.19),
        Gate::Rz(q2, 2.05),
        Gate::Phase(q1, 0.61),
        Gate::Cx { control: q0, target: q1 },
        Gate::Cz { control: q1, target: q2 },
        Gate::CPhase { control: q0, target: q2, angle: 0.91 },
        Gate::Swap(q0, q2),
        Gate::Ccx { control_a: q0, control_b: q1, target: q2 },
        Gate::UnitaryMatrix {
            label: "u_test".to_string(),
            qubits: vec![q0],
            dimension: 2,
            entries: u_entries,
        },
    ];

    // Prepare an asymmetric 3-qubit entangled state, apply U then U^\dagger, verify exact return.
    let prep = vec![
        Gate::Ry(q0, 0.4),
        Gate::Rx(q1, 1.1),
        Gate::Cx { control: q0, target: q1 },
        Gate::Rz(q2, 0.8),
        Gate::Cx { control: q1, target: q2 },
    ];
    let mut roundtrip = prep.clone();
    roundtrip.extend(unitary_gates.iter().cloned());
    for g in unitary_gates.iter().rev() {
        roundtrip.push(g.adjoint().expect("unitary gate must have an adjoint"));
    }

    let c_ref = Circuit::from_parts("ref", 3, prep, Vec::new());
    let c_rt = Circuit::from_parts("rt", 3, roundtrip, Vec::new());
    let fid = verify_circuit_equivalence(&c_ref, &c_rt, EPS).expect("U * U^dag == I");
    assert!((fid - 1.0).abs() < EPS);

    // Non-unitary gates return None for adjoint().
    let dm = DensityMatrix::plus();
    let dm_mat = dm.get_matrix();
    let mut dm_entries = Vec::with_capacity(4);
    for r in 0..2 {
        for c in 0..2 {
            let v = dm_mat.get(r, c);
            dm_entries.push(Amplitude::new(v.get_re(), v.get_im()));
        }
    }
    assert!(Gate::Channel {
        label: "ch".to_string(),
        qubits: vec![q0],
        dimension: 2,
        kraus_operators: vec![],
    }
    .adjoint()
    .is_none());
    assert!(Gate::DensityPrep {
        label: "dp".to_string(),
        qubits: vec![q0],
        dimension: 2,
        entries: dm_entries,
    }
    .adjoint()
    .is_none());
    assert!(Gate::StatePrep {
        label: "sp".to_string(),
        qubits: vec![q0],
        amplitudes: vec![Amplitude::new(FRAC_1_SQRT_2, 0.0), Amplitude::new(FRAC_1_SQRT_2, 0.0)],
    }
    .adjoint()
    .is_none());

    // Surface `adjoint` circuit call: U followed by `adjoint U` returns to exact |000>.
    let adjoint_source = r#"
        mfree circuit entangleRotate(a: Qubit, b: Qubit) {
            let tmp: Qubit = Qubit();
            a.h();
            a.t();
            cx(a, b);
            b.ry(0.85);
            ccx(a, b, tmp);
            tmp.rz(1.2);
        }

        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        entangleRotate(q0, q1);
        adjoint entangleRotate(q0, q1);
    "#;

    let (compiled, fid_adj) =
        compile_and_verify("adjoint_call", adjoint_source).expect("adjoint call should verify");
    assert!((fid_adj - 1.0).abs() < EPS);
    let sv = Statevector::simulate(compiled.get_optimized_circuit()).expect("simulate adjoint");
    assert!(
        (sv.get_amplitudes()[0].norm_sq() - 1.0).abs() < EPS,
        "U followed by adjoint U must restore |00...0> with probability 1.0, got {:?}",
        sv.get_amplitudes()[0]
    );

    // Suppress unused constant warning check
    assert!((PI - std::f64::consts::PI).abs() < EPS);
}

/// Verifies all negative compile-time static checks for `EffectViolation`, `ConstViolation`,
/// `UnsafeUncomputation`, and `NoCloningViolation`.
#[test]
fn test_negative_static_checks_for_effects_const_and_unsafe_uncomputation() {
    // 1. Non-qfree operations (`H`, `Rx`, `Ry`, `Y`, `Z`) inside `qfree` -> EffectViolation.
    assert_semantic_error(
        "qfree circuit badH(a: Qubit) { a.h(); }",
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        "qfree circuit badRx(a: Qubit) { rx(a, 0.5); }",
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        "qfree circuit badRy(a: Qubit) { ry(a, 0.5); }",
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        "qfree circuit badZ(a: Qubit) { a.z(); }",
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        r#"
            mfree circuit mHelper(const a: Qubit, const b: Qubit) {
                let t: Qubit = Qubit();
                ccx(a, b, t);
                t.z();
            }
            qfree circuit badCall(const a: Qubit, const b: Qubit) {
                mHelper(a, b);
            }
        "#,
        SemanticErrorKind::EffectViolation,
    );

    // 2. Measurement and noisy channels inside `mfree` and `qfree` -> EffectViolation.
    assert_semantic_error(
        "mfree circuit badMeasure(a: Qubit): Measurement { return measure(a); }",
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        "qfree circuit badMeasureQ(a: Qubit): Measurement { return a.measure(); }",
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        r#"
            mfree circuit badChannel(a: Qubit) {
                let depol: Channel = Channel.depolarizing(0.1);
                depol.apply(a);
            }
        "#,
        SemanticErrorKind::EffectViolation,
    );
    assert_semantic_error(
        r#"
            circuit generalCircuit(a: Qubit) {
                let m: Measurement = measure(a);
            }
            let q: Qubit = Qubit();
            adjoint generalCircuit(q);
        "#,
        SemanticErrorKind::EffectViolation,
    );

    // 3. Mutating or consuming a `const` parameter -> ConstViolation.
    assert_semantic_error(
        "mfree circuit badConstH(const a: Qubit) { a.h(); }",
        SemanticErrorKind::ConstViolation,
    );
    assert_semantic_error(
        "qfree circuit badConstX(const a: Qubit) { a.x(); }",
        SemanticErrorKind::ConstViolation,
    );
    assert_semantic_error(
        r#"
            qfree circuit badConstTarget(const a: Qubit) {
                let tmp: Qubit = Qubit();
                x(tmp);
                cx(tmp, a);
            }
        "#,
        SemanticErrorKind::ConstViolation,
    );
    assert_semantic_error(
        "circuit badConstMeasure(const a: Qubit): Measurement { return measure(a); }",
        SemanticErrorKind::ConstViolation,
    );
    assert_semantic_error(
        "qfree circuit badConstMove(const a: Qubit) { let b: Qubit = a; }",
        SemanticErrorKind::ConstViolation,
    );
    assert_semantic_error(
        r#"
            qfree circuit mutates(q: Qubit) { x(q); }
            qfree circuit badPassConst(const a: Qubit) { mutates(a); }
        "#,
        SemanticErrorKind::ConstViolation,
    );
    assert_semantic_error(
        "mfree circuit badConstReg(const r: QRegister) { r[0].h(); }",
        SemanticErrorKind::ConstViolation,
    );

    // 4. Duplicate `const` arguments still violate no-cloning.
    assert_semantic_error(
        r#"
            mfree circuit phaseFlipAnd(const a: Qubit, const b: Qubit) {
                let tmp: Qubit = Qubit();
                ccx(a, b, tmp);
                tmp.z();
            }
            let a: Qubit = Qubit();
            phaseFlipAnd(a, a);
        "#,
        SemanticErrorKind::NoCloningViolation,
    );

    // 5. Applying a non-diagonal gate (`H`, `Rx`, `Ry`, `Y`) to an auto-uncomputed ancilla -> UnsafeUncomputation.
    assert_semantic_error(
        r#"
            mfree circuit badAncillaH(const a: Qubit, const b: Qubit) {
                let tmp: Qubit = Qubit();
                ccx(a, b, tmp);
                tmp.h();
            }
        "#,
        SemanticErrorKind::UnsafeUncomputation,
    );
    assert_semantic_error(
        r#"
            mfree circuit badAncillaRy(const a: Qubit) {
                let tmp: Qubit = Qubit();
                cx(a, tmp);
                tmp.ry(0.5);
            }
        "#,
        SemanticErrorKind::UnsafeUncomputation,
    );

    // 6. Modifying a dependency of an active ancilla before scope exit -> UnsafeUncomputation.
    assert_semantic_error(
        r#"
            mfree circuit badDepMutate(a: Qubit, const b: Qubit) {
                let tmp: Qubit = Qubit();
                ccx(a, b, tmp);
                a.x();
                tmp.z();
            }
        "#,
        SemanticErrorKind::UnsafeUncomputation,
    );
    assert_semantic_error(
        r#"
            mfree circuit badDepH(a: Qubit, const b: Qubit) {
                let tmp: Qubit = Qubit();
                ccx(a, b, tmp);
                a.h();
            }
        "#,
        SemanticErrorKind::UnsafeUncomputation,
    );

    // 7. Outer ancilla depending on an inner-block ancilla that gets uncomputed early -> UnsafeUncomputation.
    assert_semantic_error(
        r#"
            qfree circuit badNestedScopeDep(const a: Qubit, const b: Qubit) {
                let outer: Qubit = Qubit();
                if (true) {
                    let inner: Qubit = Qubit();
                    ccx(a, b, inner);
                    cx(inner, outer);
                }
            }
        "#,
        SemanticErrorKind::UnsafeUncomputation,
    );
}

/// Verifies `examples/auto_uncompute.ql` end-to-end: compiles, verifies differential equivalence,
/// simulates deterministic Grover |11> amplification and 3-input AND = |1>, and disentangles
/// every automatically uncomputed ancilla back to |0>.
#[test]
fn test_auto_uncompute_example_end_to_end() {
    let example_path = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples/auto_uncompute.ql");
    let source = fs::read_to_string(&example_path).expect("read examples/auto_uncompute.ql");

    let (compiled, fidelity) =
        compile_and_verify("auto_uncompute", &source).expect("example must compile and verify");
    assert!((fidelity - 1.0).abs() < EPS);

    let circuit = compiled.get_optimized_circuit();
    assert!(
        !circuit.get_uncomputed_ancillas().is_empty(),
        "Example must record automatically uncomputed ancillas"
    );

    // Every automatically uncomputed ancilla must finish strictly in |0> with probability 1.0.
    let sv = Statevector::simulate(circuit).expect("simulate example statevector");
    for &anc in circuit.get_uncomputed_ancillas() {
        let probs = sv.get_marginal_probabilities(&[anc]);
        assert!(
            (probs[0] - 1.0).abs() < EPS,
            "Auto-uncomputed ancilla {} did not return to |0>: P(0)={}, P(1)={}",
            anc,
            probs[0],
            probs[1]
        );
    }

    // Check readout probabilities: grover_two -> |11> (index 3) with P=1.0; and_out -> |1> (index 1) with P=1.0.
    let (_, report) = compile_and_run("auto_uncompute", &source, 512, DEFAULT_SEED)
        .expect("simulate example readouts");
    assert_eq!(report.get_outcomes().len(), 2);
    let grover_probs = report.get_outcomes()[0].get_probabilities();
    assert!((grover_probs[3] - 1.0).abs() < EPS, "Grover |11> P(11) must be 1.0");
    let and_probs = report.get_outcomes()[1].get_probabilities();
    assert!((and_probs[1] - 1.0).abs() < EPS, "3-input AND on |111> must output |1>");

    // Also confirm OpenQASM 3.0 and TypeScript bindings emit cleanly.
    let bundle = compile_source("auto_uncompute", &source).expect("compile_source");
    assert!(bundle.get_openqasm3().contains("OPENQASM 3.0;"));
    assert!(bundle.get_typescript().contains("CIRCUIT_SPEC"));
}
