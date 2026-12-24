//! Integration and physics-accuracy tests for Milestone 1: Dynamic Mid-Circuit Measurement Feedback.
//!
//! Covers:
//! 1. Dynamic quantum teleportation across arbitrary single-qubit states (both exact
//!    density-instrument fidelity = 1.0 and per-shot projective trajectory simulation).
//! 2. Mid-circuit active `reset()` and qubit reuse (including partial reset of entangled states).
//! 3. Bounded `while` repeat-until-success loops (exact geometric distribution and trajectory shots).
//! 4. Runtime classical boolean conditions (`==`, `!=`, `!`, `&&`, `||`, bare `Bit`, `if/else`).
//! 5. Negative static semantic checks (branch-divergent ownership, loop ownership invariant,
//!    reset on moved qubit, use-after-measureBit, runtime `Bit` in compile-time positions).
//! 6. Basic-block optimizer soundness across `MeasureBit`/`Reset`/`IfBit`/`WhileBit` boundaries
//!    and exact differential verification.
//! 7. OpenQASM 3.0 emission for `bit[k] c`, `measure`, `reset`, `if/else`, and `while`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::dispatch::dispatch_command;
use q_lang::ir::circuit::{Circuit, ClassicalExpr, Gate, Op, QubitId};
use q_lang::qit::state::DensityMatrix;
use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::density::DensityState;
use q_lang::simulator::sampler::{Sampler, DEFAULT_SEED};
use q_lang::simulator::statevector::{verify_circuit_equivalence, Statevector};
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source, CompileError};
use std::f64::consts::PI;

/// Helper constructing the exact single-qubit density matrix for $R_z(\phi) R_y(\theta) |0\rangle$.
///
/// @param theta Polar Bloch angle in radians.
/// @param phi Azimuthal Bloch phase in radians.
/// @return Exact pure `DensityMatrix`.
fn target_single_qubit_state(theta: f64, phi: f64) -> DensityMatrix {
    let half_t = theta / 2.0;
    let half_p = phi / 2.0;
    let a0 = Complex::from_phase(-half_p) * Complex::new(half_t.cos(), 0.0);
    let a1 = Complex::from_phase(half_p) * Complex::new(half_t.sin(), 0.0);
    DensityMatrix::from_ket(&[a0, a1]).expect("valid normalized ket")
}

/// Verifies dynamic quantum teleportation achieves exact fidelity 1.0 across multiple $(\theta, \phi)$ states
/// on both the exact density-instrument simulator and per-shot projective trajectory simulator.
#[test]
fn test_dynamic_teleportation_exact_fidelity_and_trajectories() {
    let test_angles = [
        (0.0, 0.0),
        (PI, 0.0),
        (PI / 2.0, 0.0),
        (1.15, 0.73),
        (2.37, -1.42),
    ];

    for (theta, phi) in test_angles {
        let source = format!(
            r#"
            let q0: Qubit = Qubit();
            let q1: Qubit = Qubit();
            let q2: Qubit = Qubit();

            q0.ry({theta});
            q0.rz({phi});

            q1.h();
            q1.cx(q2);

            q0.cx(q1);
            q0.h();
            let b0: Bit = q0.measureBit();
            let b1: Bit = q1.measureBit();

            if (b1 == 1) {{
                q2.x();
            }}
            if (b0 == 1) {{
                q2.z();
            }}

            let bob: Measurement = q2.measure();
            "#,
            theta = theta,
            phi = phi
        );

        let (compiled, verify_fid) =
            compile_and_verify("teleport", &source).expect("teleport should verify");
        assert!(
            (verify_fid - 1.0).abs() < 1e-10,
            "Differential verify fidelity expected 1.0, got {}",
            verify_fid
        );
        let circuit = compiled.get_optimized_circuit();
        assert!(circuit.is_dynamic());
        assert_eq!(circuit.get_num_cbits(), 2);
        assert!(circuit.flatten_static_gates().is_none());

        // 1. Exact quantum-instrument check: reduced density matrix of q2 equals |psi><psi| with F = 1.0.
        let rho = DensityState::simulate(circuit).expect("density simulation should succeed");
        assert!((rho.get_trace() - 1.0).abs() < 1e-12);
        let reduced_q2 = DensityMatrix::new(rho.get_reduced_density_matrix(&[QubitId::new(2)]))
            .expect("valid reduced density matrix");
        let expected_psi = target_single_qubit_state(theta, phi);
        let fid = reduced_q2
            .fidelity(&expected_psi)
            .expect("fidelity computation should succeed");
        assert!(
            (fid - 1.0).abs() < 1e-10,
            "Teleportation fidelity for ({}, {}) expected 1.0, got {}",
            theta,
            phi,
            fid
        );

        // 2. Per-shot trajectory check: verify every single trajectory collapses Bell bits and reproduces |psi> on q2!
        let mut sampler = Sampler::from_seed(DEFAULT_SEED);
        let mut seen_outcomes = [0usize; 4];
        for _ in 0..80 {
            let (sv, cbits) = Statevector::simulate_dynamic_shot(circuit, &mut sampler)
                .expect("trajectory shot should succeed");
            assert_eq!(cbits.len(), 2);
            let idx = ((cbits[0] as usize) << 1) | (cbits[1] as usize);
            seen_outcomes[idx] += 1;

            // Check that the marginal probability of q2 in this single shot matches |psi>.
            let q2_probs = sv.get_marginal_probabilities(&[QubitId::new(2)]);
            let expected_p0 = (theta / 2.0).cos().powi(2);
            let expected_p1 = (theta / 2.0).sin().powi(2);
            assert!(
                (q2_probs[0] - expected_p0).abs() < 1e-10
                    && (q2_probs[1] - expected_p1).abs() < 1e-10,
                "Single-shot teleportation marginal mismatch for ({}, {}): got {:?}, expected [{}, {}]",
                theta,
                phi,
                q2_probs,
                expected_p0,
                expected_p1
            );
        }
        // All 4 Bell measurement outcomes should occur across 80 shots.
        assert!(
            seen_outcomes.iter().all(|&c| c > 0),
            "Expected all 4 Bell outcomes to be sampled, got {:?}",
            seen_outcomes
        );

        // 3. Trajectory batch simulation matches exact Born probabilities.
        let batch = Statevector::simulate_dynamic_shots(circuit, 2000, DEFAULT_SEED)
            .expect("dynamic batch shots should succeed");
        let emp_probs = batch.get_readout_probabilities(0);
        let expected_p0 = (theta / 2.0).cos().powi(2);
        assert!(
            (emp_probs[0] - expected_p0).abs() < 0.04,
            "Empirical trajectory P(0) = {} diverged from exact {}",
            emp_probs[0],
            expected_p0
        );
    }
}

/// Compiles, verifies, and runs the `examples/dynamic_teleportation.ql` showcase file end-to-end.
#[test]
fn test_dynamic_teleportation_example_file() {
    let source = std::fs::read_to_string("examples/dynamic_teleportation.ql")
        .expect("examples/dynamic_teleportation.ql should exist");
    let (compiled, fidelity) =
        compile_and_verify("dynamic_teleportation", &source).expect("example should verify");
    assert!((fidelity - 1.0).abs() < 1e-10);
    assert!(compiled.get_optimized_circuit().is_dynamic());

    let (_, report) =
        compile_and_run("dynamic_teleportation", &source, 1024, DEFAULT_SEED)
            .expect("example should run");
    assert!(report.is_dynamic());
    assert_eq!(report.get_outcomes().len(), 2);

    // teleport_verified: uncomputed q2 must return |0> with probability 1.0.
    let tp = &report.get_outcomes()[0];
    assert_eq!(tp.get_name(), "teleport_verified");
    assert!((tp.get_probabilities()[0] - 1.0).abs() < 1e-10);

    // reused_q0: reset q0 followed by X must return |1> with probability 1.0.
    let reused = &report.get_outcomes()[1];
    assert_eq!(reused.get_name(), "reused_q0");
    assert!((reused.get_probabilities()[1] - 1.0).abs() < 1e-10);
}

/// Verifies active mid-circuit `reset()` restores measured qubits to `|0>` and permits safe reuse.
#[test]
fn test_qubit_reset_and_reuse_semantics_and_physics() {
    let source = r#"
        let q: Qubit = Qubit();
        q.x();
        let b1: Bit = measureBit(q);
        reset(q);

        // After reset, q is exact |0>, independent of b1 = 1.
        let b2: Bit = q.measureBit();
        q.reset();

        // Reuse q once more: apply X only if b1 == 1 && b2 == 0 (always true here).
        if (b1 == 1 && b2 == 0) {
            q.x();
        }
        let final_q: Measurement = q.measure();
    "#;

    let (compiled, fid) = compile_and_verify("reset_reuse", source).expect("reset circuit verifies");
    assert!((fid - 1.0).abs() < 1e-10);

    let (_, report) = compile_and_run("reset_reuse", source, 512, DEFAULT_SEED).expect("runs");
    let out = &report.get_outcomes()[0];
    assert!((out.get_probabilities()[1] - 1.0).abs() < 1e-12);

    // Also verify resetting one half of a Bell pair collapses it to |0> while leaving partner maximally mixed!
    let bell_reset_src = r#"
        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        a.h();
        a.cx(b);
        a.reset();
        let out_a: Measurement = a.measure();
        let out_b: Measurement = b.measure();
    "#;
    let compiled_bell = compile_source("bell_reset", bell_reset_src).expect("compiles");
    let rho = DensityState::simulate(compiled_bell.get_optimized_circuit()).expect("simulates");
    // Purity of |0><0| (x) I/2 is 1 * 0.5 = 0.5.
    assert!((rho.get_purity() - 0.5).abs() < 1e-12);
    let probs_a = rho.get_marginal_probabilities(&[QubitId::new(0)]);
    let probs_b = rho.get_marginal_probabilities(&[QubitId::new(1)]);
    assert!((probs_a[0] - 1.0).abs() < 1e-12);
    assert!((probs_b[0] - 0.5).abs() < 1e-12 && (probs_b[1] - 0.5).abs() < 1e-12);

    // Also verify QASM contains reset instructions.
    assert!(compiled.get_openqasm3().contains("reset q[0];"));
}

/// Verifies bounded `while` repeat-until-success loop matches exact geometric probability and trajectory shots.
#[test]
fn test_bounded_while_repeat_until_success() {
    let source = r#"
        let anc: Qubit = Qubit();
        let target: Qubit = Qubit();

        anc.h();
        let b: Bit = anc.measureBit();

        // Retry until anc measures 0 (up to 10 retries => 11 total Bernoulli(0.5) trials).
        while (b == 1, max: 10) {
            anc.reset();
            anc.h();
            b = anc.measureBit();
        }

        // Flip target iff loop succeeded in obtaining b == 0.
        if (b == 0) {
            target.x();
        }

        let target_out: Measurement = target.measure();
    "#;

    let (compiled, verify_fid) =
        compile_and_verify("rus_loop", source).expect("repeat-until-success should verify");
    assert!((verify_fid - 1.0).abs() < 1e-10);

    let circuit = compiled.get_optimized_circuit();
    let ensemble = DensityState::simulate_ensemble(circuit).expect("ensemble simulates");

    // Exact probability that all 11 trials gave 1 is 2^(-11).
    let p_fail_exact = 0.5f64.powi(11);
    let p_succ_exact = 1.0 - p_fail_exact;

    let p_b0 = ensemble.get(&vec![0u8]).map_or(0.0, |r| r.get_trace());
    let p_b1 = ensemble.get(&vec![1u8]).map_or(0.0, |r| r.get_trace());
    assert!(
        (p_b0 - p_succ_exact).abs() < 1e-12,
        "Expected P(b=0) = {}, got {}",
        p_succ_exact,
        p_b0
    );
    assert!(
        (p_b1 - p_fail_exact).abs() < 1e-12,
        "Expected P(b=1) = {}, got {}",
        p_fail_exact,
        p_b1
    );

    // Check SimulationReport matches exact target probability.
    let (_, report) = compile_and_run("rus_loop", source, 1024, DEFAULT_SEED).expect("runs");
    let target_probs = report.get_outcomes()[0].get_probabilities();
    assert!((target_probs[1] - p_succ_exact).abs() < 1e-12);

    // Check trajectory simulation matches closely too.
    let traj = Statevector::simulate_dynamic_shots(circuit, 2000, DEFAULT_SEED)
        .expect("trajectory simulation runs");
    assert!(traj.get_readout_probabilities(0)[1] > 0.99);

    // Check OpenQASM 3.0 emits a `while (c[0] == 1)` block.
    let qasm = compiled.get_openqasm3();
    assert!(qasm.contains("while (c[0] == 1) {"));
    assert!(qasm.contains("reset q[0];"));
    assert!(qasm.contains("c[0] = measure q[0];"));
}

/// Verifies compound runtime classical expressions (`!b`, `b != 1`, `&&`, `||`, bare `Bit`, `if/else`).
#[test]
fn test_compound_runtime_classical_conditions() {
    let source = r#"
        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        let out: Qubit = Qubit();

        // Deterministic outcomes: b0 = 1, b1 = 0.
        q0.x();
        let b0: Bit = q0.measureBit();
        let b1: Bit = q1.measureBit();

        // Bare Bit + negation + != + && + || + else branch.
        if (b0 && !b1) {
            out.x();
        } else {
            out.z();
        }

        if (b1 != 1 || b0 == 0) {
            // Always true (b1 != 1), flips |1> -> |0>.
            out.x();
        }

        let flag: Bool = (b0 == 1 && b1 == 0);
        if (flag) {
            // Always true, flips |0> -> |1>.
            out.x();
        }

        let res: Measurement = out.measure();
    "#;

    let (_, fid) = compile_and_verify("compound_cond", source).expect("verifies");
    assert!((fid - 1.0).abs() < 1e-10);
    let (_, report) = compile_and_run("compound_cond", source, 256, DEFAULT_SEED).expect("runs");
    assert!((report.get_outcomes()[0].get_probabilities()[1] - 1.0).abs() < 1e-12);
}

/// Verifies static affine checker rejects branch-divergent consumption, loop consumption,
/// resetting a moved qubit, use-after-measureBit, and runtime `Bit` in compile-time positions.
#[test]
fn test_negative_static_checks_for_dynamic_feedback() {
    let cases: Vec<(&str, &str, SemanticErrorKind)> = vec![
        (
            "divergent if without else",
            r#"
            let q0: Qubit = Qubit();
            let q1: Qubit = Qubit();
            let b: Bit = q0.measureBit();
            if (b == 1) {
                let c: Bit = q1.measureBit();
            }
            "#,
            SemanticErrorKind::BranchOwnershipMismatch,
        ),
        (
            "divergent if/else consumption",
            r#"
            let q0: Qubit = Qubit();
            let q1: Qubit = Qubit();
            let b: Bit = q0.measureBit();
            if (b == 1) {
                let c: Bit = q1.measureBit();
            } else {
                q1.x();
            }
            "#,
            SemanticErrorKind::BranchOwnershipMismatch,
        ),
        (
            "while loop consumes outer qubit without reset",
            r#"
            let anc: Qubit = Qubit();
            let q: Qubit = Qubit();
            let b: Bit = anc.measureBit();
            while (b == 1) {
                let c: Bit = q.measureBit();
            }
            "#,
            SemanticErrorKind::BranchOwnershipMismatch,
        ),
        (
            "reset on moved qubit via method",
            r#"
            let q0: Qubit = Qubit();
            let q1: Qubit = q0;
            q0.reset();
            "#,
            SemanticErrorKind::NoCloningViolation,
        ),
        (
            "reset on moved qubit via function",
            r#"
            let q0: Qubit = Qubit();
            let q1: Qubit = q0;
            reset(q0);
            "#,
            SemanticErrorKind::NoCloningViolation,
        ),
        (
            "use after measureBit without reset",
            r#"
            let q: Qubit = Qubit();
            let b: Bit = q.measureBit();
            q.h();
            "#,
            SemanticErrorKind::UseAfterMeasure,
        ),
        (
            "runtime Bit used as QRegister size",
            r#"
            let q: Qubit = Qubit();
            let b: Bit = q.measureBit();
            let reg: QRegister = QRegister(b);
            "#,
            SemanticErrorKind::StageMismatch,
        ),
        (
            "runtime Bit used as for-range bound",
            r#"
            let q: Qubit = Qubit();
            let b: Bit = q.measureBit();
            for i in 0..b {
            }
            "#,
            SemanticErrorKind::StageMismatch,
        ),
        (
            "runtime Bit used in Graph.cycle",
            r#"
            let q: Qubit = Qubit();
            let b: Bit = q.measureBit();
            let g: Graph = Graph.cycle(b);
            "#,
            SemanticErrorKind::StageMismatch,
        ),
        (
            "runtime Bit used as while max bound",
            r#"
            let q: Qubit = Qubit();
            let b: Bit = q.measureBit();
            while (b == 1, max: b) {
                q.reset();
                b = q.measureBit();
            }
            "#,
            SemanticErrorKind::StageMismatch,
        ),
        (
            "invalid Bit comparison literal",
            r#"
            let q: Qubit = Qubit();
            let b: Bit = q.measureBit();
            if (b == 2) {
            }
            "#,
            SemanticErrorKind::InvalidArguments,
        ),
    ];

    for (label, source, expected_kind) in cases {
        let err = check_source(source)
            .expect_err(&format!("Case '{}' should fail static semantic check", label));
        match err {
            CompileError::Semantic(errors) => {
                assert!(
                    errors.iter().any(|e| *e.get_kind() == expected_kind),
                    "Case '{}': expected {:?}, got {:?}",
                    label,
                    expected_kind,
                    errors
                );
            }
            other => panic!("Case '{}': expected Semantic error, got {:?}", label, other),
        }
    }
}

/// Verifies basic-block optimizer never commutes gates across dynamic boundaries while still
/// canceling redundant gates inside branches and basic blocks, and verifies differential checker soundness.
#[test]
fn test_optimizer_basic_block_soundness_and_verifier() {
    // 1. Gates separated by MeasureBit/Reset must NOT cancel!
    //    q: X -> measureBit (b=1) -> reset (|0>) -> X (|1>). If X..X canceled, b would be 0 and q would be |0>!
    let barrier_src = r#"
        let q: Qubit = Qubit();
        let target: Qubit = Qubit();

        // Redundant H*H in first basic block SHOULD cancel.
        target.h();
        target.h();

        // X before measureBit and X after reset MUST NOT cancel across barriers.
        q.x();
        let b: Bit = q.measureBit();
        q.reset();
        q.x();

        // Redundant Z*Z inside `then` branch SHOULD cancel, leaving only X.
        if (b == 1) {
            target.z();
            target.z();
            target.x();
        } else {
            target.h();
            target.h();
        }

        let res_q: Measurement = q.measure();
        let res_t: Measurement = target.measure();
    "#;

    let (compiled, fid) =
        compile_and_verify("opt_barriers", barrier_src).expect("should verify with F=1.0");
    assert!((fid - 1.0).abs() < 1e-10);

    let report = compiled.get_optimization_report();
    // Before: target(H,H) + q(X) + q(X) + then(Z,Z,X) + else(H,H) = 9 gates.
    // After:  q(X) + q(X) + then(X) = 3 gates (6 redundant gates eliminated, barriers preserved!).
    assert_eq!(report.get_gates_before(), 9);
    assert_eq!(report.get_gates_after(), 3);

    let (_, sim) = compile_and_run("opt_barriers", barrier_src, 256, DEFAULT_SEED).expect("runs");
    assert!((sim.get_outcomes()[0].get_probabilities()[1] - 1.0).abs() < 1e-12);
    assert!((sim.get_outcomes()[1].get_probabilities()[1] - 1.0).abs() < 1e-12);

    // 2. Negative verifier check: mutating a dynamic circuit must fail `verify_circuit_equivalence`.
    let q0 = QubitId::new(0);
    let q1 = QubitId::new(1);
    let mut c_good = Circuit::new("good");
    let _ = c_good.allocate_register(2);
    let b = c_good.allocate_cbit();
    c_good.push_gate(Gate::H(q0));
    c_good.push_op(Op::MeasureBit { qubit: q0, target: b });
    c_good.push_op(Op::IfBit {
        condition: ClassicalExpr::Eq(b, 1),
        then_ops: vec![Op::Gate(Gate::X(q1))],
        else_ops: vec![],
    });

    let mut c_bad = Circuit::new("bad");
    let _ = c_bad.allocate_register(2);
    let b_bad = c_bad.allocate_cbit();
    c_bad.push_gate(Gate::H(q0));
    c_bad.push_op(Op::MeasureBit {
        qubit: q0,
        target: b_bad,
    });
    c_bad.push_op(Op::IfBit {
        condition: ClassicalExpr::Eq(b_bad, 1),
        then_ops: vec![Op::Gate(Gate::Z(q1))],
        else_ops: vec![],
    });

    let err = verify_circuit_equivalence(&c_good, &c_bad, 1e-10)
        .expect_err("non-equivalent dynamic circuits must fail verification");
    assert!(err.contains("Dynamic circuit equivalence failed"));
}

/// Verifies OpenQASM 3.0 codegen and CLI dispatcher support dynamic circuits cleanly.
#[test]
fn test_openqasm3_and_cli_dispatch_for_dynamic_circuits() {
    let source = r#"
        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        q0.h();
        let b: Bit = q0.measureBit();
        if (b == 1) {
            q1.x();
        } else {
            q1.z();
        }
        q0.reset();
        let out: Measurement = q1.measure();
    "#;

    let qasm = dispatch_command(&[
        "qasm".to_string(),
        "--code".to_string(),
        source.to_string(),
        "--name".to_string(),
        "dyn_qasm".to_string(),
    ])
    .expect("qasm dispatch succeeds");

    assert!(qasm.contains("OPENQASM 3.0;"));
    assert!(qasm.contains("qubit[2] q;"));
    assert!(qasm.contains("bit[1] c;"));
    assert!(qasm.contains("c[0] = measure q[0];"));
    assert!(qasm.contains("if (c[0] == 1) {"));
    assert!(qasm.contains("} else {"));
    assert!(qasm.contains("reset q[0];"));

    let verify_json = dispatch_command(&[
        "verify".to_string(),
        "--code".to_string(),
        source.to_string(),
        "--json".to_string(),
    ])
    .expect("verify dispatch succeeds");
    assert!(verify_json.contains("\"verified\":true"));

    let eval_json = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        source.to_string(),
        "--shots".to_string(),
        "256".to_string(),
        "--json".to_string(),
    ])
    .expect("eval dispatch succeeds");
    assert!(eval_json.contains("\"isDynamic\":true"));
}
