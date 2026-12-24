//! Verification tests for Adiabatic Quantum Computation (MaxCut & Adiabatic Grover),
//! Bernstein–Vazirani (phase & bit-oracle kickback), and Shor's Order-Finding & Factoring.
//!
//! Validates exact results from Sorbonne QAlg Lectures 1 & 3 and Exercises 1 & 3.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::algorithms::adiabatic::{
    evaluate_cut_value, run_adiabatic_grover, run_adiabatic_maxcut,
};
use q_lang::algorithms::shor::{continued_fraction_convergents, mod_pow, run_shor_order_finding};
use q_lang::ir::graph::Graph;
use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::{check_source, compile_and_run, compile_and_verify, CompileError};

/// Proves Adiabatic MaxCut finds exact optimal cuts on C_4 and C_5, computes positive spectral gaps,
/// and compiles through `.ql` into pure elementary OpenQASM 3.0 gates.
#[test]
fn test_adiabatic_maxcut_cycle_graphs_and_ql_syntax() {
    let c4 = Graph::cycle(4).unwrap();
    let rep4 = run_adiabatic_maxcut(&c4, 10.0, 64).unwrap();
    assert_eq!(rep4.get_optimal_cut_value(), 4);
    assert_eq!(rep4.get_best_cut_value(), 4);
    assert!(
        rep4.get_optimal_subspace_probability() > 0.90,
        "Expected > 90% probability in optimal MaxCut subspace on C_4, got {:.4}",
        rep4.get_optimal_subspace_probability()
    );
    assert!(rep4.get_minimum_spectral_gap().unwrap() > 0.1);

    let c5 = Graph::cycle(5).unwrap();
    let rep5 = run_adiabatic_maxcut(&c5, 10.0, 64).unwrap();
    assert_eq!(rep5.get_optimal_cut_value(), 4);
    assert_eq!(rep5.get_best_cut_value(), 4);
    assert!(rep5.get_optimal_subspace_probability() > 0.85);

    // Verify `.ql` syntax, optimizer merging of adjacent Rx half-steps, and differential equivalence!
    let source = r#"
        let g: Graph = Graph.cycle(4);
        let cut: Measurement = g.maxCutAdiabatic(time: 8.0, steps: 24);
    "#;
    let (compiled, fidelity) = compile_and_verify("maxcut_c4", source).expect("maxcut verify failed");
    assert!((fidelity - 1.0).abs() < 1e-10);
    // Adjacent Rx half-steps between Trotter slices should be merged by our peephole optimizer!
    assert!(
        compiled.get_optimization_report().get_gates_after()
            < compiled.get_optimization_report().get_gates_before()
    );
    let qasm = compiled.get_openqasm3();
    assert!(qasm.contains("rx(") && qasm.contains("rz(") && qasm.contains("cx "));
    assert!(!qasm.contains("synthesized"), "MaxCut must emit pure elementary gates");

    let (_, run_rep) = compile_and_run("maxcut_c4", source, 512, DEFAULT_SEED).unwrap();
    let best_state = run_rep.get_outcomes()[0].get_most_likely_state();
    assert_eq!(evaluate_cut_value(&c4, best_state), 4);
}

/// Proves 2D Adiabatic Grover analytical minimum gap 1/sqrt(N) and Roland-Cerf local schedule advantage.
#[test]
fn test_adiabatic_grover_gap_and_roland_cerf_schedule() {
    let local = run_adiabatic_grover(64, 80.0, 500, true).unwrap();
    assert!((local.get_analytical_min_gap() - 0.125).abs() < 1e-12);
    assert!(local.used_local_schedule());
    assert!(
        local.get_marked_probability() > 0.95,
        "Roland-Cerf local schedule should reach >95% at T=80 for N=64, got {:.4}",
        local.get_marked_probability()
    );

    let linear = run_adiabatic_grover(64, 80.0, 500, false).unwrap();
    assert!(!linear.used_local_schedule());
    assert!(
        local.get_marked_probability() > linear.get_marked_probability(),
        "Local schedule ({:.4}) should outperform linear schedule ({:.4}) at T=80",
        local.get_marked_probability(),
        linear.get_marked_probability()
    );
}

/// Proves Bernstein-Vazirani recovers secret strings with probability 1.0 in both phase and bit-kickback modes.
#[test]
fn test_bernstein_vazirani_phase_and_bit_oracle_equivalence() {
    let source = r#"
        let r1: QRegister = QRegister(5);
        let phaseRes: Measurement = r1.bernsteinVazirani(secret: 21, mode: "phase");
        let r2: QRegister = QRegister(5);
        let bitRes: Measurement = r2.bernsteinVazirani(secret: 21, mode: "bit");
    "#;
    let (_, fidelity) = compile_and_verify("bv_test", source).expect("bv verify failed");
    assert!((fidelity - 1.0).abs() < 1e-12);

    let (_, report) = compile_and_run("bv_test", source, 512, DEFAULT_SEED).expect("bv run failed");
    assert_eq!(report.get_outcomes().len(), 2);
    for outcome in report.get_outcomes() {
        assert_eq!(outcome.get_most_likely_state(), 21);
        assert!((outcome.get_most_likely_probability() - 1.0).abs() < 1e-12);
    }

    // Verify affine ownership: using register after bernsteinVazirani must fail statically.
    let bad = r#"
        let r: QRegister = QRegister(3);
        let m: Measurement = r.bernsteinVazirani(secret: 5);
        r.h(0);
    "#;
    let err = check_source(bad).expect_err("Use after bernsteinVazirani must fail");
    match err {
        CompileError::Semantic(errors) => {
            assert!(errors
                .iter()
                .any(|e| *e.get_kind() == SemanticErrorKind::UseAfterMeasure));
        }
        other => panic!("Expected semantic error, got {:?}", other),
    }
}

/// Proves Shor's quantum order-finding + continued-fractions factoring on N=15 (r=4) and N=21 (r=6).
#[test]
fn test_shor_order_finding_and_factoring_15_and_21() {
    // Direct check of continued-fraction convergents on non-dyadic fraction 85/256 ~= 1/3.
    let convs = continued_fraction_convergents(85, 256, 21);
    assert!(convs.contains(&(1, 3)));

    // N = 15, base a = 7: exact order r = 4 (7^4 = 2401 == 1 mod 15), factors (3, 5).
    let shor15 = run_shor_order_finding(15, 7, 8, DEFAULT_SEED).unwrap();
    assert_eq!(shor15.get_found_order(), 4);
    assert_eq!(mod_pow(7, 4, 15), 1);
    assert_eq!(shor15.get_factors(), Some((3, 5)));

    // N = 21, base a = 2: exact order r = 6 (does NOT divide 2^8 = 256 -> exercises continued fractions!), factors (3, 7).
    let shor21 = run_shor_order_finding(21, 2, 8, DEFAULT_SEED).unwrap();
    assert_eq!(shor21.get_found_order(), 6);
    assert_eq!(mod_pow(2, 6, 21), 1);
    assert_eq!(shor21.get_factors(), Some((3, 7)));
}
