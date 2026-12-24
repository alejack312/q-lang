//! End-to-end integration and physics-accuracy tests for `q-lang`.
//!
//! Covers:
//! 1. Lexer/parser syntax handling and error spans.
//! 2. Static type checking and affine no-cloning theorem enforcement.
//! 3. Peephole gate optimization and differential statevector equivalence verification.
//! 4. Exact quantum-mechanical accuracy for Bell states, Discrete/Continuous Quantum Walks,
//!    Grover's Search (2-, 3-, and 4-qubit), QFT/Inverse QFT, and Quantum Phase Estimation.
//! 5. OpenQASM 3.0 and TypeScript code generation.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source, CompileError};

/// Verifies that a Bell-pair `circuit` produces exact 50/50 |00> and |11> probabilities.
#[test]
fn test_bell_pair_circuit_exact_entanglement() {
    let source = r#"
        circuit bellPair(): Measurement {
            let a: Qubit = Qubit();
            let b: Qubit = Qubit();
            h(a);
            cx(a, b);
            return measure(a, b);
        }
        let bell: Measurement = bellPair();
    "#;

    let (compiled, fidelity) = compile_and_verify("bell", source).expect("bell circuit should verify");
    assert!((fidelity - 1.0).abs() < 1e-12);
    assert_eq!(compiled.get_optimized_circuit().get_num_qubits(), 2);

    let (_, report) = compile_and_run("bell", source, 2000, DEFAULT_SEED).expect("bell run failed");
    let outcome = &report.get_outcomes()[0];
    let probs = outcome.get_probabilities();
    assert!((probs[0] - 0.5).abs() < 1e-12, "P(00) should be 0.5");
    assert!(probs[1].abs() < 1e-12, "P(01) should be 0.0");
    assert!(probs[2].abs() < 1e-12, "P(10) should be 0.0");
    assert!((probs[3] - 0.5).abs() < 1e-12, "P(11) should be 0.5");
}

/// Verifies that static affine ownership rejects self-entanglement `cx(q, q)`.
#[test]
fn test_no_cloning_rejects_duplicate_gate_operand() {
    let source = r#"
        let q: Qubit = Qubit();
        cx(q, q);
    "#;
    let err = check_source(source).expect_err("cx(q, q) must fail static no-cloning check");
    match err {
        CompileError::Semantic(errors) => {
            assert!(
                errors
                    .iter()
                    .any(|e| *e.get_kind() == SemanticErrorKind::NoCloningViolation),
                "Expected NoCloningViolation, got {:?}",
                errors
            );
        }
        other => panic!("Expected semantic error, got {:?}", other),
    }
}

/// Verifies that moving a qubit (`let b = a;`) prevents subsequent use of `a`.
#[test]
fn test_no_cloning_rejects_use_after_move() {
    let source = r#"
        let a: Qubit = Qubit();
        let b: Qubit = a;
        h(a);
    "#;
    let err = check_source(source).expect_err("Using moved qubit must fail");
    match err {
        CompileError::Semantic(errors) => {
            assert!(
                errors
                    .iter()
                    .any(|e| *e.get_kind() == SemanticErrorKind::NoCloningViolation),
                "Expected NoCloningViolation, got {:?}",
                errors
            );
        }
        other => panic!("Expected semantic error, got {:?}", other),
    }
}

/// Verifies that applying a gate to a qubit after `measure(q)` is rejected statically.
#[test]
fn test_affine_checker_rejects_use_after_measure() {
    let source = r#"
        let q: Qubit = Qubit();
        h(q);
        let m: Measurement = measure(q);
        x(q);
    "#;
    let err = check_source(source).expect_err("Gate after measure(q) must fail");
    match err {
        CompileError::Semantic(errors) => {
            assert!(
                errors
                    .iter()
                    .any(|e| *e.get_kind() == SemanticErrorKind::UseAfterMeasure),
                "Expected UseAfterMeasure, got {:?}",
                errors
            );
        }
        other => panic!("Expected semantic error, got {:?}", other),
    }
}

/// Verifies that duplicate register indices like `reg.cx(1, 1)` are caught statically.
#[test]
fn test_no_cloning_rejects_duplicate_register_index() {
    let source = r#"
        let reg: QRegister = QRegister(3);
        reg.cx(1, 1);
    "#;
    let err = check_source(source).expect_err("reg.cx(1, 1) must fail");
    match err {
        CompileError::Semantic(errors) => {
            assert!(errors
                .iter()
                .any(|e| *e.get_kind() == SemanticErrorKind::NoCloningViolation));
        }
        other => panic!("Expected semantic error, got {:?}", other),
    }
}

/// Verifies that calling a measuring circuit consumes its qubit argument in the caller.
#[test]
fn test_affine_checker_tracks_circuit_consumption() {
    let source = r#"
        circuit consumeQubit(q: Qubit): Measurement {
            h(q);
            return measure(q);
        }
        let a: Qubit = Qubit();
        let res: Measurement = consumeQubit(a);
        z(a);
    "#;
    let err = check_source(source).expect_err("Using qubit after measuring circuit must fail");
    match err {
        CompileError::Semantic(errors) => {
            assert!(errors
                .iter()
                .any(|e| *e.get_kind() == SemanticErrorKind::UseAfterMeasure));
        }
        other => panic!("Expected semantic error, got {:?}", other),
    }
}

/// Verifies peephole optimization cancels redundant gates and preserves exact statevector fidelity.
#[test]
fn test_optimizer_reduces_redundant_gates_and_verifies_equivalence() {
    let source = r#"
        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        h(a);
        x(b);
        h(a);
        rz(b, pi / 4);
        rz(b, -pi / 4);
        cx(a, b);
        cx(a, b);
        s(a);
        s(a);
        let m: Measurement = measure(a, b);
    "#;
    let (compiled, fidelity) = compile_and_verify("opt_test", source).expect("verify failed");
    assert!((fidelity - 1.0).abs() < 1e-12);
    let opt = compiled.get_optimization_report();
    assert!(
        opt.get_gates_after() < opt.get_gates_before(),
        "Expected optimizer to remove redundant gates ({} -> {})",
        opt.get_gates_before(),
        opt.get_gates_after()
    );
    // Remaining gates should be just X(b) and Z(a) (from S*S -> Z).
    assert_eq!(opt.get_gates_after(), 2);
}

/// Verifies discrete-time Grover-coined quantum walk on K_4 hits exact analytical P(marked) = 25/36.
#[test]
fn test_discrete_quantum_walk_on_complete_graph_k4() {
    let source = r#"
        let g: Graph = Graph.complete(4);
        let walk: WalkResult = g.quantumWalk(marked: [3], steps: 2);
    "#;
    let (_, report) = compile_and_run("dtqw_k4", source, 2048, DEFAULT_SEED).expect("walk failed");
    let outcome = &report.get_outcomes()[0];
    let expected = 25.0 / 36.0;
    let actual = outcome.get_marked_success_probability().unwrap();
    assert!(
        (actual - expected).abs() < 1e-10,
        "Expected P(3) = 25/36 = {:.6}, got {:.6}",
        expected,
        actual
    );
    assert_eq!(outcome.get_most_likely_state(), 3);
    assert!((report.get_norm_squared() - 1.0).abs() < 1e-10);
}

/// Verifies Childs-Goldstone continuous-time quantum walk on K_4 reaches exact unit fidelity at t = pi.
#[test]
fn test_continuous_quantum_walk_childs_goldstone_k4() {
    let source = r#"
        let g: Graph = Graph.complete(4);
        let walk: WalkResult = g.continuousQuantumWalk(marked: [2], time: pi);
    "#;
    let (_, report) = compile_and_run("ctqw_k4", source, 1024, DEFAULT_SEED).expect("ctqw failed");
    let outcome = &report.get_outcomes()[0];
    let actual = outcome.get_marked_success_probability().unwrap();
    assert!(
        (actual - 1.0).abs() < 1e-10,
        "Childs-Goldstone CTQW on K_4 at t=pi must hit P=1.0, got {:.12}",
        actual
    );
    assert_eq!(outcome.get_most_likely_state(), 2);
}

/// Verifies custom graph topology (`Graph.fromEdges`) and hypercube walk compile and conserve norm.
#[test]
fn test_custom_edge_graph_and_hypercube_walks() {
    let source = r#"
        let custom: Graph = Graph.fromEdges(4, [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]);
        let w1: WalkResult = custom.quantumWalk(marked: [2], steps: 2);
        let cube: Graph = Graph.hypercube(2);
        let w2: WalkResult = cube.continuousQuantumWalk(marked: [1], time: 1.5);
    "#;
    let (_, report) = compile_and_run("custom_graphs", source, 512, DEFAULT_SEED)
        .expect("custom graph walks failed");
    assert_eq!(report.get_outcomes().len(), 2);
    assert!((report.get_norm_squared() - 1.0).abs() < 1e-10);
}

/// Verifies Grover's search on 4, 8, and 16 items matches exact theoretical amplification.
#[test]
fn test_grover_search_exact_amplification_2_3_4_qubits() {
    // 2 qubits (N=4, M=1): 1 iteration gives exact P = 1.0
    let src4 = r#"
        let items = [0, 1, 2, 3];
        let found = items.quantumSearch(marked: [2]);
    "#;
    let (_, rep4) = compile_and_run("grover4", src4, 512, DEFAULT_SEED).expect("grover4 failed");
    let p4 = rep4.get_outcomes()[0].get_marked_success_probability().unwrap();
    assert!((p4 - 1.0).abs() < 1e-12, "N=4 Grover P must be 1.0, got {}", p4);

    // 3 qubits (N=8, M=1): 2 iterations gives exact P = 121/128 = 0.9453125
    let src8 = r#"
        let items = [0, 1, 2, 3, 4, 5, 6, 7];
        let found = items.quantumSearch(marked: [5]);
    "#;
    let (_, fidelity8) = compile_and_verify("grover8", src8).expect("grover8 verify failed");
    assert!((fidelity8 - 1.0).abs() < 1e-10);
    let (_, rep8) = compile_and_run("grover8", src8, 512, DEFAULT_SEED).expect("grover8 failed");
    let p8 = rep8.get_outcomes()[0].get_marked_success_probability().unwrap();
    assert!(
        (p8 - 121.0 / 128.0).abs() < 1e-10,
        "N=8 Grover P must be 121/128, got {}",
        p8
    );

    // 4 qubits (N=16, M=1): tests recursive Barenco 4-qubit MCZ -> P ~= 0.9613189697
    let src16 = r#"
        let items = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
        let found = items.quantumSearch(marked: [11]);
    "#;
    let (_, rep16) = compile_and_run("grover16", src16, 512, DEFAULT_SEED).expect("grover16 failed");
    let p16 = rep16.get_outcomes()[0].get_marked_success_probability().unwrap();
    assert!(p16 > 0.96, "N=16 Grover P must exceed 0.96, got {}", p16);
    assert_eq!(rep16.get_outcomes()[0].get_most_likely_state(), 11);
}

/// Verifies QFT followed by Inverse QFT recovers basis state |5> with probability 1.0.
#[test]
fn test_qft_inverse_qft_roundtrip() {
    let source = r#"
        let reg: QRegister = QRegister(3);
        reg.x(0);
        reg.x(2);
        reg.qft();
        reg.inverseQft();
        let recovered: Measurement = reg.measureAll();
    "#;
    let (_, fidelity) = compile_and_verify("qft_rt", source).expect("qft verify failed");
    assert!((fidelity - 1.0).abs() < 1e-10);
    let (_, report) = compile_and_run("qft_rt", source, 256, DEFAULT_SEED).expect("qft run failed");
    let outcome = &report.get_outcomes()[0];
    assert_eq!(outcome.get_most_likely_state(), 5);
    assert!((outcome.get_most_likely_probability() - 1.0).abs() < 1e-12);
}

/// Verifies Quantum Phase Estimation recovers exact dyadic eigenphases 0.25 and 0.375.
#[test]
fn test_quantum_phase_estimation_exact_eigenphases() {
    for &(phase, expected_int) in &[(0.25f64, 4usize), (0.375f64, 6usize)] {
        let source = format!(
            "let reg: QRegister = QRegister(4);\nlet est: PhaseResult = reg.qpe(phase: {});\n",
            phase
        );
        let (_, fidelity) = compile_and_verify("qpe", &source).expect("qpe verify failed");
        assert!((fidelity - 1.0).abs() < 1e-10);
        let (_, report) = compile_and_run("qpe", &source, 256, DEFAULT_SEED).expect("qpe run failed");
        let outcome = &report.get_outcomes()[0];
        assert_eq!(outcome.get_most_likely_state(), expected_int);
        assert!((outcome.get_most_likely_probability() - 1.0).abs() < 1e-12);
        assert!((outcome.get_estimated_phase().unwrap() - phase).abs() < 1e-12);
    }
}

/// Verifies bounded `for i in 0..n` loop unrolling prepares an exact 3-qubit GHZ state.
#[test]
fn test_for_loop_unrolling_ghz_state() {
    let source = r#"
        let reg: QRegister = QRegister(3);
        reg.h(0);
        for i in 0..2 {
            reg.cx(i, i + 1);
        }
        let ghz: Measurement = reg.measureAll();
    "#;
    let (_, report) = compile_and_run("ghz", source, 1000, DEFAULT_SEED).expect("ghz run failed");
    let probs = report.get_outcomes()[0].get_probabilities();
    assert!((probs[0] - 0.5).abs() < 1e-12);
    assert!((probs[7] - 0.5).abs() < 1e-12);
}

/// Verifies OpenQASM 3.0 and TypeScript bindings code generation headers and structure.
#[test]
fn test_openqasm3_and_typescript_codegen() {
    let source = r#"
        let items = [0, 1, 2, 3];
        let found = items.quantumSearch(marked: [3]);
    "#;
    let compiled = compile_source("grover_demo", source).expect("compile failed");
    let qasm = compiled.get_openqasm3();
    assert!(qasm.starts_with("OPENQASM 3.0;\ninclude \"stdgates.inc\";"));
    assert!(qasm.contains("qubit[2] q;"));
    assert!(qasm.contains("cz q[0], q[1];"));
    assert!(qasm.contains("c_found[0] = measure q[0];"));

    let ts = compiled.get_typescript();
    assert!(ts.contains("export const CIRCUIT_SPEC ="));
    assert!(ts.contains("export function runGroverDemo("));
    assert!(ts.contains("readonly found: SearchOutcome;"));
}

/// Verifies C/Java/TS-style `for` loops, `QRegister.size()`, `Qubit[]` register packing,
/// dot-operator gates directly on `Qubit`, strict `if (...)` parentheses, and loop guardrails.
#[test]
fn test_c_style_loops_qubit_dot_gates_and_register_size() {
    let source = r#"
        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        let q2: Qubit = Qubit();
        let q3: Qubit = Qubit();
        let qubits: Qubit[] = [q0, q1, q2, q3];

        for (let i = 0; i < qubits.size(); i++) {
            if (i % 2 == 0) {
                qubits[i].h();
            }
        }

        for (int i = 0; i < qubits.size() - 1; i++) {
            qubits[i].cx(qubits[i + 1]);
        }

        // Also test countdown, compound assignment, and unparenthesized C-style for
        let aux: QRegister = QRegister(4);
        for int j = aux.length() - 1; j >= 0; j -= 2 {
            aux[j].x();
        }
        aux[0].s();
        aux[0].sdg();
        aux[1].t();
        aux[1].tdg();
        aux[1].cphase(aux[2], 0.5);
        aux[1].cphase(aux[2], -0.5);

        let chain: Measurement = qubits.measureAll();
        let aux_out: Measurement = aux.measureAll();
    "#;

    let (compiled, fidelity) =
        compile_and_verify("c_style_chain", source).expect("should compile and verify");
    assert!((fidelity - 1.0).abs() < 1e-10);

    let (_, report) = compile_and_run("c_style_chain", source, 512, DEFAULT_SEED)
        .expect("should simulate");
    // On `qubits`: H(0), H(2) -> 4 equal states {0000, 0001, 0100, 0101};
    // CX(0,1), CX(1,2), CX(2,3) maps 0000->0000, 0001->1111, 0100->1100, 0101->0011 (each p=0.25).
    let chain_probs = report.get_outcomes()[0].get_probabilities();
    assert!((chain_probs[0b0000] - 0.25).abs() < 1e-8);
    assert!((chain_probs[0b0011] - 0.25).abs() < 1e-8);
    assert!((chain_probs[0b1100] - 0.25).abs() < 1e-8);
    assert!((chain_probs[0b1111] - 0.25).abs() < 1e-8);

    // On `aux`: j = 3 and j = 1 flipped -> binary 1010 = 10 with probability 1.0.
    let aux_out = &report.get_outcomes()[1];
    assert_eq!(aux_out.get_most_likely_state(), 0b1010);
    assert!((aux_out.get_most_likely_probability() - 1.0).abs() < 1e-8);

    // Verify S*Sdg, T*Tdg, and CPhase(+0.5)*CPhase(-0.5) all optimized away cleanly.
    assert!(
        compiled.get_optimization_report().get_gates_after()
            < compiled.get_optimization_report().get_gates_before()
    );

    // Strict `if (...)` parentheses requirement must reject bare `if i == 0 { }`.
    let missing_if_parens = "let i = 0; if i == 0 { }";
    assert!(matches!(
        compile_source("bad_if", missing_if_parens),
        Err(CompileError::Parse(_))
    ));

    // Non-terminating C-style loop must fail cleanly with LowerError instead of hanging.
    let infinite_loop = "for (let i = 0; i >= 0; i++) { }";
    assert!(matches!(
        compile_source("inf_loop", infinite_loop),
        Err(CompileError::Lower(_))
    ));
}
