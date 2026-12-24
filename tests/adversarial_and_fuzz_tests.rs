//! Adversarial, branch/condition coverage, fuzz, property-based, and regression tests.
//!
//! Directly implements CSCI 2340 (Lectures 17–18) and Brown testing principles:
//! - Loop iteration coverage (0, 1, multiple, reversed, nested) and full `&&`/`||` condition coverage.
//! - Adversarial invalid inputs ("try to break it") across syntax, types, lowering, QIT, and caps.
//! - Deterministic seeded fuzz testing ("cat on the keyboard") proving zero panics.
//! - Property-based random circuit testing (100 random unitary & noisy circuits).
//! - Mutation-sensitive phase-transition boundary tests and historical bug regression tests.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::crypto::bb84::devetak_winter_bb84_rate;
use q_lang::qecc::stabilizer::{CodeFamily, StabilizerCode};
use q_lang::qit::channel::{Povm, QuantumChannel};
use q_lang::qit::state::DensityMatrix;
use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::sampler::{Sampler, DEFAULT_SEED};
use q_lang::syntax::parser::parse_source;
use q_lang::wasm::{decode_framed_args, dispatch_framed_bytes};
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source, CompileError};

/// Tolerance for numerical assertions.
const EPS: f64 = 1e-8;

/// Tests loop iteration counts (0, 1, multiple, reversed, nested) and full `&&`/`||`/`if`/`else`
/// branch and condition coverage (CSCI 2340 L17 slides 19–20; Notes on testing p. 2–3).
#[test]
fn test_branch_condition_and_loop_iteration_coverage() {
    let source = r#"
        let q: QRegister = QRegister(6);

        // 0 iterations (equal bounds and reversed bounds): q[0] stays |0>
        for i in 3..3 {
            q.x(0);
        }
        for i in 5..2 {
            q.x(0);
        }

        // 1 iteration: q[1] flips once -> |1>
        for i in 0..1 {
            q.x(1);
        }

        // 3 iterations (multiple): q[2] flips 3 times -> |1>
        for i in 0..3 {
            q.x(2);
        }

        // Full truth-table condition coverage for && and || plus if/else branches
        let and_ff: Bool = false && false;
        let and_ft: Bool = false && true;
        let and_tf: Bool = true && false;
        let and_tt: Bool = true && true;
        let or_ff: Bool = false || false;
        let or_ft: Bool = false || true;
        let or_tf: Bool = true || false;
        let or_tt: Bool = true || true;

        if (!and_ff && !and_ft && !and_tf && and_tt) {
            q.x(3);
        } else {
            q.x(0);
        }

        if (or_ff) {
            q.x(0);
        } else {
            if (or_ft && or_tf && or_tt) {
                q.x(4);
            }
        }

        // String equality/inequality regression (CompileValue::String == / !=)
        let mode: String = "phase";
        if (mode == "phase" && mode != "bit") {
            q.x(5);
        }

        let bits: Measurement = q.measureAll();
    "#;

    let (_, report) = compile_and_run("branch_loop_cov", source, 256, DEFAULT_SEED)
        .expect("branch & loop coverage program should execute");
    // Expected state: q[0]=0, q[1]=1, q[2]=1, q[3]=1, q[4]=1, q[5]=1 -> binary 111110 = 62
    let out = &report.get_outcomes()[0];
    assert_eq!(out.get_most_likely_state(), 0b111110);
    assert!((out.get_most_likely_probability() - 1.0).abs() < EPS);
}

/// Tests adversarial semantic errors ("invalid inputs are rejected" across every checker category).
#[test]
fn test_adversarial_semantic_errors_rejected_cleanly() {
    let invalid_cases: Vec<(&str, SemanticErrorKind)> = vec![
        ("return 1;", SemanticErrorKind::InvalidArguments),
        ("circuit f() {} circuit f() {}", SemanticErrorKind::DuplicateDefinition),
        ("circuit f(a: Int, a: Int) {}", SemanticErrorKind::DuplicateDefinition),
        ("circuit f(a: Int): Int { return true; }", SemanticErrorKind::TypeMismatch),
        ("circuit f(a: Int) {} f();", SemanticErrorKind::InvalidArguments),
        ("let x: Int = true;", SemanticErrorKind::TypeMismatch),
        ("let x = -true;", SemanticErrorKind::TypeMismatch),
        ("let x = !42;", SemanticErrorKind::TypeMismatch),
        ("let x = 1 + true;", SemanticErrorKind::TypeMismatch),
        ("let x = true < false;", SemanticErrorKind::TypeMismatch),
        ("let x = 1 && 2;", SemanticErrorKind::TypeMismatch),
        ("let x = 1 == true;", SemanticErrorKind::TypeMismatch),
        ("if (123) {}", SemanticErrorKind::TypeMismatch),
        ("for i in 0..3.5 {}", SemanticErrorKind::TypeMismatch),
        ("let q: Qubit = Qubit(); let a = [q, q];", SemanticErrorKind::NoCloningViolation),
        ("let q: Qubit = Qubit(); let a: Qubit[] = [q]; q.h();", SemanticErrorKind::NoCloningViolation),
        ("let q: Qubit = Qubit(); q.cx(q);", SemanticErrorKind::NoCloningViolation),
        ("let r: QRegister = QRegister(2); r[0].cx(r[0]);", SemanticErrorKind::NoCloningViolation),
        ("let a = [1, \"hi\"];", SemanticErrorKind::TypeMismatch),
        ("let x = unknown_var;", SemanticErrorKind::UndefinedSymbol),
        ("unknown_fn(1);", SemanticErrorKind::UndefinedSymbol),
        ("let x = 5; x.nonexistent();", SemanticErrorKind::UnknownMethod),
        ("let g: Graph = Graph.complete(4); g.quantumWalk(bogus: 1);", SemanticErrorKind::InvalidArguments),
        ("let g: Graph = Graph.complete(4); g.quantumWalk(marked: [1]);", SemanticErrorKind::InvalidArguments),
        ("let g: Graph = Graph.complete(4); g.quantumWalk(marked: [1], marked: [2], steps: 1);", SemanticErrorKind::InvalidArguments),
        ("let r: QRegister = QRegister(2); let x = r[true];", SemanticErrorKind::TypeMismatch),
        ("let x = 5; let y = x[0];", SemanticErrorKind::TypeMismatch),
        ("let q: Qubit = Qubit(); measure();", SemanticErrorKind::InvalidArguments),
        ("measure(42);", SemanticErrorKind::TypeMismatch),
    ];

    for (code, expected_kind) in invalid_cases {
        match check_source(code) {
            Err(CompileError::Semantic(errs)) => {
                assert!(
                    errs.iter().any(|e| *e.get_kind() == expected_kind),
                    "Code `{}` expected {:?}, got {:?}",
                    code,
                    expected_kind,
                    errs
                );
            }
            other => panic!("Code `{}` expected SemanticError({:?}), got {:?}", code, expected_kind, other),
        }
    }
}

/// Tests adversarial lowering and open-system domain rejections without panicking.
#[test]
fn test_adversarial_lowering_and_open_system_rejections() {
    let invalid_lower_programs = [
        "let x = 1 / 0;",
        "let x = 1 % 0;",
        "let x = 1.0 / 0.0;",
        "let r: QRegister = QRegister(0);",
        "let r: QRegister = QRegister(-2);",
        "let r: QRegister = QRegister(2); h(r[5]);",
        "let a: Array<Int> = [1, 2]; let x = a[9];",
        "let c: Channel = Channel.depolarizing(-0.01);",
        "let c: Channel = Channel.depolarizing(1.01);",
        "let c: Channel = Channel.amplitudeDamping(1.5);",
        "let c: Channel = Channel.phaseDamping(-0.2);",
        "let c: Channel = Channel.bitFlip(2.0);",
        "let c: Channel = Channel.phaseFlip(-0.5);",
        "let d: DensityMatrix = DensityMatrix.werner(-0.1);",
        "let d: DensityMatrix = DensityMatrix.werner(1.2);",
        "let d: DensityMatrix = DensityMatrix.basis(2, 3);",
        "let d: DensityMatrix = DensityMatrix.mix([0.3, 0.3], [DensityMatrix.plus(), DensityMatrix.minus()]);",
        "let d: DensityMatrix = DensityMatrix.mix([-0.2, 1.2], [DensityMatrix.plus(), DensityMatrix.minus()]);",
        "let d: DensityMatrix = DensityMatrix.fromMatrix([[1.0, 0.0], [0.0, 1.0]]);", // trace 2 != 1
        "let d: DensityMatrix = DensityMatrix.fromMatrix([[2.0, 0.0], [0.0, -1.0]]);", // not PSD
        "let d: DensityMatrix = DensityMatrix.fromMatrix([[0.5, 1.0], [0.0, 0.5]]);", // not Hermitian
        "let d: DensityMatrix = DensityMatrix.fromMatrix([[1.0, 0.0], [0.0]]);", // ragged
        "let d: DensityMatrix = DensityMatrix.maximallyMixed(3); let r: QRegister = d.toRegister();", // non-power-of-two
        "let d: DensityMatrix = DensityMatrix.bellPhiPlus(); let q: Qubit = d.toQubit();", // 4x4 into 1 qubit
        "let p: POVM = POVM.fromEffects([[[0.5, 0.0], [0.0, 0.5]]]);", // doesn't sum to I
        "let p: POVM = POVM.usdZeroVsPlus(); let s: DensityMatrix = p.postState(DensityMatrix.basis(2, 0), 1);", // 0-prob outcome
        "let c: Channel = Channel.depolarizing(0.1); let q0: Qubit = Qubit(); let q1: Qubit = Qubit(); c.apply(q0, q1);", // dim mismatch
        "let p: POVM = POVM.computational(4); let q: Qubit = Qubit(); let m: Measurement = q.measurePovm(p);", // dim mismatch
    ];

    for code in invalid_lower_programs {
        let res = compile_source("adversarial", code);
        assert!(
            matches!(res, Err(CompileError::Lower(_))),
            "Expected LowerError for `{}`, got {:?}",
            code,
            res
        );
    }

    // Simulator safety caps must fail gracefully with SimulationError instead of OOM panicking.
    let too_many_pure = "let r: QRegister = QRegister(23); let m: Measurement = r.measureAll();";
    assert!(matches!(
        compile_and_run("cap_pure", too_many_pure, 16, DEFAULT_SEED),
        Err(CompileError::Simulation(_))
    ));

    let too_many_noisy = "let r: QRegister = QRegister(11); r.applyChannel(Channel.depolarizing(0.1), 0); let m: Measurement = r.measureAll();";
    assert!(matches!(
        compile_and_run("cap_noisy", too_many_noisy, 16, DEFAULT_SEED),
        Err(CompileError::Simulation(_))
    ));
}

/// Seeded fuzz test ("cat on the keyboard", CSCI 2340 L18 slide 11):
/// feeds 500 random/mutated `.ql` strings through the full compiler pipeline and
/// 300 random binary frames through the WASM decoder/dispatcher, asserting ZERO panics.
#[test]
fn test_seeded_fuzz_compiler_and_wasm_wire_never_panic() {
    let mut rng = Sampler::from_seed(0xF022_C0DE_2026_1224);
    let fragments = [
        "let ", "circuit ", "for ", "in ", "if ", "else ", "return ", "true", "false",
        "Qubit()", "QRegister(", "Graph.", "DensityMatrix.", "Channel.", "POVM.",
        "(", ")", "{", "}", "[", "]", ";", ":", ",", ".", "..", "+", "-", "*", "/", "%",
        "==", "!=", "<=", ">=", "&&", "||", "!", "\"str\"", "\"\\n\"", "/* c */", "// c\n",
        "0", "1", "3.14", "-1", "q", "r", "x", "h(", "cx(", "measure(", "apply(",
        "π", "|ψ⟩", "@", "#", "\\", "\"",
    ];

    // 1. Random token-soup programs
    for _ in 0..350 {
        let count = ((rng.next_unit_f64() * 24.0) as usize) + 1;
        let mut src = String::new();
        for _ in 0..count {
            let idx = (rng.next_unit_f64() * (fragments.len() as f64)) as usize;
            src.push_str(fragments[idx.min(fragments.len() - 1)]);
        }
        let _ = parse_source(&src);
        let _ = check_source(&src);
        let _ = compile_source("fuzz", &src);
    }

    // 2. Random mutations & truncations of a rich valid program
    let seed_prog = "let depol: Channel = Channel.depolarizing(0.1); let q0: Qubit = Qubit(); let q1: Qubit = Qubit(); h(q0); cx(q0, q1); depol.apply(q0); let m: Measurement = measure(q0, q1);";
    let seed_bytes = seed_prog.as_bytes();
    for _ in 0..150 {
        let mut mutated = seed_bytes.to_vec();
        let cut = (rng.next_unit_f64() * (mutated.len() as f64)) as usize;
        if rng.next_unit_f64() < 0.5 {
            mutated.truncate(cut);
        } else if !mutated.is_empty() {
            let pos = cut.min(mutated.len() - 1);
            mutated[pos] = ((rng.next_unit_f64() * 95.0) as u8) + 32;
        }
        if let Ok(text) = String::from_utf8(mutated) {
            let _ = compile_source("mut_fuzz", &text);
        }
    }

    // 3. Random binary frames into WASM wire decoder & dispatcher
    for _ in 0..300 {
        let len = (rng.next_unit_f64() * 64.0) as usize;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            buf.push((rng.next_unit_f64() * 256.0) as u8);
        }
        let _ = decode_framed_args(&buf);
        let _ = dispatch_framed_bytes(&buf);
    }
}

/// Property-based random circuit verifier: generates 80 random 2–4 qubit unitary and noisy `.ql`
/// programs and checks universal physical & compiler invariants on every single one.
#[test]
fn test_property_based_random_circuits_preserve_invariants() {
    let mut rng = Sampler::from_seed(0xA1B2_C3D4_E5F6_0001);
    let single_gates = ["h", "x", "y", "z", "s", "t"];
    let rot_gates = ["rx", "ry", "rz", "phase"];

    for trial in 0..80 {
        let num_qubits = 2 + (trial % 3); // 2, 3, or 4 qubits
        let noisy = trial % 3 == 0;
        let mut code = format!("let r: QRegister = QRegister({});\n", num_qubits);
        if noisy {
            code.push_str("let depol: Channel = Channel.depolarizing(0.12);\n");
            code.push_str("let damp: Channel = Channel.amplitudeDamping(0.15);\n");
        }

        let num_ops = 8 + (trial % 10);
        for _ in 0..num_ops {
            let pick = (rng.next_unit_f64() * 5.0) as usize;
            let q0 = (rng.next_unit_f64() * (num_qubits as f64)) as usize % num_qubits;
            match pick {
                0 => {
                    let g = single_gates[(rng.next_unit_f64() * (single_gates.len() as f64)) as usize
                        % single_gates.len()];
                    code.push_str(&format!("r.{}({});\n", g, q0));
                    // Occasionally inject a redundant inverse pair to stress the optimizer!
                    if rng.next_unit_f64() < 0.25 && matches!(g, "h" | "x" | "y" | "z") {
                        code.push_str(&format!("r.{}({});\n", g, q0));
                    }
                }
                1 => {
                    let g = rot_gates[(rng.next_unit_f64() * (rot_gates.len() as f64)) as usize
                        % rot_gates.len()];
                    let theta = (rng.next_unit_f64() * 6.283185) - 3.141592;
                    code.push_str(&format!("r.{}({}, {:.6});\n", g, q0, theta));
                }
                2 | 3 => {
                    let q1 = (q0 + 1 + ((rng.next_unit_f64() * ((num_qubits - 1) as f64)) as usize))
                        % num_qubits;
                    let two_q = if rng.next_unit_f64() < 0.5 { "cx" } else { "cz" };
                    code.push_str(&format!("r.{}({}, {});\n", two_q, q0, q1));
                }
                _ => {
                    if noisy {
                        let ch = if rng.next_unit_f64() < 0.5 { "depol" } else { "damp" };
                        code.push_str(&format!("r.applyChannel({}, {});\n", ch, q0));
                    } else {
                        code.push_str(&format!("r.h({});\n", q0));
                    }
                }
            }
        }
        code.push_str("let out: Measurement = r.measureAll();\n");

        let (compiled, fidelity) = compile_and_verify("prop_circuit", &code)
            .unwrap_or_else(|e| panic!("Trial {} failed verify: {}\n{}", trial, e, code));
        assert!(
            (fidelity - 1.0).abs() < 1e-7,
            "Trial {} fidelity {} deviated from 1.0",
            trial,
            fidelity
        );
        assert!(compiled.get_openqasm3().starts_with("OPENQASM 3.0;"));

        let (_, report) = compile_and_run("prop_circuit", &code, 64, DEFAULT_SEED + trial as u64)
            .expect("random circuit should run");
        assert!((report.get_norm_squared() - 1.0).abs() < 1e-7);
        let dim = (1usize << num_qubits) as f64;
        assert!(report.get_purity() >= (1.0 / dim) - 1e-7);
        assert!(report.get_purity() <= 1.0 + 1e-7);
        let probs = report.get_outcomes()[0].get_probabilities();
        let sum_p: f64 = probs.iter().sum();
        assert!((sum_p - 1.0).abs() < 1e-7);
        assert!(probs.iter().all(|&p| p >= -1e-12));
    }
}

/// Mutation-sensitive phase-transition thresholds and historical bug regression tests
/// (CSCI 2340 L18 slides 3 & 12; Notes on testing p. 3).
#[test]
fn test_threshold_boundaries_and_historical_regressions() {
    // 1. Werner state separability boundary p = 1/3 (tightly bracketed)
    assert!(DensityMatrix::werner(0.33).expect("W(0.33)").is_ppt(2, 2).expect("ppt"));
    assert!(!DensityMatrix::werner(0.34).expect("W(0.34)").is_ppt(2, 2).expect("ppt"));

    // 2. Depolarizing channel entanglement-breaking boundary p = 0.5 (tightly bracketed)
    assert!(!QuantumChannel::depolarizing(0.49)
        .expect("D(0.49)")
        .is_entanglement_breaking()
        .expect("eb"));
    assert!(QuantumChannel::depolarizing(0.51)
        .expect("D(0.51)")
        .is_entanglement_breaking()
        .expect("eb"));

    // 3. Shor-Preskill BB84 threshold Q* ~= 0.110028 (tightly bracketed)
    assert!(devetak_winter_bb84_rate(0.109) > 0.0);
    assert_eq!(devetak_winter_bb84_rate(0.111), 0.0);

    // 4. Regression: Povm::usd_zero_vs_plus() must satisfy PSD on all 3 effects (alpha = 2 - sqrt(2))
    let usd = Povm::usd_zero_vs_plus().expect("USD POVM must be valid PSD");
    for eff in usd.get_effects() {
        let min_ev = *eff.hermitian_eigen().expect("eig").get_eigenvalues().last().unwrap();
        assert!(min_ev >= -1e-9, "USD effect had negative eigenvalue {}", min_ev);
    }

    // 5. Regression: PhaseFlip3 and Shor9 logical |0_L> / |1_L> codewords must be orthogonal unit vectors
    for fam in [CodeFamily::PhaseFlip3, CodeFamily::Shor9] {
        let code = StabilizerCode::new(fam);
        let z0 = code.encode(q_lang::simulator::complex::Complex::ONE, q_lang::simulator::complex::Complex::ZERO);
        let z1 = code.encode(q_lang::simulator::complex::Complex::ZERO, q_lang::simulator::complex::Complex::ONE);
        let overlap: q_lang::simulator::complex::Complex = z0
            .iter()
            .zip(z1.iter())
            .map(|(a, b)| a.conj() * *b)
            .fold(q_lang::simulator::complex::Complex::ZERO, |acc, x| acc + x);
        assert!(overlap.norm_sq() < 1e-10, "{:?} logical basis states not orthogonal", fam);
    }

    // 6. Regression: integer 3D Kraus literal promotes cleanly to Array<Array<Array<Float>>>
    let int_kraus = r#"
        let x_chan: Channel = Channel.fromKraus([[[0, 1], [1, 0]]]);
        let q: Qubit = Qubit();
        x_chan.apply(q);
        let out: Measurement = q.measure();
    "#;
    let (_, rep) = compile_and_run("int_kraus_reg", int_kraus, 128, DEFAULT_SEED)
        .expect("integer matrix literal should promote to float matrix");
    assert_eq!(rep.get_outcomes()[0].get_most_likely_state(), 1);
    assert!((rep.get_outcomes()[0].get_most_likely_probability() - 1.0).abs() < EPS);
}
