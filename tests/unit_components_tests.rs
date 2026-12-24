//! Component-level unit, boundary, and two-implementation differential oracle tests.
//!
//! Follows CSCI 2340 (Lectures 17–18) and Brown testing standards:
//! - Unit tests exercising individual modules (`Lexer`, `Parser`, `Graph`, `Complex`,
//!   `Matrix`, `Sampler`, `optimize_circuit`, `Statevector`, `DensityState`) in isolation.
//! - Boundary and negative tests across every domain constraint.
//! - Two-implementation differential oracle verifying `DensityState` against
//!   `Statevector` ($|\psi\rangle\langle\psi|$) across every single IR `Gate` variant.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::ir::circuit::{Amplitude, Circuit, Gate, QubitId};
use q_lang::ir::graph::Graph;
use q_lang::optimize::passes::optimize_circuit;
use q_lang::qit::matrix::Matrix;
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::density::DensityState;
use q_lang::simulator::sampler::Sampler;
use q_lang::simulator::statevector::Statevector;
use q_lang::syntax::ast::{BinaryOp, Expr, Statement, UnaryOp};
use q_lang::syntax::lexer::Lexer;
use q_lang::syntax::parser::parse_source;
use q_lang::syntax::token::TokenKind;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Tolerance for numerical unit and differential oracle comparisons.
const EPS: f64 = 1e-10;

/// Tests every `Lexer` token category, comments, escapes, UTF-8 strings, `0..4` range disambiguation,
/// and all lexical error branches (unterminated block comment, unterminated string, bad escape, illegal char).
#[test]
fn test_unit_lexer_tokens_utf8_and_error_branches() {
    let src = r#"
        // line comment
        /* block
           comment */
        let x: Int = 0..4;
        let y: Float = 3.14;
        let s: String = "a\nb\t\"\\|ψ⟩";
        let b: Bool = !false && true || (1 <= 2) && (3 >= 3) && (4 != 5) && (6 == 6);
        let m: Int = (10 + 2 - 3 * 4 / 2) % 3;
    "#;
    let tokens = Lexer::new(src).tokenize().expect("valid source should lex");
    assert!(matches!(tokens.last().unwrap().get_kind(), TokenKind::Eof));
    assert!(tokens.iter().any(|t| *t.get_kind() == TokenKind::DotDot));
    assert!(tokens
        .iter()
        .any(|t| *t.get_kind() == TokenKind::StringLiteral("a\nb\t\"\\|ψ⟩".to_string())));
    assert!(tokens
        .iter()
        .any(|t| *t.get_kind() == TokenKind::FloatLiteral(3.14)));

    // Negative lexical branches
    assert!(Lexer::new("/* never closed").tokenize().is_err());
    assert!(Lexer::new("\"unterminated").tokenize().is_err());
    assert!(Lexer::new("\"line\nbreak\"").tokenize().is_err());
    assert!(Lexer::new("\"bad\\qescape\"").tokenize().is_err());
    assert!(Lexer::new("\"trailing\\").tokenize().is_err());
    assert!(Lexer::new("let x = @;").tokenize().is_err());
    assert!(Lexer::new("let x = a & b;").tokenize().is_err());
    assert!(Lexer::new("let x = a | b;").tokenize().is_err());
    assert!(Lexer::new("999999999999999999999999999999").tokenize().is_err());
}

/// Tests `Parser` operator precedence, associativity, unary chaining, named arguments, and syntax errors.
#[test]
fn test_unit_parser_precedence_and_syntax_errors() {
    let prog = parse_source("let v = -1 + 2 * 3 == 5 && !false || true;").expect("parses");
    assert_eq!(prog.get_statements().len(), 1);
    let Statement::Let { value, .. } = &prog.get_statements()[0] else {
        panic!("expected Let statement");
    };
    // Lowest precedence must be `||` on the outside.
    assert!(matches!(
        value,
        Expr::Binary {
            op: BinaryOp::Or,
            ..
        }
    ));

    let unary_prog = parse_source("let u = -(-5);").expect("nested unary minus parses");
    let Statement::Let { value: u_val, .. } = &unary_prog.get_statements()[0] else {
        panic!("expected Let");
    };
    assert!(matches!(
        u_val,
        Expr::Unary {
            op: UnaryOp::Negate,
            ..
        }
    ));

    // Empty program and empty circuit body (base cases)
    let empty = parse_source("").expect("empty program parses");
    assert!(empty.get_circuits().is_empty());
    assert!(empty.get_statements().is_empty());
    let empty_circ = parse_source("circuit noop() {}").expect("empty circuit parses");
    assert_eq!(empty_circ.get_circuits().len(), 1);
    assert!(empty_circ.get_circuits()[0].get_body().is_empty());

    // Syntax error branches
    assert!(parse_source("let x = 1").is_err()); // missing semicolon
    assert!(parse_source("let x: UnknownType = 1;").is_err());
    assert!(parse_source("let x: Array<Int = [1];").is_err());
    assert!(parse_source("circuit f(a) {}").is_err()); // missing type annotation
    assert!(parse_source("if (true { }").is_err());
    assert!(parse_source("for i 0..3 { }").is_err()); // missing `in`
    assert!(parse_source("let x = (1 + 2;").is_err());
    assert!(parse_source("let x = [1, 2;").is_err());
}

/// Tests `Graph` constructors at valid boundaries, invalid boundaries, edge deduplication,
/// and Laplacian symmetry / zero row-sum invariants.
#[test]
fn test_unit_graph_boundaries_and_laplacian_invariants() {
    // Boundary rejections (off-by-one below minimum and above maximum)
    assert!(Graph::complete(0).is_err());
    assert!(Graph::complete(1).is_err());
    assert!(Graph::complete(2).is_ok());

    assert!(Graph::cycle(2).is_err());
    assert!(Graph::cycle(3).is_ok());

    assert!(Graph::hypercube(0).is_err());
    assert!(Graph::hypercube(11).is_err());
    assert!(Graph::hypercube(1).is_ok());

    assert!(Graph::brickwork(1, 5).is_err());
    assert!(Graph::brickwork(2, 4).is_err());
    assert!(Graph::brickwork(2, 5).is_ok());

    assert!(Graph::from_edges(0, &[]).is_err());
    assert!(Graph::from_edges(3, &[(0, 3)]).is_err()); // out-of-bounds vertex rejected

    // Self-loops are stripped per documented Graph::from_edges contract.
    let self_loop = Graph::from_edges(3, &[(0, 0)]).expect("self-loops ignored");
    assert_eq!(self_loop.get_num_edges(), 0);

    // Duplicate and reversed edges deduplicate cleanly; isolated vertices allowed.
    let g = Graph::from_edges(4, &[(2, 0), (0, 2), (1, 2)]).expect("valid edges");
    assert_eq!(g.get_num_vertices(), 4);
    assert_eq!(g.get_num_edges(), 2);
    assert_eq!(g.get_degree(3), 0); // isolated vertex

    // Laplacian L = D - A must be symmetric with every row summing to 0.
    let lap = g.build_laplacian();
    let n = g.get_num_vertices();
    for r in 0..n {
        let mut row_sum = 0.0;
        for c in 0..n {
            assert!((lap[r * n + c] - lap[c * n + r]).abs() < EPS);
            row_sum += lap[r * n + c];
        }
        assert!(row_sum.abs() < EPS);
    }
}

/// Tests `Complex` and `Matrix` arithmetic, error paths, Hermitian eigensolver, and partial trace boundaries.
#[test]
fn test_unit_complex_and_matrix_invariants_and_errors() {
    let a = Complex::new(3.0, 4.0);
    assert!((a.norm_sq() - 25.0).abs() < EPS);
    assert!((a.norm_sq().sqrt() - 5.0).abs() < EPS);
    assert_eq!(a.conj(), Complex::new(3.0, -4.0));

    // Shape mismatches must error cleanly without panicking.
    let m2x3 = Matrix::zeros(2, 3);
    let m3x2 = Matrix::zeros(3, 2);
    let m2x2 = Matrix::identity(2);
    assert!(m2x3.add(&m3x2).is_err());
    assert!(m2x3.sub(&m3x2).is_err());
    assert!(m2x3.mul(&m2x2).is_err());
    assert!(m2x3.trace().is_err());
    assert!(m2x3.hermitian_eigen().is_err());
    assert!(Matrix::from_entries(2, 2, vec![Complex::ONE; 3]).is_err());

    // Partial trace dimension mismatch errors cleanly.
    assert!(m2x2.partial_trace_a(2, 2).is_err());
    assert!(m2x2.partial_trace_b(2, 2).is_err());

    // Non-Hermitian matrix rejected by eigensolver; indefinite matrix rejected by psd_sqrt.
    let non_herm = Matrix::from_entries(
        2,
        2,
        vec![Complex::ONE, Complex::ONE, Complex::ZERO, Complex::ONE],
    )
    .expect("2x2");
    assert!(non_herm.hermitian_eigen().is_err());

    let pauli_z = Matrix::from_entries(
        2,
        2,
        vec![
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::new(-1.0, 0.0),
        ],
    )
    .expect("Z");
    assert!(pauli_z.psd_sqrt().is_err());
}

/// Tests `Sampler` determinism, zero-shot boundary, degenerate probability distributions, and distribution convergence.
#[test]
fn test_unit_sampler_determinism_and_boundaries() {
    let probs = [0.0, 0.25, 0.0, 0.75];
    let mut s1 = Sampler::from_seed(12345);
    let mut s2 = Sampler::from_seed(12345);
    let c1 = s1.sample_counts(&probs, 2000);
    let c2 = s2.sample_counts(&probs, 2000);
    assert_eq!(c1, c2);
    assert_eq!(c1.get(&0), None);
    assert_eq!(c1.get(&2), None);
    assert_eq!(c1.values().sum::<usize>(), 2000);
    let p3 = (*c1.get(&3).unwrap_or(&0) as f64) / 2000.0;
    assert!((p3 - 0.75).abs() < 0.04);

    // Boundary: 0 shots yields empty histogram.
    let empty_counts = s1.sample_counts(&probs, 0);
    assert!(empty_counts.is_empty());
}

/// Tests every algebraic cancellation, merging, Clifford folding, and zero-angle rule in `optimize_circuit`.
#[test]
fn test_unit_optimizer_covers_every_algebraic_rule() {
    let q0 = QubitId::new(0);
    let q1 = QubitId::new(1);
    let q2 = QubitId::new(2);

    // Every pair below cancels to identity except S*S->Z and T*T->S and Rz merge.
    let gates = vec![
        Gate::Rx(q0, 0.0),
        Gate::Ry(q0, 4.0 * PI),
        Gate::Rz(q0, -4.0 * PI),
        Gate::Phase(q0, 2.0 * PI),
        Gate::CPhase {
            control: q0,
            target: q1,
            angle: -2.0 * PI,
        },
        Gate::H(q0),
        Gate::H(q0),
        Gate::X(q0),
        Gate::X(q0),
        Gate::Y(q0),
        Gate::Y(q0),
        Gate::Z(q0),
        Gate::Z(q0),
        Gate::S(q0),
        Gate::Sdg(q0),
        Gate::T(q0),
        Gate::Tdg(q0),
        Gate::Cx {
            control: q0,
            target: q1,
        },
        Gate::Cx {
            control: q0,
            target: q1,
        },
        // Symmetric CZ(q0, q1) followed by CZ(q1, q0) must cancel.
        Gate::Cz {
            control: q0,
            target: q1,
        },
        Gate::Cz {
            control: q1,
            target: q0,
        },
        // Symmetric SWAP(q0, q1) followed by SWAP(q1, q0) must cancel.
        Gate::Swap(q0, q1),
        Gate::Swap(q1, q0),
        // Symmetric CPhase merging to 2*pi cancels.
        Gate::CPhase {
            control: q0,
            target: q1,
            angle: PI,
        },
        Gate::CPhase {
            control: q1,
            target: q0,
            angle: PI,
        },
        // Symmetric Toffoli with swapped controls cancels.
        Gate::Ccx {
            control_a: q0,
            control_b: q1,
            target: q2,
        },
        Gate::Ccx {
            control_a: q1,
            control_b: q0,
            target: q2,
        },
        // Clifford fold chain: T * T -> S, then S * S -> Z, then Z * Z -> I!
        Gate::T(q2),
        Gate::T(q2),
        Gate::S(q2),
        Gate::Z(q2),
        // Rotation merge: Rx(0.3) + Rx(0.4) -> Rx(0.7)
        Gate::Rx(q1, 0.3),
        Gate::Rx(q1, 0.4),
        // Rotation merge: Ry(0.5) + Ry(-0.5) -> cancel
        Gate::Ry(q0, 0.5),
        Gate::Ry(q0, -0.5),
        // Phase merge: Phase(0.2) + Phase(0.3) -> Phase(0.5)
        Gate::Phase(q2, 0.2),
        Gate::Phase(q2, 0.3),
    ];

    let circuit = Circuit::from_parts("all_opt_rules", 3, gates, Vec::new());
    let report = optimize_circuit(&circuit);
    assert_eq!(report.get_gates_after(), 2); // Only Rx(q1, 0.7) and Phase(q2, 0.5) remain!

    // Differential equivalence confirms exact global-phase-invariant unitary preservation.
    let fidelity =
        q_lang::simulator::statevector::verify_circuit_equivalence(&circuit, report.get_circuit(), EPS)
            .expect("optimizer must preserve exact state");
    assert!((fidelity - 1.0).abs() < EPS);
}

/// Two-implementation differential oracle (CSCI 2340 / Notes on testing p. 2):
/// verifies `DensityState` matches `DensityMatrix::from_statevector(Statevector)`
/// across EVERY SINGLE unitary IR `Gate` variant (`H`, `X`, `Y`, `Z`, `S`, `Sdg`, `T`,
/// `Tdg`, `Rx`, `Ry`, `Rz`, `Phase`, `Cx`, `Cz`, `CPhase`, `Swap`, `Ccx`, `StatePrep`,
/// and `UnitaryMatrix`).
#[test]
fn test_differential_oracle_density_state_matches_statevector_on_all_gates() {
    let q0 = QubitId::new(0);
    let q1 = QubitId::new(1);
    let q2 = QubitId::new(2);

    // 1-qubit StatePrep preparing cos(0.4)|0> + i*sin(0.4)|1> on q0
    let (s0, c0) = 0.4f64.sin_cos();
    let state_prep = Gate::StatePrep {
        label: "prep_q0".to_string(),
        qubits: vec![q0],
        amplitudes: vec![Amplitude::new(c0, 0.0), Amplitude::new(0.0, s0)],
    };

    // 2-qubit UnitaryMatrix (non-trivial complex unitary = diag(1, i, -1, e^{i*0.7}) * (H \otimes I))
    let p3 = Complex::from_phase(0.7);
    let h_amp = FRAC_1_SQRT_2;
    let u2_entries = vec![
        // row 0: |00> -> (|00> + |10>)/sqrt(2)  (little-endian: q0=bit0, q1=bit1)
        Amplitude::new(h_amp, 0.0),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(h_amp, 0.0),
        Amplitude::new(0.0, 0.0),
        // row 1: i * (|01> + |11>)/sqrt(2)
        Amplitude::new(0.0, 0.0),
        Amplitude::new(0.0, h_amp),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(0.0, h_amp),
        // row 2: -(|00> - |10>)/sqrt(2)
        Amplitude::new(-h_amp, 0.0),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(h_amp, 0.0),
        Amplitude::new(0.0, 0.0),
        // row 3: e^{i*0.7} * (|01> - |11>)/sqrt(2)
        Amplitude::new(0.0, 0.0),
        Amplitude::new(p3.get_re() * h_amp, p3.get_im() * h_amp),
        Amplitude::new(0.0, 0.0),
        Amplitude::new(-p3.get_re() * h_amp, -p3.get_im() * h_amp),
    ];
    let unitary_block = Gate::UnitaryMatrix {
        label: "u2_block".to_string(),
        qubits: vec![q1, q2],
        dimension: 4,
        entries: u2_entries,
    };

    let gates = vec![
        state_prep,
        Gate::H(q1),
        Gate::Ry(q2, 0.83),
        Gate::X(q0),
        Gate::Y(q1),
        Gate::Z(q2),
        Gate::S(q0),
        Gate::Sdg(q1),
        Gate::T(q2),
        Gate::Tdg(q0),
        Gate::Rx(q1, 1.17),
        Gate::Rz(q2, -0.64),
        Gate::Phase(q0, 0.91),
        Gate::Cx {
            control: q0,
            target: q2,
        },
        Gate::Cz {
            control: q1,
            target: q2,
        },
        Gate::CPhase {
            control: q2,
            target: q0,
            angle: 1.35,
        },
        Gate::Swap(q0, q1),
        Gate::Ccx {
            control_a: q0,
            control_b: q1,
            target: q2,
        },
        unitary_block,
    ];

    let circuit = Circuit::from_parts("all_gates_oracle", 3, gates, Vec::new());

    let sv = Statevector::simulate(&circuit).expect("statevector simulation");
    let expected_dm = DensityMatrix::from_statevector(&sv).expect("outer product |psi><psi|");
    let density_state = DensityState::simulate(&circuit).expect("density simulation");
    let actual_dm = density_state.to_density_matrix().expect("valid density matrix");

    assert!((density_state.get_trace() - 1.0).abs() < EPS);
    assert!((density_state.get_purity() - 1.0).abs() < EPS);
    assert!(
        expected_dm.get_matrix().approx_eq(actual_dm.get_matrix(), 1e-10),
        "DensityState diverged from |psi><psi| across elementary/composite gates"
    );

    // Also verify marginal probabilities agree across arbitrary qubit orderings.
    let order = [q2, q0];
    let sv_probs = sv.get_marginal_probabilities(&order);
    let dm_probs = density_state.get_marginal_probabilities(&order);
    for (a, b) in sv_probs.iter().zip(dm_probs.iter()) {
        assert!((a - b).abs() < EPS);
    }
}
