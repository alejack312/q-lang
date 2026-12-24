//! Verification tests for MBQC, Graph States, Stabilizers, Measurement Calculus, Flow, UBQC, and VUBQC.
//!
//! Validates exact definitions and theorems from Sorbonne / Kashefi lab MBQC study notes 01–05:
//! - Graph state synthesis $|G\rangle$ and exact $+1$ Pauli stabilizer eigenvalues $K_u = X_u \bigotimes_{v \in N(u)} Z_v$
//! - Measurement Calculus definiteness (`D0`–`D3`) and NEMC standardization ($N \to E \to M \to C$)
//! - Universal $\{J(\alpha), \text{CNOT}\}$ identities: $J(0) = H$, $J(0)J(\alpha) = P(\alpha)$,
//!   $J(\alpha)J(0)J(\beta) = J(\alpha + \beta)$, and 4-qubit MBQC CNOT
//! - Causal flow synthesis and strong determinism compilation on open graphs and BFK brickwork states
//! - UBQC Protocol 1 exact correctness (fidelity 1.0) and information-theoretic blindness ($D(\rho_{\text{Bob}}, I/2) = 0$)
//! - VUBQC trap-and-dummy completeness (honest Bob passes 100%) and soundness (cheating Bob detected)
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::ir::graph::Graph;
use q_lang::mbqc::blind::{run_ubqc_protocol1, run_vubqc_verification};
use q_lang::mbqc::calculus::{Command, OpenGraph, Pattern};
use q_lang::mbqc::graph_state::{
    build_graph_state_circuit, stabilizer_generators, verify_graph_state_stabilizers,
};
use q_lang::mbqc::simulator::{
    analytical_j_matrix, extract_logical_unitary, unitaries_equal_up_to_global_phase,
    verify_strong_determinism,
};
use q_lang::qit::matrix::Matrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::simulator::statevector::Statevector;
use q_lang::{compile_and_run, compile_and_verify};
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

/// Proves graph states for C_4, K_4, and brickwork B(2,5) satisfy every stabilizer K_u |G> = +|G>,
/// and verifies `.ql` dot-operator `graph.toGraphState()` compiles cleanly.
#[test]
fn test_graph_state_stabilizers_and_ql_syntax() {
    let graphs = [
        ("cycle4", Graph::cycle(4).unwrap()),
        ("complete4", Graph::complete(4).unwrap()),
        ("brickwork_2x5", Graph::brickwork(2, 5).unwrap()),
    ];
    for (name, graph) in &graphs {
        let circuit = build_graph_state_circuit(*name, graph);
        let state = Statevector::simulate(&circuit).unwrap();
        let expectations = verify_graph_state_stabilizers(graph, &state, 1e-11).unwrap();
        assert_eq!(expectations.len(), graph.get_num_vertices());
        assert_eq!(stabilizer_generators(graph).len(), graph.get_num_vertices());
    }

    // Verify `.ql` surface syntax `Graph.cycle(4).toGraphState()` and `Graph.brickwork(2, 5)`.
    let source = r#"
        let ring: Graph = Graph.cycle(4);
        let gs: QRegister = ring.toGraphState();
        let m: Measurement = gs.measureAll();
    "#;
    let (_, fidelity) = compile_and_verify("ring_gs", source).expect("ring_gs verify failed");
    assert!((fidelity - 1.0).abs() < 1e-12);
    let (_, report) = compile_and_run("ring_gs", source, 256, DEFAULT_SEED).expect("ring_gs run failed");
    assert_eq!(report.get_num_qubits(), 4);
    assert!((report.get_norm_squared() - 1.0).abs() < 1e-12);
}

/// Proves Measurement Calculus well-formedness checker catches all four violations D0, D1, D2, D3.
#[test]
fn test_measurement_calculus_definiteness_d0_d1_d2_d3() {
    // D0: measuring qubit 0 depends on unmeasured qubit 1.
    let mut bad_dep = BTreeSet::new();
    bad_dep.insert(1);
    let p_d0 = Pattern::new(
        2,
        vec![0],
        vec![1],
        vec![
            Command::Prep(1),
            Command::Measure {
                qubit: 0,
                angle: 0.0,
                s_domain: bad_dep,
                t_domain: BTreeSet::new(),
            },
        ],
    );
    assert!(p_d0.check_well_formed().unwrap_err().contains("D0"));

    // D1: acting on qubit 0 after measuring qubit 0.
    let p_d1 = Pattern::new(
        2,
        vec![0],
        vec![1],
        vec![
            Command::Prep(1),
            Command::Measure {
                qubit: 0,
                angle: 0.0,
                s_domain: BTreeSet::new(),
                t_domain: BTreeSet::new(),
            },
            Command::entangle(0, 1),
        ],
    );
    assert!(p_d1.check_well_formed().unwrap_err().contains("D1"));

    // D2: entangling unprepared non-input qubit 1.
    let p_d2 = Pattern::new(
        2,
        vec![0],
        vec![1],
        vec![
            Command::entangle(0, 1),
            Command::Measure {
                qubit: 0,
                angle: 0.0,
                s_domain: BTreeSet::new(),
                t_domain: BTreeSet::new(),
            },
        ],
    );
    assert!(p_d2.check_well_formed().unwrap_err().contains("D2"));

    // D3: output qubit 1 was measured.
    let p_d3 = Pattern::new(
        2,
        vec![0],
        vec![1],
        vec![
            Command::Prep(1),
            Command::entangle(0, 1),
            Command::Measure {
                qubit: 0,
                angle: 0.0,
                s_domain: BTreeSet::new(),
                t_domain: BTreeSet::new(),
            },
            Command::Measure {
                qubit: 1,
                angle: 0.0,
                s_domain: BTreeSet::new(),
                t_domain: BTreeSet::new(),
            },
        ],
    );
    assert!(p_d3.check_well_formed().unwrap_err().contains("D3"));
}

/// Proves universal J(alpha) identities from Note 03:
/// H = J(0), P(alpha) = J(0) J(alpha), and J(alpha) J(0) J(beta) = J(alpha + beta).
#[test]
fn test_universal_j_gate_identities_and_nemc_standardization() {
    // 1. Hadamard = J(0)
    let h_pat = Pattern::hadamard();
    assert!(h_pat.is_standardized());
    let u_h = extract_logical_unitary(&h_pat).unwrap();
    assert!(unitaries_equal_up_to_global_phase(
        &u_h,
        &analytical_j_matrix(0.0),
        1e-11
    ));

    // 2. Phase gate P(alpha) = J(0) J(alpha)
    let alpha = PI / 3.0;
    let p_pat = Pattern::phase_gate(alpha).unwrap();
    assert!(p_pat.is_standardized());
    let u_p = extract_logical_unitary(&p_pat).unwrap();
    let expected_p = Matrix::from_entries(
        2,
        2,
        vec![
            Complex::ONE,
            Complex::ZERO,
            Complex::ZERO,
            Complex::from_phase(alpha),
        ],
    )
    .unwrap();
    assert!(unitaries_equal_up_to_global_phase(&u_p, &expected_p, 1e-11));

    // 3. J(alpha) J(0) J(beta) = J(alpha + beta) via sequential composition + NEMC standardization!
    let beta = PI / 5.0;
    let step1 = Pattern::compose_serial(&Pattern::j_gate(beta), &Pattern::hadamard()).unwrap();
    let raw_composed = Pattern::compose_serial(&step1, &Pattern::j_gate(alpha)).unwrap();
    assert!(!raw_composed.is_standardized());
    let standardized = raw_composed.standardize().unwrap();
    assert!(standardized.is_standardized());

    let u_composed = extract_logical_unitary(&standardized).unwrap();
    let expected_j = analytical_j_matrix(alpha + beta);
    assert!(unitaries_equal_up_to_global_phase(
        &u_composed,
        &expected_j,
        1e-11
    ));
}

/// Proves the standardized 4-qubit MBQC CNOT pattern implements exact CNOT across all 4 branches.
#[test]
fn test_mbqc_cnot_pattern_exact_unitary() {
    let cnot_pat = Pattern::cnot().unwrap();
    assert!(cnot_pat.is_standardized());
    let u_cnot = extract_logical_unitary(&cnot_pat).unwrap();

    // Little-endian qubits [control=0, target=1]: basis index = control + 2*target.
    // CNOT flips target (bit 1) when control (bit 0) is 1: |1> <-> |3>.
    let expected_cnot = Matrix::from_entries(
        4,
        4,
        vec![
            Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ZERO,
            Complex::ZERO, Complex::ZERO, Complex::ZERO, Complex::ONE,
            Complex::ZERO, Complex::ZERO, Complex::ONE, Complex::ZERO,
            Complex::ZERO, Complex::ONE, Complex::ZERO, Complex::ZERO,
        ],
    )
    .unwrap();
    assert!(unitaries_equal_up_to_global_phase(
        &u_cnot,
        &expected_cnot,
        1e-11
    ));
}

/// Proves causal flow synthesis succeeds on line and brickwork open graphs and yields strongly deterministic patterns.
#[test]
fn test_causal_flow_synthesis_on_line_and_brickwork() {
    // 1. 4-vertex linear cluster chain 0-1-2-3 with I={0}, O={3}.
    let line = Graph::from_edges(4, &[(0, 1), (1, 2), (2, 3)]).unwrap();
    let open_line = OpenGraph::new(
        line,
        BTreeSet::from([0]),
        BTreeSet::from([3]),
    )
    .unwrap();
    let flow = open_line.find_flow().unwrap();
    assert_eq!(flow.get_flow_map()[&0], 1);
    assert_eq!(flow.get_flow_map()[&1], 2);
    assert_eq!(flow.get_flow_map()[&2], 3);

    let angles = BTreeMap::from([(0, -0.4), (1, 0.7), (2, -1.1)]);
    let compiled = open_line.compile_pattern(&flow, &angles).unwrap();
    assert!(compiled.is_standardized());
    let probe = [Complex::new(0.6, 0.0), Complex::new(0.0, 0.8)];
    let det = verify_strong_determinism(&compiled, &probe).unwrap();
    assert_eq!(det.get_total_branches(), 8);
    assert!(det.is_strongly_deterministic());

    // 2. Universal BFK brickwork state B(2, 5) with left column inputs {0, 5} and right column outputs {4, 9}.
    let brick = Graph::brickwork(2, 5).unwrap();
    let open_brick = OpenGraph::new(
        brick,
        BTreeSet::from([0, 5]),
        BTreeSet::from([4, 9]),
    )
    .unwrap();
    let brick_flow = open_brick.find_flow().unwrap();
    assert!(open_brick.verify_flow(&brick_flow).is_ok());
}

/// Proves UBQC Protocol 1 achieves unit correctness fidelity and zero trace distance from I/2 (blindness).
#[test]
fn test_ubqc_protocol1_correctness_and_blindness() {
    let single_input = [Complex::new(0.6, 0.0), Complex::new(0.0, 0.8)];
    let phase_pat = Pattern::phase_gate(PI / 4.0).unwrap();
    for seed in [11u64, 42, 1337] {
        let rep = run_ubqc_protocol1(&phase_pat, &single_input, seed).unwrap();
        assert!(
            (rep.get_correctness_fidelity() - 1.0).abs() < 1e-11,
            "UBQC correctness fidelity must be 1.0, got {:.12}",
            rep.get_correctness_fidelity()
        );
        assert!(
            rep.get_blindness_trace_distance() < 1e-12,
            "UBQC conditional state must equal I/2 (dist < 1e-12), got {:.12}",
            rep.get_blindness_trace_distance()
        );
    }

    // Two-qubit UBQC CNOT verification!
    let cnot_pat = Pattern::cnot().unwrap();
    let two_input = [
        Complex::new(0.5, 0.0),
        Complex::new(0.5, 0.0),
        Complex::new(0.5, 0.0),
        Complex::new(0.0, 0.5),
    ];
    let cnot_rep = run_ubqc_protocol1(&cnot_pat, &two_input, 99).unwrap();
    assert!((cnot_rep.get_correctness_fidelity() - 1.0).abs() < 1e-11);
    assert!(cnot_rep.get_blindness_trace_distance() < 1e-12);
}

/// Proves VUBQC trap-and-dummy verification achieves 100% honest completeness and catches cheating Bob.
#[test]
fn test_vubqc_trap_completeness_and_soundness() {
    let brick = Graph::brickwork(2, 5).unwrap();

    // Honest server passes every single trap deterministically.
    let honest = run_vubqc_verification(&brick, 2, 40, 0.0, DEFAULT_SEED).unwrap();
    assert!(honest.is_accepted());
    assert_eq!(honest.get_traps_passed(), 40);
    assert_eq!(honest.get_traps_failed(), 0);

    // Always-cheating server fails every trap.
    let always_cheat = run_vubqc_verification(&brick, 2, 20, 1.0, DEFAULT_SEED).unwrap();
    assert!(!always_cheat.is_accepted());
    assert_eq!(always_cheat.get_traps_passed(), 0);
    assert_eq!(always_cheat.get_traps_failed(), 20);

    // Probabilistic cheater is caught with overwhelming probability over 40 rounds.
    let partial_cheat = run_vubqc_verification(&brick, 2, 40, 0.5, DEFAULT_SEED).unwrap();
    assert!(!partial_cheat.is_accepted());
    assert!(partial_cheat.get_traps_failed() > 0);
}
