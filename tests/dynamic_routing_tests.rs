//! Integration tests for Milestone 5: CFG-Aware Dynamic SABRE Routing, Noise-Weighted Coupling
//! Maps, Exact Token-Swapping Layout Reconciliation, and Idle-Qubit Latency / Dynamical Decoupling.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang::codegen::qasm, q_lang::compile_source, q_lang::dispatch, q_lang::ir, q_lang::simulator, q_lang::transpile

use q_lang::codegen::qasm::emit_openqasm3;
use q_lang::compile_source;
use q_lang::dispatch::dispatch_command;
use q_lang::ir::circuit::{CBitId, Circuit, ClassicalExpr, Gate, Op};
use q_lang::ir::graph::Graph;
use q_lang::simulator::sampler::Sampler;
use q_lang::transpile::resource::{estimate_resources, insert_dynamical_decoupling};
use q_lang::transpile::route::{route_permutation_on_graph, verify_transpiled_equivalence};
use q_lang::transpile::target::{HardwareTarget, NativeBasis};
use q_lang::transpile::{transpile_circuit, transpile_circuit_with_dd};
use std::fs;

/// Recursively verifies that every gate in `ops` is native to `target.get_basis()` and every
/// 2-qubit gate lies strictly on an edge of `target.get_coupling_map()`.
///
/// @param ops Structured `Op` slice.
/// @param target Physical `HardwareTarget`.
fn assert_ops_hardware_compliance(ops: &[Op], target: &HardwareTarget) {
    let basis = target.get_basis();
    for op in ops {
        match op {
            Op::Gate(gate) => {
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
                        "2-qubit gate {:?} acts on non-adjacent pair ({}, {}) on '{}'",
                        gate,
                        p1,
                        p2,
                        target.get_name()
                    );
                }
            }
            Op::MeasureBit { qubit, .. } | Op::Reset(qubit) => {
                assert!(
                    qubit.get_index() < target.get_num_qubits(),
                    "Dynamic op qubit {:?} out of bounds for '{}'",
                    qubit,
                    target.get_name()
                );
            }
            Op::IfBit {
                then_ops, else_ops, ..
            } => {
                assert_ops_hardware_compliance(then_ops, target);
                assert_ops_hardware_compliance(else_ops, target);
            }
            Op::WhileBit { body, .. } => {
                assert_ops_hardware_compliance(body, target);
            }
        }
    }
}

/// Checks full hardware compliance on a transpiled `Circuit` (static or dynamic).
///
/// @param circuit Transpiled physical `Circuit`.
/// @param target Physical `HardwareTarget`.
fn assert_dynamic_hardware_compliance(circuit: &Circuit, target: &HardwareTarget) {
    assert_eq!(circuit.get_num_qubits(), target.get_num_qubits());
    assert_ops_hardware_compliance(circuit.get_ops(), target);
}

/// Generates a deterministic Fisher-Yates shuffle of `0..n` using `rng`.
///
/// @param n Number of elements.
/// @param rng Deterministic `Sampler`.
/// @return Permuted vector of `0..n`.
fn random_permutation(n: usize, rng: &mut Sampler) -> Vec<usize> {
    let mut perm: Vec<usize> = (0..n).collect();
    for i in (1..n).rev() {
        let j = ((rng.next_unit_f64() * ((i + 1) as f64)) as usize).min(i);
        perm.swap(i, j);
    }
    perm
}

/// Applies a sequence of physical SWAP edges to `current_l2p` and returns the resulting layout.
///
/// @param current_l2p Initial logical-to-physical map.
/// @param swaps Physical SWAP edge sequence.
/// @param target Physical `HardwareTarget` used to assert edge validity.
/// @return Resulting logical-to-physical map.
fn simulate_swap_sequence(
    current_l2p: &[usize],
    swaps: &[(usize, usize)],
    target: &HardwareTarget,
) -> Vec<usize> {
    let n_phys = target.get_num_qubits();
    let mut l2p = current_l2p.to_vec();
    let mut p2l: Vec<Option<usize>> = vec![None; n_phys];
    for (l, &p) in l2p.iter().enumerate() {
        p2l[p] = Some(l);
    }
    for &(p1, p2) in swaps {
        assert!(
            target.has_edge(p1, p2),
            "Reconciliation SWAP ({}, {}) is NOT an edge on '{}'",
            p1,
            p2,
            target.get_name()
        );
        let l1 = p2l[p1];
        let l2 = p2l[p2];
        p2l.swap(p1, p2);
        if let Some(l) = l1 {
            l2p[l] = p2;
        }
        if let Some(l) = l2 {
            l2p[l] = p1;
        }
    }
    l2p
}

#[test]
fn test_token_swapping_permutation_routing_across_topologies() {
    let targets = vec![
        HardwareTarget::linear_chain(6).unwrap(),
        HardwareTarget::grid_2d(3, 3).unwrap(),
        HardwareTarget::heavy_hex_small(),
    ];

    let mut rng = Sampler::from_seed(555_001);
    let mut total_cases = 0usize;

    for target in &targets {
        let n_phys = target.get_num_qubits();

        // 12 random full permutations + 4 partial placements (n_logical < n_phys) per topology = 48 cases.
        for trial in 0..16 {
            let cur_full = random_permutation(n_phys, &mut rng);
            let tgt_full = random_permutation(n_phys, &mut rng);
            let n_logical = if trial < 12 {
                n_phys
            } else {
                (n_phys / 2).max(2)
            };
            let cur = &cur_full[..n_logical];
            let tgt = &tgt_full[..n_logical];

            let swaps = route_permutation_on_graph(cur, tgt, target).unwrap_or_else(|e| {
                panic!(
                    "Token swapping failed on '{}' trial {}: {}",
                    target.get_name(),
                    trial,
                    e
                )
            });
            let reached = simulate_swap_sequence(cur, &swaps, target);
            assert_eq!(
                reached,
                tgt,
                "Token swapping on '{}' trial {} ended in {:?}, expected {:?}",
                target.get_name(),
                trial,
                reached,
                tgt
            );
            total_cases += 1;
        }

        // Identity permutation must emit 0 swaps.
        let id: Vec<usize> = (0..n_phys).collect();
        let zero_swaps = route_permutation_on_graph(&id, &id, target).unwrap();
        assert!(zero_swaps.is_empty());
    }
    assert!(total_cases >= 30);
}

#[test]
fn test_dynamic_teleportation_routing_across_topologies_and_bases() {
    let src = fs::read_to_string("examples/dynamic_teleportation.ql")
        .expect("read examples/dynamic_teleportation.ql");
    let compiled = compile_source("dynamic_teleportation", &src).expect("compile teleportation");
    let logical = compiled.get_optimized_circuit();
    assert!(logical.is_dynamic());

    let topologies = vec![
        HardwareTarget::linear_chain(4).unwrap(),
        HardwareTarget::grid_2d(2, 2).unwrap(),
        HardwareTarget::heavy_hex_small(),
    ];
    let bases = [
        NativeBasis::Elementary,
        NativeBasis::IbmEagle,
        NativeBasis::IbmHeron,
    ];

    for topo in topologies {
        for &basis in &bases {
            let target = topo.clone().with_basis(basis);
            let outcome = transpile_circuit(logical, &target).unwrap_or_else(|e| {
                panic!(
                    "Failed to transpile dynamic_teleportation on '{}' ({:?}): {}",
                    target.get_name(),
                    basis,
                    e
                )
            });

            assert_dynamic_hardware_compliance(outcome.get_circuit(), &target);
            assert_eq!(outcome.get_resources().get_opaque_unitary_count(), 0);
            assert_eq!(outcome.get_resources().get_mid_circuit_measurements(), 2);
            assert_eq!(outcome.get_resources().get_resets(), 1);

            let qasm = emit_openqasm3(outcome.get_circuit());
            assert!(qasm.starts_with("OPENQASM 3.0;"));
            assert!(!qasm.contains("{ }"), "No opaque gate stubs allowed in QASM");
            assert!(qasm.contains("measure "));
            assert!(qasm.contains("if ("));
            assert!(qasm.contains("reset "));

            let fid = verify_transpiled_equivalence(
                logical,
                outcome.get_circuit(),
                outcome.get_final_layout(),
                1e-6,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "Equivalence failed for dynamic_teleportation on '{}' ({:?}): {}",
                    target.get_name(),
                    basis,
                    e
                )
            });
            assert!(
                fid > 0.999999,
                "Expected fidelity > 0.999999 on '{}' ({:?}), got {}",
                target.get_name(),
                basis,
                fid
            );
        }
    }
}

#[test]
fn test_asymmetric_ifbit_branch_layout_reconciliation() {
    // Build a 4-qubit dynamic circuit where:
    // - Prepare entangled non-trivial state on q0..q3 and measure q1 into c0 (50/50 branch).
    // - `then`: runs long-distance CX(q0, q3) AND CX(q0, q2) (forcing SWAPs and changing layout!).
    // - `else`: runs only single-qubit X(q0) (0 SWAPs -> completely different exit layout!).
    // - After the `if`: runs CX(q0, q3) and CX(q2, q3) relying on BOTH branches exiting in identical layout!
    let mut circuit = Circuit::new("asymmetric_if_reconcile");
    let q = circuit.allocate_register(4);
    let c0: CBitId = circuit.allocate_cbit();

    circuit.push_op(Op::Gate(Gate::Ry(q[0], 0.93)));
    circuit.push_op(Op::Gate(Gate::H(q[1])));
    circuit.push_op(Op::Gate(Gate::Ry(q[2], 1.27)));
    circuit.push_op(Op::Gate(Gate::Rz(q[3], 0.61)));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[0],
        target: q[1],
    }));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[1],
        target: q[2],
    }));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[2],
        target: q[3],
    }));

    circuit.push_op(Op::MeasureBit {
        qubit: q[1],
        target: c0,
    });

    circuit.push_op(Op::IfBit {
        condition: ClassicalExpr::Eq(c0, 1),
        then_ops: vec![
            Op::Gate(Gate::Cx {
                control: q[0],
                target: q[3],
            }),
            Op::Gate(Gate::Rz(q[3], 0.45)),
        ],
        else_ops: vec![Op::Gate(Gate::X(q[0]))],
    });

    // Post-join entangling gate across q0 and q3: fails badly if SSA phi-node reconciliation is wrong!
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[0],
        target: q[3],
    }));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[2],
        target: q[3],
    }));

    for basis in [NativeBasis::Elementary, NativeBasis::IbmEagle, NativeBasis::IbmHeron] {
        let target = HardwareTarget::linear_chain(4).unwrap().with_basis(basis);
        let outcome = transpile_circuit(&circuit, &target)
            .expect("asymmetric IfBit circuit must transpile onto linear_chain(4)");

        assert_dynamic_hardware_compliance(outcome.get_circuit(), &target);
        assert!(
            outcome.get_reconciliation_swaps() > 0,
            "Asymmetric IfBit branches on linear_chain(4) must insert SSA phi-node reconciliation SWAPs"
        );
        assert!(outcome.get_swaps_inserted() >= outcome.get_reconciliation_swaps());

        let fid = verify_transpiled_equivalence(
            &circuit,
            outcome.get_circuit(),
            outcome.get_final_layout(),
            1e-6,
        )
        .unwrap_or_else(|e| panic!("Asymmetric IfBit equivalence failed ({:?}): {}", basis, e));
        assert!(
            fid > 0.999999,
            "Expected exact fidelity > 0.999999 for asymmetric IfBit ({:?}), got {}",
            basis,
            fid
        );
    }
}

#[test]
fn test_whilebit_loop_invariant_layout_reconciliation() {
    // Repeat-until-success loop on 4 qubits where the loop body performs a long-distance CX(q0, q3)
    // (forcing SWAPs inside the loop!) and measures ancilla q0 into c0 until c0 == 1.
    let mut circuit = Circuit::new("while_rus_reconcile");
    let q = circuit.allocate_register(4);
    let c0: CBitId = circuit.allocate_cbit();

    // Initialize chain entanglement so q0..q3 sit naturally along 0-1-2-3.
    circuit.push_op(Op::Gate(Gate::Ry(q[0], 0.72)));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[0],
        target: q[1],
    }));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[1],
        target: q[2],
    }));
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[2],
        target: q[3],
    }));

    // Initial measurement sets c0 (so ~half the ensemble enters the while loop, ~half skips it!).
    circuit.push_op(Op::Gate(Gate::H(q[0])));
    circuit.push_op(Op::MeasureBit {
        qubit: q[0],
        target: c0,
    });

    // Bounded repeat-until-success loop: while (c0 == 0), reset q0, apply Ry + long-range CX(q0, q3), re-measure q0.
    circuit.push_op(Op::WhileBit {
        condition: ClassicalExpr::Eq(c0, 0),
        max_iterations: 4,
        body: vec![
            Op::Reset(q[0]),
            Op::Gate(Gate::Ry(q[0], 1.1)),
            Op::Gate(Gate::Cx {
                control: q[0],
                target: q[3],
            }),
            Op::Gate(Gate::Rz(q[3], 0.35)),
            Op::MeasureBit {
                qubit: q[0],
                target: c0,
            },
        ],
    });

    // Post-loop entangling check on (q1, q3) — verifies loop-exit layout matches loop-entry layout!
    circuit.push_op(Op::Gate(Gate::Cx {
        control: q[1],
        target: q[3],
    }));

    for basis in [NativeBasis::Elementary, NativeBasis::IbmHeron] {
        let target = HardwareTarget::linear_chain(4).unwrap().with_basis(basis);
        let outcome = transpile_circuit(&circuit, &target)
            .expect("WhileBit circuit must transpile onto linear_chain(4)");

        assert_dynamic_hardware_compliance(outcome.get_circuit(), &target);
        assert!(
            outcome.get_reconciliation_swaps() > 0,
            "WhileBit loop with internal non-adjacent CX must emit loop-invariant reconciliation SWAPs"
        );

        let fid = verify_transpiled_equivalence(
            &circuit,
            outcome.get_circuit(),
            outcome.get_final_layout(),
            1e-6,
        )
        .unwrap_or_else(|e| panic!("WhileBit equivalence failed ({:?}): {}", basis, e));
        assert!(
            fid > 0.999999,
            "Expected exact fidelity > 0.999999 for WhileBit ({:?}), got {}",
            basis,
            fid
        );
    }
}

#[test]
fn test_noise_weighted_coupling_map_and_sabre_routing() {
    // Construct a 4-qubit cycle 0-1-2-3-0 where edge (0, 1) has 25% error (0.25)
    // and edges (0, 3), (3, 2), (2, 1) have 0.1% error (0.001).
    let cycle = Graph::from_edges(4, &[(0, 1), (1, 2), (2, 3), (3, 0)]).unwrap();
    let noisy_target = HardwareTarget::new(
        "noisy_cycle_4q",
        cycle.clone(),
        NativeBasis::Elementary,
        3e-4,
        5e-3,
        1e-2,
    )
    .unwrap()
    .with_edge_error_rate(0, 1, 0.25)
    .unwrap()
    .with_edge_error_rate(0, 3, 0.001)
    .unwrap()
    .with_edge_error_rate(3, 2, 0.001)
    .unwrap()
    .with_edge_error_rate(2, 1, 0.001)
    .unwrap();

    // 1. Verify Dijkstra noise_distance(0, 1) strictly prefers clean 3-hop path 0-3-2-1.
    let direct_w = -(1.0 - 0.25f64).ln();
    let clean_path_w = 3.0 * (-(1.0 - 0.001f64).ln());
    let d_01 = noisy_target.noise_distance(0, 1);
    assert!(
        (d_01 - clean_path_w).abs() < 1e-12,
        "noise_distance(0, 1) expected clean path {:.8}, got {:.8}",
        clean_path_w,
        d_01
    );
    assert!(d_01 < direct_w * 0.05);

    // 2. Build a 4-qubit ring circuit with CX on every adjacent logical pair (0-1, 1-2, 2-3, 3-0).
    // On a uniform 4-cycle, a noise-blind router maps 0->0, 1->1, 2->2, 3->3 and fires CX directly
    // on the terrible (0, 1) link! Our noise-aware router must avoid (0, 1) entirely and achieve
    // strictly higher estimated success probability on `noisy_target`!
    let mut ring_circuit = Circuit::new("ring_4q");
    let q = ring_circuit.allocate_register(4);
    for &qi in &q {
        ring_circuit.push_gate(Gate::H(qi));
    }
    ring_circuit.push_gate(Gate::Cx { control: q[0], target: q[1] });
    ring_circuit.push_gate(Gate::Cx { control: q[1], target: q[2] });
    ring_circuit.push_gate(Gate::Cx { control: q[2], target: q[3] });
    ring_circuit.push_gate(Gate::Cx { control: q[3], target: q[0] });

    // Noise-blind baseline routed on uniform cycle, then evaluated on `noisy_target`.
    let uniform_target = HardwareTarget::new(
        "uniform_cycle_4q",
        cycle,
        NativeBasis::Elementary,
        3e-4,
        5e-3,
        1e-2,
    )
    .unwrap();
    let blind_outcome = transpile_circuit(&ring_circuit, &uniform_target).unwrap();
    let blind_eval_on_noisy =
        estimate_resources(blind_outcome.get_circuit(), &noisy_target, None);

    // Noise-aware routing directly on `noisy_target`.
    let aware_outcome = transpile_circuit(&ring_circuit, &noisy_target).unwrap();
    assert_dynamic_hardware_compliance(aware_outcome.get_circuit(), &noisy_target);

    // Confirm noise-aware routing NEVER uses the degraded edge (0, 1).
    for gate in aware_outcome.get_circuit().get_gates() {
        let qs = gate.get_qubits();
        if qs.len() == 2 {
            let edge = (
                qs[0].get_index().min(qs[1].get_index()),
                qs[0].get_index().max(qs[1].get_index()),
            );
            assert_ne!(
                edge,
                (0, 1),
                "Noise-aware SABRE should route around degraded 25%-error link (0, 1)"
            );
        }
    }

    assert!(
        aware_outcome.get_resources().get_estimated_success_probability()
            > blind_eval_on_noisy.get_estimated_success_probability() + 0.10,
        "Noise-aware fidelity ({:.4}) should significantly beat noise-blind fidelity ({:.4})",
        aware_outcome.get_resources().get_estimated_success_probability(),
        blind_eval_on_noisy.get_estimated_success_probability()
    );

    let fid = verify_transpiled_equivalence(
        &ring_circuit,
        aware_outcome.get_circuit(),
        aware_outcome.get_final_layout(),
        1e-8,
    )
    .unwrap();
    assert!(fid > 0.999999);

    // 3. Also test a 3-qubit triangle/diamond where edge (0, 1) has 10x higher error than 0-2-1.
    let triangle = Graph::from_edges(3, &[(0, 1), (0, 2), (2, 1)]).unwrap();
    let tri_target = HardwareTarget::new(
        "triangle_noisy",
        triangle,
        NativeBasis::Elementary,
        3e-4,
        5e-3,
        1e-2,
    )
    .unwrap()
    .with_edge_error_rate(0, 1, 0.20)
    .unwrap()
    .with_edge_error_rate(0, 2, 0.005)
    .unwrap()
    .with_edge_error_rate(2, 1, 0.005)
    .unwrap();

    assert!(tri_target.noise_distance(0, 1) < tri_target.get_edge_noise_weight(0, 1));
    let mut tri_circ = Circuit::new("tri_3q");
    let tq = tri_circ.allocate_register(3);
    tri_circ.push_gate(Gate::H(tq[0]));
    tri_circ.push_gate(Gate::Cx { control: tq[0], target: tq[1] });
    tri_circ.push_gate(Gate::Cx { control: tq[1], target: tq[2] });
    tri_circ.push_gate(Gate::Cx { control: tq[2], target: tq[0] });

    let tri_outcome = transpile_circuit(&tri_circ, &tri_target).unwrap();
    for gate in tri_outcome.get_circuit().get_gates() {
        let qs = gate.get_qubits();
        if qs.len() == 2 {
            let edge = (
                qs[0].get_index().min(qs[1].get_index()),
                qs[0].get_index().max(qs[1].get_index()),
            );
            assert_ne!(edge, (0, 1), "Triangle routing should avoid noisy edge (0, 1)");
        }
    }
    let tri_fid = verify_transpiled_equivalence(
        &tri_circ,
        tri_outcome.get_circuit(),
        tri_outcome.get_final_layout(),
        1e-8,
    )
    .unwrap();
    assert!(tri_fid > 0.999999);
}

#[test]
fn test_idle_latency_analysis_and_dynamical_decoupling_pass() {
    let src = fs::read_to_string("examples/dynamic_teleportation.ql")
        .expect("read examples/dynamic_teleportation.ql");
    let compiled = compile_source("dynamic_teleportation", &src).unwrap();
    let logical = compiled.get_optimized_circuit();

    let target = HardwareTarget::linear_chain(4)
        .unwrap()
        .with_basis(NativeBasis::IbmHeron)
        .with_timing(35.0, 300.0, 1_000.0, 200.0, 120.0);

    // 1. Honest resource estimation reports mid-circuit latency & idle T2 decoherence warning.
    let est = estimate_resources(logical, &target, None);
    assert_eq!(est.get_mid_circuit_measurements(), 2);
    assert_eq!(est.get_resets(), 1);
    assert!(
        est.get_estimated_duration_ns() >= 1_500.0,
        "Expected duration >= 1500 ns with 1000 ns feedback latency, got {:.1}",
        est.get_estimated_duration_ns()
    );
    assert!(
        est.get_idle_decoherence_loss() > 0.0,
        "Expected positive idle T2 decoherence loss on waiting teleportation qubit"
    );
    assert!(
        est.get_warnings()
            .iter()
            .any(|w| w.contains("Mid-circuit feedback latency")),
        "Expected mid-circuit feedback latency warning, got {:?}",
        est.get_warnings()
    );

    // 2. Transpile with and without `--dd` across IBM Heron and IonQ bases.
    for basis in [NativeBasis::IbmHeron, NativeBasis::IbmEagle, NativeBasis::IonQ] {
        let t = HardwareTarget::linear_chain(4).unwrap().with_basis(basis);
        let plain = transpile_circuit_with_dd(logical, &t, false).unwrap();
        let with_dd = transpile_circuit_with_dd(logical, &t, true).unwrap();

        assert_dynamic_hardware_compliance(with_dd.get_circuit(), &t);
        assert!(
            with_dd.get_resources().get_single_qubit_gates()
                > plain.get_resources().get_single_qubit_gates(),
            "DD pass ({:?}) must insert balanced refocusing pulses on waiting live qubits",
            basis
        );

        let fid = verify_transpiled_equivalence(
            logical,
            with_dd.get_circuit(),
            with_dd.get_final_layout(),
            1e-6,
        )
        .unwrap();
        assert!(
            fid > 0.999999,
            "DD-protected circuit ({:?}) must preserve exact noiseless fidelity = 1.0, got {}",
            basis,
            fid
        );
    }

    // 3. Direct unit check of `insert_dynamical_decoupling` preserves IonQ native basis (`Rx(pi); Rx(-pi)`).
    let ionq_target = HardwareTarget::all_to_all(3).unwrap().with_basis(NativeBasis::IonQ);
    let ionq_base = transpile_circuit(logical, &ionq_target).unwrap();
    let ionq_dd = insert_dynamical_decoupling(ionq_base.get_circuit(), &ionq_target);
    assert_dynamic_hardware_compliance(&ionq_dd, &ionq_target);

    // 4. CLI dispatch check: `qlang transpile --dd` and `qlang resources` JSON payloads.
    let cli_dd_json = dispatch_command(&[
        "transpile".to_string(),
        "--code".to_string(),
        src.clone(),
        "--target".to_string(),
        "linear".to_string(),
        "--basis".to_string(),
        "ibm-heron".to_string(),
        "--dd".to_string(),
    ])
    .expect("CLI transpile --dd should succeed on dynamic_teleportation");
    assert!(cli_dd_json.contains("\"reconciliationSwaps\":"));
    assert!(cli_dd_json.contains("\"midCircuitMeasurements\":2"));
    assert!(cli_dd_json.contains("\"estimatedDurationNs\":"));
    assert!(cli_dd_json.contains("\"idleDecoherenceLoss\":"));
    assert!(cli_dd_json.contains("Mid-circuit feedback latency"));

    let cli_dd_qasm = dispatch_command(&[
        "transpile".to_string(),
        "--code".to_string(),
        src,
        "--target".to_string(),
        "linear".to_string(),
        "--basis".to_string(),
        "ibm-heron".to_string(),
        "--dd".to_string(),
        "--qasm".to_string(),
    ])
    .expect("CLI transpile --dd --qasm should succeed");
    assert!(cli_dd_qasm.starts_with("OPENQASM 3.0;"));
    assert!(cli_dd_qasm.contains("x q["));
    assert!(cli_dd_qasm.contains("if ("));
}
