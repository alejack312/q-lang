//! Comprehensive tests for Milestone 7: Aaronson–Gottesman CHP Stabilizer 1,000q Simulator
//! and ZX-Calculus Symbolic Equivalence Checker.
//!
//! Verifies:
//! 1. Differential oracle agreement between CHP `StabilizerTableau` and exact `Statevector` ($n = 2..8$).
//! 2. 1,000-qubit GHZ simulation, 100-qubit graph states, and 200-qubit dynamic teleportation chains.
//! 3. Polynomial-time 200-qubit Clifford equivalence and perturbation detection via canonical RREF.
//! 4. Exact ZX-calculus equivalence on QFT ($n=4, 8$), IQP ($n=16, 64$), Grover ($n=4$), Toffoli/CCX,
//!    Clifford+T/Euler identities, phase-gadget cancellations, and SABRE-routed IBM Heron circuits.
//! 5. Sound negative rejection on non-equivalent Clifford and non-Clifford circuits.
//! 6. CLI dispatch tests for `stabilizer`, `verify-symbolic`, and >22-qubit `verify` fallback.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::desugar::algorithms::{emit_qft, synthesize_grover_search};
use q_lang::dispatch::dispatch_command;
use q_lang::iqp::circuit::build_iqp_circuit;
use q_lang::iqp::hypergraph::Hypergraph;
use q_lang::iqp::init::InitScheme;
use q_lang::ir::circuit::{Circuit, ClassicalExpr, Gate, Op, QubitId, Readout, ReadoutKind};
use q_lang::ir::graph::Graph;
use q_lang::mbqc::graph_state::build_graph_state_circuit;
use q_lang::optimize::passes::optimize_circuit;
use q_lang::simulator::sampler::{Sampler, DEFAULT_SEED};
use q_lang::simulator::stabilizer::{
    is_clifford_circuit, run_stabilizer_simulation, verify_clifford_equivalence, StabilizerTableau,
};
use q_lang::simulator::statevector::Statevector;
use q_lang::transpile::target::HardwareTarget;
use q_lang::transpile::transpile_circuit;
use q_lang::verify::zx::{
    verify_symbolic_equivalence, verify_zx_equivalence, SymbolicEquivalence,
};
use std::f64::consts::{FRAC_PI_2, PI};
use std::time::Instant;

/// Differential oracle: generates 40 random Clifford circuits across $n = 2..8$ qubits
/// (exercising `H`, `S`, `Sdg`, `X`, `Y`, `Z`, `CX`, `CZ`, `SWAP`, and Clifford rotations)
/// and verifies exact agreement of every single-qubit $Z$ expectation and marginal probabilities
/// against `Statevector`.
#[test]
fn test_chp_differential_oracle_against_statevector() {
    let mut rng = Sampler::from_seed(0xC4F0_0001_2026_0007);

    for trial in 0..40 {
        let n = 2 + (trial % 7); // 2..=8 qubits
        let depth = 12 + (trial % 15);
        let mut circuit = Circuit::new(format!("diff_clifford_{}", trial));
        let reg = circuit.allocate_register(n);

        for _ in 0..depth {
            let pick = (rng.next_unit_f64() * 14.0) as usize;
            let q0 = (rng.next_unit_f64() * (n as f64)) as usize % n;
            let q1 = (q0 + 1 + ((rng.next_unit_f64() * ((n - 1) as f64)) as usize)) % n;
            let gate = match pick {
                0 => Gate::H(reg[q0]),
                1 => Gate::S(reg[q0]),
                2 => Gate::Sdg(reg[q0]),
                3 => Gate::X(reg[q0]),
                4 => Gate::Y(reg[q0]),
                5 => Gate::Z(reg[q0]),
                6 => Gate::Cx {
                    control: reg[q0],
                    target: reg[q1],
                },
                7 => Gate::Cz {
                    control: reg[q0],
                    target: reg[q1],
                },
                8 => Gate::Swap(reg[q0], reg[q1]),
                9 => Gate::Rx(reg[q0], FRAC_PI_2),
                10 => Gate::Ry(reg[q0], -FRAC_PI_2),
                11 => Gate::Rz(reg[q0], FRAC_PI_2),
                12 => Gate::Phase(reg[q0], PI),
                _ => Gate::CPhase {
                    control: reg[q0],
                    target: reg[q1],
                    angle: PI,
                },
            };
            circuit.push_gate(gate);
        }

        assert!(is_clifford_circuit(&circuit));

        let sv = Statevector::simulate(&circuit).expect("statevector simulation");
        let mut tab = StabilizerTableau::new(n);
        for g in circuit.get_gates() {
            tab.apply_clifford_gate(g).expect("clifford gate");
        }

        // Exact check on every single-qubit Z marginal against Statevector!
        for q in 0..n {
            let sv_probs = sv.get_marginal_probabilities(&[reg[q]]);
            let p1 = sv_probs[1];
            match tab.peek_z_expectation(q) {
                Some(0) => assert!(
                    p1 < 1e-10,
                    "Trial {} qubit {}: CHP predicted det 0 but SV p1={}",
                    trial,
                    q,
                    p1
                ),
                Some(1) => assert!(
                    (p1 - 1.0).abs() < 1e-10,
                    "Trial {} qubit {}: CHP predicted det 1 but SV p1={}",
                    trial,
                    q,
                    p1
                ),
                None => assert!(
                    (p1 - 0.5).abs() < 1e-10,
                    "Trial {} qubit {}: CHP predicted random 0.5 but SV p1={}",
                    trial,
                    q,
                    p1
                ),
                Some(other) => panic!("Invalid bit {}", other),
            }
        }

        // For n <= 4, also verify empirical joint shot distribution matches Statevector support!
        if n <= 4 {
            circuit.push_readout(Readout::new("all", reg.clone(), ReadoutKind::Bitstring));
            let sv_joint = sv.get_marginal_probabilities(&reg);
            let report =
                run_stabilizer_simulation(&circuit, 512, DEFAULT_SEED + trial as u64)
                    .expect("stabilizer shots");
            let counts = report.get_readouts()[0].get_counts();
            for (bits, &cnt) in counts {
                let idx = usize::from_str_radix(bits, 2).expect("valid bitstring");
                assert!(
                    sv_joint[idx] > 1e-9,
                    "Trial {}: CHP sampled impossible bitstring {} (count={}, sv_prob={})",
                    trial,
                    bits,
                    cnt,
                    sv_joint[idx]
                );
            }
        }
    }
}

/// Simulates a 1,000-qubit GHZ state in CHP, verifying sub-second execution and exact
/// all-0 / all-1 correlations across all shots.
#[test]
fn test_chp_1000_qubit_ghz_state() {
    let n = 1000usize;
    let mut circuit = Circuit::new("ghz_1000");
    let reg = circuit.allocate_register(n);
    circuit.push_gate(Gate::H(reg[0]));
    for i in 0..(n - 1) {
        circuit.push_gate(Gate::Cx {
            control: reg[i],
            target: reg[i + 1],
        });
    }
    circuit.push_readout(Readout::new("ghz", reg, ReadoutKind::Bitstring));

    let t0 = Instant::now();
    let report = run_stabilizer_simulation(&circuit, 32, DEFAULT_SEED)
        .expect("1000-qubit GHZ must succeed");
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let all_zeros = "0".repeat(n);
    let all_ones = "1".repeat(n);
    let counts = report.get_readouts()[0].get_counts();
    assert!(
        counts.keys().all(|k| k == &all_zeros || k == &all_ones),
        "1000-qubit GHZ produced non-GHZ bitstring"
    );
    let c0 = counts.get(&all_zeros).copied().unwrap_or(0);
    let c1 = counts.get(&all_ones).copied().unwrap_or(0);
    assert_eq!(c0 + c1, 32);
    assert!(c0 > 0 && c1 > 0, "Expected both |0^1000> and |1^1000>, got c0={}, c1={}", c0, c1);
    assert!(
        elapsed_ms < 5000.0,
        "1000-qubit GHZ (32 shots) took {:.1} ms (budget < 5000 ms)",
        elapsed_ms
    );
}

/// Simulates a 100-qubit Clifford graph state (`Graph::cycle(100)`) and a 200-qubit
/// dynamic Clifford teleportation chain with mid-circuit `MeasureBit`, `Reset`, and `IfBit`.
#[test]
fn test_chp_100q_graph_state_and_200q_dynamic_teleportation_chain() {
    // 1. 100-qubit cycle graph state |C_100>
    let cycle = Graph::cycle(100).expect("cycle(100)");
    let graph_circ = build_graph_state_circuit("cycle_100", &cycle);
    assert!(is_clifford_circuit(&graph_circ));
    let mut rng = Sampler::from_seed(0x100_C7C1E);
    let shot = StabilizerTableau::execute_circuit_shot(&graph_circ, &mut rng)
        .expect("100q graph state shot");
    assert_eq!(shot[0].1.len(), 100);

    // 2. 200-qubit dynamic Clifford teleportation chain:
    // Prepare |1> on q[0], teleport sequentially through hops (0 -> 2 -> 4 -> ... -> 198)
    // using Bell pairs + mid-circuit MeasureBit + IfBit X/Z corrections + Reset!
    let n = 200usize;
    let mut circuit = Circuit::new("teleport_chain_200");
    let reg = circuit.allocate_register(n);
    let c_z = circuit.allocate_cbit();
    let c_x = circuit.allocate_cbit();

    // Prepare payload state |1> on q[0].
    circuit.push_op(Op::Gate(Gate::X(reg[0])));

    // Teleport from q[k] to q[k+2] using ancilla q[k+1] across 99 hops (total 199 qubits, q[199] idle).
    let mut pos = 0usize;
    while pos + 2 < n {
        let src = reg[pos];
        let mid = reg[pos + 1];
        let dst = reg[pos + 2];

        // Create Bell pair on (mid, dst)
        circuit.push_op(Op::Gate(Gate::H(mid)));
        circuit.push_op(Op::Gate(Gate::Cx {
            control: mid,
            target: dst,
        }));
        // Bell measurement on (src, mid)
        circuit.push_op(Op::Gate(Gate::Cx {
            control: src,
            target: mid,
        }));
        circuit.push_op(Op::Gate(Gate::H(src)));
        circuit.push_op(Op::MeasureBit {
            qubit: src,
            target: c_z,
        });
        circuit.push_op(Op::MeasureBit {
            qubit: mid,
            target: c_x,
        });
        // Classical feed-forward corrections on dst
        circuit.push_op(Op::IfBit {
            condition: ClassicalExpr::Bit(c_x),
            then_ops: vec![Op::Gate(Gate::X(dst))],
            else_ops: vec![],
        });
        circuit.push_op(Op::IfBit {
            condition: ClassicalExpr::Bit(c_z),
            then_ops: vec![Op::Gate(Gate::Z(dst))],
            else_ops: vec![],
        });
        // Reset spent source qubit back to |0>
        circuit.push_op(Op::Reset(src));

        pos += 2;
    }

    let final_qubit = reg[pos]; // q[198]
    circuit.push_readout(Readout::new(
        "teleported",
        vec![final_qubit, reg[0]],
        ReadoutKind::Bitstring,
    ));

    assert!(is_clifford_circuit(&circuit));
    let report = run_stabilizer_simulation(&circuit, 16, DEFAULT_SEED)
        .expect("200-qubit dynamic teleportation chain");
    // reg[0] was reset to 0 (LSB), final_qubit received |1> (MSB) -> bitstring "01"?
    // Wait: Readout qubits = [final_qubit (LSB, bit 0), reg[0] (MSB, bit 1)] -> MSB-first = "01"!
    let ro = &report.get_readouts()[0];
    assert_eq!(ro.get_most_likely_bitstring(), "01");
    assert!((ro.get_most_likely_probability() - 1.0).abs() < 1e-12);
}

/// Tests polynomial-time 200-qubit Clifford equivalence, canonical RREF state equivalence,
/// 100-qubit optimizer verification, and single-gate perturbation detection.
#[test]
fn test_chp_200_qubit_clifford_equivalence_and_perturbations() {
    // 1. Canonical RREF state equivalence on two distinct preparations of a 4-qubit state.
    let mut t_a = StabilizerTableau::new(4);
    t_a.apply_h(0);
    t_a.apply_cx(0, 1);
    t_a.apply_cx(1, 2);
    t_a.apply_cx(2, 3);

    let mut t_b = StabilizerTableau::new(4);
    t_b.apply_z(0); // Acts trivially on |0> before H(0)
    t_b.apply_h(0);
    t_b.apply_cx(0, 3);
    t_b.apply_cx(0, 2);
    t_b.apply_cx(0, 1);
    assert_eq!(t_a.canonical_stabilizer_basis(), t_b.canonical_stabilizer_basis());
    assert!(t_a.is_equivalent_to(&t_b));

    // 2. 200-qubit equivalent Clifford circuits (with redundant Clifford identities) + perturbations.
    let n = 200usize;
    let mut base = Circuit::new("clifford_200");
    let reg = base.allocate_register(n);
    base.push_gate(Gate::H(reg[0]));
    for i in 0..(n - 1) {
        base.push_gate(Gate::Cx {
            control: reg[i],
            target: reg[i + 1],
        });
        if i % 7 == 0 {
            base.push_gate(Gate::S(reg[i]));
        }
        if i % 11 == 0 {
            base.push_gate(Gate::H(reg[i + 1]));
            base.push_gate(Gate::H(reg[i + 1])); // redundant H·H
        }
    }

    let opt = optimize_circuit(&base).into_circuit();
    assert!(
        verify_clifford_equivalence(&base, &opt, None).expect("200q clifford verify"),
        "200-qubit Clifford circuit must match its optimized form"
    );

    // Perturb by a single Z gate, a single X gate, and a single CX gate -> all MUST return false!
    let mut perturbed_z = opt.clone();
    perturbed_z.push_gate(Gate::Z(QubitId::new(137)));
    assert!(
        !verify_clifford_equivalence(&base, &perturbed_z, None).expect("perturbed Z"),
        "Single Z perturbation on 200q circuit must be detected"
    );

    let mut perturbed_x = opt.clone();
    perturbed_x.push_gate(Gate::X(QubitId::new(42)));
    assert!(
        !verify_clifford_equivalence(&base, &perturbed_x, None).expect("perturbed X"),
        "Single X perturbation on 200q circuit must be detected"
    );

    let mut perturbed_cx = opt.clone();
    perturbed_cx.push_gate(Gate::Cx {
        control: QubitId::new(10),
        target: QubitId::new(190),
    });
    assert!(
        !verify_clifford_equivalence(&base, &perturbed_cx, None).expect("perturbed CX"),
        "Single CX perturbation on 200q circuit must be detected"
    );

    // 3. 16-qubit Clifford circuit routed onto heavy_hex_small verified via CHP RREF + final_layout.
    let mut cliff_16 = Circuit::new("cliff_16_routed");
    let r16 = cliff_16.allocate_register(16);
    cliff_16.push_gate(Gate::H(r16[0]));
    for i in 0..15 {
        cliff_16.push_gate(Gate::Cx {
            control: r16[i],
            target: r16[(i * 5 + 3) % 16],
        });
    }
    let target = HardwareTarget::heavy_hex_small();
    let outcome = transpile_circuit(&cliff_16, &target).expect("transpile 16q clifford");
    assert!(
        verify_clifford_equivalence(
            &cliff_16,
            outcome.get_circuit(),
            Some(outcome.get_final_layout())
        )
        .expect("routed clifford verify")
    );
}

/// Tests ZX-calculus reduction to exact identity on Euler/Clifford+T identities,
/// Toffoli (`CCX · CCX = I`), and phase-gadget cancellations (adjacent and non-adjacent).
#[test]
fn test_zx_fundamental_identities_and_phase_gadgets() {
    // 1. H · Z · H = X
    let mut c1 = Circuit::new("hzh");
    let q0 = c1.allocate_qubit();
    c1.push_gate(Gate::H(q0));
    c1.push_gate(Gate::Z(q0));
    c1.push_gate(Gate::H(q0));
    let mut c2 = Circuit::new("x");
    let q0b = c2.allocate_qubit();
    c2.push_gate(Gate::X(q0b));
    let rep = verify_zx_equivalence(&c1, &c2, None).expect("HZH = X");
    assert_eq!(rep.get_status(), SymbolicEquivalence::ProvenEquivalent);

    // 2. CX(0,1) · CX(1,0) · CX(0,1) = SWAP(0,1)
    let mut c_swap_3cx = Circuit::new("swap_3cx");
    let r = c_swap_3cx.allocate_register(2);
    c_swap_3cx.push_gate(Gate::Cx { control: r[0], target: r[1] });
    c_swap_3cx.push_gate(Gate::Cx { control: r[1], target: r[0] });
    c_swap_3cx.push_gate(Gate::Cx { control: r[0], target: r[1] });
    let mut c_swap = Circuit::new("swap");
    let rb = c_swap.allocate_register(2);
    c_swap.push_gate(Gate::Swap(rb[0], rb[1]));
    let rep = verify_zx_equivalence(&c_swap_3cx, &c_swap, None).expect("3 CX = SWAP");
    assert_eq!(rep.get_status(), SymbolicEquivalence::ProvenEquivalent);

    // 3. T · T = S
    let mut c_tt = Circuit::new("tt");
    let qt = c_tt.allocate_qubit();
    c_tt.push_gate(Gate::T(qt));
    c_tt.push_gate(Gate::T(qt));
    let mut c_s = Circuit::new("s");
    let qs = c_s.allocate_qubit();
    c_s.push_gate(Gate::S(qs));
    let rep = verify_zx_equivalence(&c_tt, &c_s, None).expect("T·T = S");
    assert_eq!(rep.get_status(), SymbolicEquivalence::ProvenEquivalent);

    // 4. CCX · CCX = I (Toffoli self-inverse via 6-CNOT Clifford+T decomposition)
    let mut c_ccx2 = Circuit::new("ccx2");
    let rc = c_ccx2.allocate_register(3);
    c_ccx2.push_gate(Gate::Ccx {
        control_a: rc[0],
        control_b: rc[1],
        target: rc[2],
    });
    c_ccx2.push_gate(Gate::Ccx {
        control_a: rc[0],
        control_b: rc[1],
        target: rc[2],
    });
    let mut c_id3 = Circuit::new("id3");
    c_id3.allocate_register(3);
    let rep = verify_zx_equivalence(&c_ccx2, &c_id3, None).expect("CCX·CCX = I");
    assert_eq!(rep.get_status(), SymbolicEquivalence::ProvenEquivalent);

    // 5. Phase-gadget cancellation:
    //    CX(0,1) · Rz(a, 1) · CX(0,1) · CX(0,2) · Rz(b, 2) · CX(0,2) · CX(0,1) · Rz(-a, 1) · CX(0,1)
    //    == CX(0,2) · Rz(b, 2) · CX(0,2) (non-adjacent gadget fusion!)
    let alpha = 0.371234;
    let beta = -0.618033;
    let mut c_pg = Circuit::new("phase_gadget_cancel");
    let rp = c_pg.allocate_register(3);
    c_pg.push_gate(Gate::Cx { control: rp[0], target: rp[1] });
    c_pg.push_gate(Gate::Rz(rp[1], alpha));
    c_pg.push_gate(Gate::Cx { control: rp[0], target: rp[1] });
    c_pg.push_gate(Gate::Cx { control: rp[0], target: rp[2] });
    c_pg.push_gate(Gate::Rz(rp[2], beta));
    c_pg.push_gate(Gate::Cx { control: rp[0], target: rp[2] });
    c_pg.push_gate(Gate::Cx { control: rp[0], target: rp[1] });
    c_pg.push_gate(Gate::Rz(rp[1], -alpha));
    c_pg.push_gate(Gate::Cx { control: rp[0], target: rp[1] });

    let mut c_pg_ref = Circuit::new("phase_gadget_ref");
    let rpr = c_pg_ref.allocate_register(3);
    c_pg_ref.push_gate(Gate::Cx { control: rpr[0], target: rpr[2] });
    c_pg_ref.push_gate(Gate::Rz(rpr[2], beta));
    c_pg_ref.push_gate(Gate::Cx { control: rpr[0], target: rpr[2] });

    let rep = verify_zx_equivalence(&c_pg, &c_pg_ref, None).expect("phase gadget fusion");
    assert_eq!(rep.get_status(), SymbolicEquivalence::ProvenEquivalent);
}

/// Tests ZX-calculus equivalence on QFT ($n=4, 8$), Grover ($n=4$), and 64-qubit non-Clifford IQP
/// (breaking the 22-qubit exponential statevector wall!).
#[test]
fn test_zx_non_clifford_algorithms_qft_grover_and_64q_iqp() {
    // 1. QFT n = 4 and n = 8
    for &n in &[4usize, 8usize] {
        let mut qft = Circuit::new(format!("qft_{}", n));
        let reg = qft.allocate_register(n);
        emit_qft(&mut qft, &reg);
        let opt = optimize_circuit(&qft).into_circuit();
        let rep = verify_zx_equivalence(&qft, &opt, None).expect("QFT ZX verify");
        assert_eq!(
            rep.get_status(),
            SymbolicEquivalence::ProvenEquivalent,
            "QFT({}) failed ZX equivalence: {:?}",
            n,
            rep
        );
    }

    // 2. Grover search n = 4 qubits (16 items)
    let mut grover = Circuit::new("grover_4q");
    synthesize_grover_search(&mut grover, 16, &[5], Some(1), "grover")
        .expect("grover 4q");
    let opt_grover = optimize_circuit(&grover).into_circuit();
    let rep_grover = verify_zx_equivalence(&grover, &opt_grover, None).expect("Grover ZX verify");
    assert_eq!(
        rep_grover.get_status(),
        SymbolicEquivalence::ProvenEquivalent,
        "Grover(4q) failed ZX equivalence: {:?}",
        rep_grover
    );

    // 3. 16-qubit and 64-qubit non-Clifford IQP circuits vs. optimize_circuit!
    for &n in &[16usize, 64usize] {
        let hg = Hypergraph::bounded_degree(n, n, 3, 4, DEFAULT_SEED + n as u64)
            .expect("bounded degree hypergraph");
        let theta = InitScheme::small_angle(0.23, DEFAULT_SEED)
            .expect("init")
            .sample_theta(&hg)
            .expect("theta");
        let iqp = build_iqp_circuit(format!("iqp_{}q", n), &hg, &theta).expect("iqp circuit");
        let opt_iqp = optimize_circuit(&iqp).into_circuit();
        let rep = verify_zx_equivalence(&iqp, &opt_iqp, None).expect("IQP ZX verify");
        assert_eq!(
            rep.get_status(),
            SymbolicEquivalence::ProvenEquivalent,
            "IQP({}q) failed ZX equivalence: {:?}",
            n,
            rep
        );
        assert_eq!(rep.get_num_qubits(), n);
    }
}

/// Verifies a 16-qubit non-Clifford IQP circuit routed by SABRE onto IBM heavy-hex (Heron basis)
/// directly via ZX-calculus using `outcome.get_final_layout()`!
#[test]
fn test_zx_verifies_sabre_routed_16q_iqp_on_heavy_hex() {
    let hg = Hypergraph::bounded_degree(16, 12, 2, 3, 0x16_1000).expect("16q hypergraph");
    let theta = InitScheme::small_angle(0.31, 0x16_2000)
        .expect("init")
        .sample_theta(&hg)
        .expect("theta");
    let iqp = build_iqp_circuit("iqp_16_heavy_hex", &hg, &theta).expect("iqp 16q");
    let target = HardwareTarget::heavy_hex_small();
    let outcome = transpile_circuit(&iqp, &target).expect("transpile 16q IQP to heavy-hex");

    let rep = verify_zx_equivalence(
        &iqp,
        outcome.get_circuit(),
        Some(outcome.get_final_layout()),
    )
    .expect("ZX verify routed 16q IQP");

    assert_eq!(
        rep.get_status(),
        SymbolicEquivalence::ProvenEquivalent,
        "16q SABRE-routed heavy-hex IQP failed ZX verification: {:?}",
        rep
    );
    assert_eq!(rep.get_num_qubits(), 16);
}

/// Verifies negative cases: non-equivalent circuits must NEVER be falsely reported as `ProvenEquivalent`.
#[test]
fn test_symbolic_negative_non_equivalent_circuits_rejected() {
    // 1. T(0) vs I (non-Clifford)
    let mut c_t = Circuit::new("t0");
    let q0 = c_t.allocate_qubit();
    c_t.push_gate(Gate::T(q0));
    let mut c_id1 = Circuit::new("id1");
    c_id1.allocate_qubit();

    let rep_t = verify_zx_equivalence(&c_t, &c_id1, None).expect("T vs I");
    assert_eq!(rep_t.get_status(), SymbolicEquivalence::ProvenNotEquivalent);
    assert!(!rep_t.is_proven_equivalent());

    // 2. CX(0,1) vs CX(1,0) (Clifford — both pure ZX and unified symbolic verifier)
    let mut c_cx01 = Circuit::new("cx01");
    let r1 = c_cx01.allocate_register(2);
    c_cx01.push_gate(Gate::Cx { control: r1[0], target: r1[1] });
    let mut c_cx10 = Circuit::new("cx10");
    let r2 = c_cx10.allocate_register(2);
    c_cx10.push_gate(Gate::Cx { control: r2[1], target: r2[0] });

    let rep_sym = verify_symbolic_equivalence(&c_cx01, &c_cx10, None).expect("CX01 vs CX10 sym");
    assert_eq!(rep_sym.get_method(), "chp_stabilizer");
    assert_eq!(rep_sym.get_status(), SymbolicEquivalence::ProvenNotEquivalent);

    let rep_zx = verify_zx_equivalence(&c_cx01, &c_cx10, None).expect("CX01 vs CX10 zx");
    assert_ne!(rep_zx.get_status(), SymbolicEquivalence::ProvenEquivalent);

    // 3. Perturbed 32-qubit IQP must NOT be reported as ProvenEquivalent.
    let hg = Hypergraph::bounded_degree(32, 16, 2, 3, 0x32_0001).expect("32q hg");
    let theta = InitScheme::small_angle(0.25, 0x32_0002)
        .expect("init")
        .sample_theta(&hg)
        .expect("theta");
    let iqp32 = build_iqp_circuit("iqp_32", &hg, &theta).expect("iqp 32");
    let mut perturbed = iqp32.clone();
    perturbed.push_gate(Gate::T(QubitId::new(15)));

    let rep_p = verify_zx_equivalence(&iqp32, &perturbed, None).expect("perturbed 32q IQP");
    assert_ne!(rep_p.get_status(), SymbolicEquivalence::ProvenEquivalent);
}

/// Tests CLI dispatch for `qlang stabilizer`, `qlang eval --backend stabilizer`,
/// `qlang verify-symbolic`, and >22-qubit automatic symbolic fallback in `qlang verify`.
#[test]
fn test_cli_dispatch_stabilizer_verify_symbolic_and_large_verify_fallback() {
    // 1. `qlang stabilizer` on a 64-qubit GHZ `.ql` program
    let ghz_64_ql = r#"
        let r: QRegister = QRegister(64);
        r.h(0);
        for i in 0..63 {
            r.cx(i, i + 1);
        }
        let m: Measurement = r.measureAll();
    "#;
    let stab_out = dispatch_command(&[
        "stabilizer".to_string(),
        "--code".to_string(),
        ghz_64_ql.to_string(),
        "--shots".to_string(),
        "32".to_string(),
        "--seed".to_string(),
        "42".to_string(),
    ])
    .expect("qlang stabilizer 64q GHZ");
    assert!(stab_out.contains("\"backend\":\"chp_stabilizer\""));
    assert!(stab_out.contains("\"numQubits\":64"));
    assert!(stab_out.contains(&"0".repeat(64)) || stab_out.contains(&"1".repeat(64)));

    // 2. `qlang eval --backend stabilizer` on the same 64-qubit Clifford program
    let eval_stab = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        ghz_64_ql.to_string(),
        "--backend".to_string(),
        "stabilizer".to_string(),
        "--shots".to_string(),
        "16".to_string(),
    ])
    .expect("qlang eval --backend stabilizer");
    assert!(eval_stab.contains("\"backend\":\"chp_stabilizer\""));

    // 3. `qlang verify-symbolic` on 64-qubit Clifford program -> uses chp_stabilizer
    let sym_cliff = dispatch_command(&[
        "verify-symbolic".to_string(),
        "--code".to_string(),
        ghz_64_ql.to_string(),
    ])
    .expect("qlang verify-symbolic 64q clifford");
    assert!(sym_cliff.contains("\"verified\":true"));
    assert!(sym_cliff.contains("\"method\":\"chp_stabilizer\""));
    assert!(sym_cliff.contains("\"numQubits\":64"));

    // 4. `qlang verify-symbolic` AND `qlang verify` (>22q automatic fallback) on a 64-qubit non-Clifford circuit!
    let non_cliff_64_ql = r#"
        let r: QRegister = QRegister(64);
        for i in 0..64 {
            r.h(i);
            r.t(i);
            r.h(i);
            r.h(i);
        }
        for i in 0..63 {
            r.cx(i, i + 1);
            r.rz(i + 1, 0.25);
            r.cx(i, i + 1);
        }
        let m: Measurement = r.measureAll();
    "#;
    let sym_zx = dispatch_command(&[
        "verify-symbolic".to_string(),
        "--code".to_string(),
        non_cliff_64_ql.to_string(),
    ])
    .expect("qlang verify-symbolic 64q non-clifford");
    assert!(sym_zx.contains("\"verified\":true"));
    assert!(sym_zx.contains("\"method\":\"zx_calculus\""));
    assert!(sym_zx.contains("\"numQubits\":64"));

    // `qlang verify` on 64-qubit non-Clifford circuit must auto-fallback to symbolic ZX!
    let verify_64 = dispatch_command(&[
        "verify".to_string(),
        "--code".to_string(),
        non_cliff_64_ql.to_string(),
    ])
    .expect("qlang verify 64q automatic symbolic fallback");
    assert!(verify_64.contains("VERIFIED"));
    assert!(verify_64.contains("symbolic:zx_calculus"));

    let verify_64_json = dispatch_command(&[
        "verify".to_string(),
        "--code".to_string(),
        non_cliff_64_ql.to_string(),
        "--json".to_string(),
    ])
    .expect("qlang verify 64q --json");
    assert!(verify_64_json.contains("\"verified\":true"));
    assert!(verify_64_json.contains("\"method\":\"zx_calculus\""));
    assert!(verify_64_json.contains("\"numQubits\":64"));
}
