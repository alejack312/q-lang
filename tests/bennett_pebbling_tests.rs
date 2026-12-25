//! End-to-end tests for Milestone 6: Bennett Pebble-Game Uncomputation Optimization
//! and Physical Ancilla Qubit Recycling.
//!
//! Verifies:
//! 1. Physical ancilla qubit recycling in `.ql` loops and sequential `mfree`/`qfree` calls
//!    (`SpaceOptimal`: 5 qubits vs `GateOptimal`: 10 qubits, fidelity = 1.0, ancillas in $|0\rangle$).
//! 2. Lazy deferred uncomputation under `GateOptimal` (zero redundant recomputation on nested
//!    `qfree` calls, plus dependency-mutation flush soundness and scratch-pinning soundness).
//! 3. Space–time Pareto frontier on 4-, 6-, and 8-step reversible chains across `GateOptimal`,
//!    `Balanced(K)`, and `SpaceOptimal`, verifying exact statevector equivalence on $|++\dots+\rangle$
//!    and strict satisfaction of all reversible pebbling invariants.
//! 4. Binary tree (SAT-style `(a & b) & (c & d)` and 7-node depth-3 tree) and diamond DAG pebbling.
//! 5. Descriptive error rejection of impossible ancilla budgets (`Balanced(1)` on depth-4 chain, etc.).
//! 6. `CompileOptions`, `compile_source_with_options`, `--uncompute-strategy`, and `qlang pebble`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::desugar::pebble::{
    verify_pebble_schedule, PebbleAction, PebbleDag, PebbleNode, UncomputeStrategy,
};
use q_lang::dispatch::dispatch_command;
use q_lang::ir::circuit::{Circuit, Gate, QubitId};
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::simulator::statevector::Statevector;
use q_lang::{
    compile_and_run_with_options, compile_and_verify_with_options, compile_source_with_options,
    CompileOptions,
};

/// Numerical tolerance for amplitude, probability, fidelity, and purity assertions.
const EPS: f64 = 1e-10;

/// Extracts the normalized reduced pure statevector on `system_qubits` assuming all remaining
/// ancilla qubits are in $|0\rangle$, asserting that zero probability mass leaks into ancilla $|1\rangle$.
///
/// @param sv Full pure `Statevector` including system and ancilla qubits.
/// @param system_qubits Ordered slice of system `QubitId`s.
/// @return Reduced amplitude vector of length $2^{|\text{system\_qubits}|}$.
fn extract_clean_subsystem_ket(sv: &Statevector, system_qubits: &[QubitId]) -> Vec<Complex> {
    let sub_dim = 1usize << system_qubits.len();
    let amps = sv.get_amplitudes();
    let mut sys_mask = 0usize;
    for q in system_qubits {
        sys_mask |= 1usize << q.get_index();
    }

    let mut leak_prob = 0.0;
    let mut ket = vec![Complex::ZERO; sub_dim];
    for (basis, &amp) in amps.iter().enumerate() {
        if (basis & !sys_mask) != 0 {
            leak_prob += amp.norm_sq();
        } else {
            let mut sub_idx = 0usize;
            for (bit, q) in system_qubits.iter().enumerate() {
                if ((basis >> q.get_index()) & 1) != 0 {
                    sub_idx |= 1usize << bit;
                }
            }
            ket[sub_idx] = amp;
        }
    }
    assert!(
        leak_prob < EPS,
        "Ancilla leakage detected: probability mass {} outside |0...0>",
        leak_prob
    );
    ket
}

/// Computes pure-state fidelity $|\langle \psi | \phi \rangle|^2$ between two equal-length kets.
///
/// @param a First statevector ket.
/// @param b Second statevector ket.
/// @return Fidelity in `[0, 1]`.
fn ket_fidelity(a: &[Complex], b: &[Complex]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut overlap = Complex::ZERO;
    for (&x, &y) in a.iter().zip(b.iter()) {
        overlap = overlap + x.conj() * y;
    }
    overlap.norm_sq()
}

/// Builds an `N`-step nonlinear reversible Toffoli/CNOT chain DAG over 3 input qubits `(q0, q1, q2)`
/// computing a sequence of intermediate values `y_0 -> y_1 -> ... -> y_{N-1}` into logical qubit IDs
/// `q3 .. q_{3 + N}`, where node `N - 1` writes to pre-allocated output qubit `q3` (or logical target).
///
/// @param num_steps Number of steps $N \ge 2$ in the chain.
/// @return `(PebbleDag, input_qubits, output_logical_qubit)`.
fn build_reversible_chain_dag(num_steps: usize) -> (PebbleDag, [QubitId; 3], QubitId) {
    let in0 = QubitId::new(0);
    let in1 = QubitId::new(1);
    let in2 = QubitId::new(2);
    let out_q = QubitId::new(3);

    // Logical ancilla IDs start at 4..4+(num_steps-1); final output targets pre-allocated q3.
    let mut nodes = Vec::with_capacity(num_steps);
    for step in 0..num_steps {
        let target = if step + 1 == num_steps {
            out_q
        } else {
            QubitId::new(4 + step)
        };
        let (deps, compute_gates) = if step == 0 {
            (
                Vec::new(),
                vec![Gate::Ccx {
                    control_a: in0,
                    control_b: in1,
                    target,
                }],
            )
        } else {
            let prev_q = QubitId::new(4 + step - 1);
            let ctrl_input = match step % 3 {
                0 => in0,
                1 => in2,
                _ => in1,
            };
            // Alternate Toffoli and CNOT+X steps so every layer depends nontrivially on prev_q.
            let gates = if step % 2 == 1 {
                vec![
                    Gate::Ccx {
                        control_a: prev_q,
                        control_b: ctrl_input,
                        target,
                    },
                    Gate::Cx {
                        control: in0,
                        target,
                    },
                ]
            } else {
                vec![
                    Gate::X(target),
                    Gate::Ccx {
                        control_a: prev_q,
                        control_b: ctrl_input,
                        target,
                    },
                ]
            };
            (vec![step - 1], gates)
        };
        nodes.push(PebbleNode::new(step, compute_gates, deps, vec![target]));
    }
    let dag = PebbleDag::new(nodes).expect("chain DAG should be valid");
    (dag, [in0, in1, in2], out_q)
}

/// Evaluates the exact classical truth value of the `N`-step reversible chain from
/// `build_reversible_chain_dag` on input bits `(a, b, c)` for independent oracle verification.
///
/// @param num_steps Number of steps $N \ge 2$.
/// @param a Input bit 0.
/// @param b Input bit 1.
/// @param c Input bit 2.
/// @return Expected output bit `0` or `1`.
fn expected_chain_output(num_steps: usize, a: u8, b: u8, c: u8) -> u8 {
    let mut prev = a & b;
    for step in 1..num_steps {
        let ctrl_input = match step % 3 {
            0 => a,
            1 => c,
            _ => b,
        };
        prev = if step % 2 == 1 {
            (prev & ctrl_input) ^ a
        } else {
            1 ^ (prev & ctrl_input)
        };
    }
    prev
}

/// Verifies physical ancilla qubit recycling in a `.ql` loop calling an `mfree` ancilla-using
/// oracle 6 times on a 4-qubit register:
/// - `SpaceOptimal` uses **5 total qubits** (4 data + 1 recycled ancilla) vs **10** under `GateOptimal`.
/// - Exact statevector fidelity = 1.0 on the 4 data qubits with all ancillas strictly in $|0\rangle$.
#[test]
fn test_ql_loop_physical_ancilla_recycling_5_vs_10_qubits() {
    let source = r#"
        mfree circuit phaseFlipAnd(const a: Qubit, const b: Qubit) {
            let tmp: Qubit = Qubit();
            ccx(a, b, tmp);
            tmp.z();
        }

        let reg: QRegister = QRegister(4);
        for (let i = 0; i < 4; i++) {
            reg[i].h();
        }

        // 6 sequential calls to a 1-ancilla mfree oracle across pairs of the 4-qubit register.
        for (let k = 0; k < 6; k++) {
            let u: Int = k % 4;
            let v: Int = (k + 1) % 4;
            phaseFlipAnd(reg[u], reg[v]);
        }
    "#;

    let (space_out, space_fid) = compile_and_verify_with_options(
        "loop_space",
        source,
        &CompileOptions::new(UncomputeStrategy::SpaceOptimal),
    )
    .expect("SpaceOptimal should compile and verify");
    assert!((space_fid - 1.0).abs() < EPS);

    let (gate_out, gate_fid) = compile_and_verify_with_options(
        "loop_gate",
        source,
        &CompileOptions::new(UncomputeStrategy::GateOptimal),
    )
    .expect("GateOptimal should compile and verify");
    assert!((gate_fid - 1.0).abs() < EPS);

    let space_circ = space_out.get_optimized_circuit();
    let gate_circ = gate_out.get_optimized_circuit();

    // 4 data qubits + 1 recycled ancilla = 5 qubits vs 4 + 6 = 10 qubits without recycling!
    assert_eq!(
        space_circ.get_num_qubits(),
        5,
        "SpaceOptimal must recycle the single ancilla across all 6 loop calls (expected 5 qubits)"
    );
    assert_eq!(
        gate_circ.get_num_qubits(),
        10,
        "GateOptimal without recycling must allocate 6 distinct ancillas (expected 10 qubits)"
    );
    assert_eq!(space_circ.get_uncomputed_ancillas(), &[QubitId::new(4)]);
    assert_eq!(gate_circ.get_uncomputed_ancillas().len(), 6);

    let sv_space = Statevector::simulate(space_circ).expect("simulate SpaceOptimal");
    let sv_gate = Statevector::simulate(gate_circ).expect("simulate GateOptimal");

    let data_qubits = [
        QubitId::new(0),
        QubitId::new(1),
        QubitId::new(2),
        QubitId::new(3),
    ];
    let ket_space = extract_clean_subsystem_ket(&sv_space, &data_qubits);
    let ket_gate = extract_clean_subsystem_ket(&sv_gate, &data_qubits);

    let fid = ket_fidelity(&ket_space, &ket_gate);
    assert!(
        (fid - 1.0).abs() < EPS,
        "SpaceOptimal and GateOptimal must yield identical data statevectors, fidelity = {}",
        fid
    );

    // Explicitly verify the single recycled ancilla q[4] is strictly in |0>.
    let anc_probs = sv_space.get_marginal_probabilities(&[QubitId::new(4)]);
    assert!((anc_probs[0] - 1.0).abs() < EPS);
    assert!(anc_probs[1].abs() < EPS);
}

/// Verifies lazy `GateOptimal` deferred uncomputation on nested `qfree` circuits (zero redundant
/// recomputation vs `SpaceOptimal`), dependency-mutation flushing soundness, and scratch pinning
/// when returning a sibling ancilla.
#[test]
fn test_gate_optimal_lazy_deferral_and_soundness_edge_cases() {
    // 1. Nested qfree calls inside mfree: GateOptimal avoids recomputing inner ancillas!
    let nested_source = r#"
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

    let space_comp = compile_source_with_options(
        "nested_space",
        nested_source,
        &CompileOptions::new(UncomputeStrategy::SpaceOptimal),
    )
    .expect("SpaceOptimal nested");
    let gate_comp = compile_source_with_options(
        "nested_gate",
        nested_source,
        &CompileOptions::new(UncomputeStrategy::GateOptimal),
    )
    .expect("GateOptimal nested");

    // SpaceOptimal recomputes inner1 & inner2 when uncomputing tmp1 & tmp2 (13 unopt gates + 3 H = 16).
    // GateOptimal defers inner1 & inner2 to the outer mfree boundary (9 unopt gates + 3 H = 12).
    assert!(
        gate_comp.get_unoptimized_circuit().get_gates().len()
            < space_comp.get_unoptimized_circuit().get_gates().len(),
        "GateOptimal ({} gates) must emit strictly fewer gates than SpaceOptimal ({} gates) on nested qfree calls",
        gate_comp.get_unoptimized_circuit().get_gates().len(),
        space_comp.get_unoptimized_circuit().get_gates().len()
    );

    let sv_space = Statevector::simulate(space_comp.get_optimized_circuit()).expect("sim space");
    let sv_gate = Statevector::simulate(gate_comp.get_optimized_circuit()).expect("sim gate");
    let data = [QubitId::new(0), QubitId::new(1), QubitId::new(2)];
    let fid = ket_fidelity(
        &extract_clean_subsystem_ket(&sv_space, &data),
        &extract_clean_subsystem_ket(&sv_gate, &data),
    );
    assert!((fid - 1.0).abs() < EPS);

    // 2. Dependency mutation after qfree call inside mfree: GateOptimal must flush safely!
    let mutate_after_source = r#"
        qfree circuit andOracle(const a: Qubit, const b: Qubit, target: Qubit) {
            let inner: Qubit = Qubit();
            ccx(a, b, inner);
            cx(inner, target);
        }

        mfree circuit mutateAfter(a: Qubit, const b: Qubit, out: Qubit) {
            andOracle(a, b, out);
            a.x();
        }

        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        let out: Qubit = Qubit();
        a.h();
        b.h();
        mutateAfter(a, b, out);
    "#;

    let (mut_space, _) = compile_and_verify_with_options(
        "mut_space",
        mutate_after_source,
        &CompileOptions::new(UncomputeStrategy::SpaceOptimal),
    )
    .expect("mut_space");
    let (mut_gate, _) = compile_and_verify_with_options(
        "mut_gate",
        mutate_after_source,
        &CompileOptions::new(UncomputeStrategy::GateOptimal),
    )
    .expect("mut_gate");
    let sv_ms = Statevector::simulate(mut_space.get_optimized_circuit()).expect("sim mut space");
    let sv_mg = Statevector::simulate(mut_gate.get_optimized_circuit()).expect("sim mut gate");
    let sys3 = [QubitId::new(0), QubitId::new(1), QubitId::new(2)];
    let fid_mut = ket_fidelity(
        &extract_clean_subsystem_ket(&sv_ms, &sys3),
        &extract_clean_subsystem_ket(&sv_mg, &sys3),
    );
    assert!(
        (fid_mut - 1.0).abs() < EPS,
        "GateOptimal must flush deferred ancillas before mutating dependencies (fid = {})",
        fid_mut
    );

    // 3. Returning a sibling ancilla after an inner qfree call: scratch pinning prevents aliasing!
    let sibling_return_source = r#"
        qfree circuit andOracle(const a: Qubit, const b: Qubit, target: Qubit) {
            let inner: Qubit = Qubit();
            ccx(a, b, inner);
            cx(inner, target);
        }

        qfree circuit trickyReturn(const a: Qubit, const b: Qubit, const c: Qubit): Qubit {
            let tmp1: Qubit = Qubit();
            andOracle(a, b, tmp1);
            let tmp2: Qubit = Qubit();
            ccx(tmp1, c, tmp2);
            return tmp2;
        }

        let a: Qubit = Qubit();
        let b: Qubit = Qubit();
        let c: Qubit = Qubit();
        a.h();
        b.h();
        c.h();
        let out: Qubit = trickyReturn(a, b, c);
    "#;

    let (ret_comp, ret_fid) = compile_and_verify_with_options(
        "tricky_return",
        sibling_return_source,
        &CompileOptions::new(UncomputeStrategy::SpaceOptimal),
    )
    .expect("trickyReturn should compile");
    assert!((ret_fid - 1.0).abs() < EPS);
    let ret_circ = ret_comp.get_optimized_circuit();
    let sv_ret = Statevector::simulate(ret_circ).expect("sim trickyReturn");
    for &anc in ret_circ.get_uncomputed_ancillas() {
        let p = sv_ret.get_marginal_probabilities(&[anc]);
        assert!(
            (p[0] - 1.0).abs() < EPS,
            "Uncomputed ancilla {} leaked in trickyReturn: P(0)={}",
            anc,
            p[0]
        );
    }
    // Check exact truth table for (a, b, c) -> out = a & b & c.
    let out_q = (3..ret_circ.get_num_qubits())
        .map(QubitId::new)
        .find(|q| !ret_circ.get_uncomputed_ancillas().contains(q))
        .expect("returned qubit must not be marked uncomputed");
    let ket_ret =
        extract_clean_subsystem_ket(&sv_ret, &[QubitId::new(0), QubitId::new(1), QubitId::new(2), out_q]);
    let norm = (8.0_f64).sqrt().recip();
    for x in 0..8usize {
        let expected_bit = (x & 1) & ((x >> 1) & 1) & ((x >> 2) & 1);
        let idx = x | (expected_bit << 3);
        assert!(
            (ket_ret[idx].get_re() - norm).abs() < EPS,
            "trickyReturn truth table mismatch at x={:03b}",
            x
        );
    }
}

/// Verifies the full space–time Pareto frontier on 4-, 6-, and 8-step reversible chains:
/// - Checks every strategy (`GateOptimal`, `Balanced(4)`, `Balanced(3)`, `SpaceOptimal`) against
///   all reversible pebbling invariants (`verify_pebble_schedule`).
/// - Emits circuits with `emit_with_recycling` and simulates on $|+++\rangle$, verifying exact
///   statevector equivalence (fidelity = 1.0), exact classical truth table, and zero ancilla leakage.
/// - Confirms strict space–time monotonicity across the Pareto frontier.
#[test]
fn test_space_time_frontier_on_4_6_8_step_reversible_chains() {
    // 1. 8-step reversible chain: compare GateOptimal, Balanced(5), Balanced(4), Balanced(3), SpaceOptimal.
    let (dag8, inputs8, out8) = build_reversible_chain_dag(8);
    let strategies8 = [
        UncomputeStrategy::GateOptimal,
        UncomputeStrategy::Balanced(5),
        UncomputeStrategy::Balanced(4),
        UncomputeStrategy::Balanced(3),
        UncomputeStrategy::SpaceOptimal,
    ];

    let mut reference_ket: Option<Vec<Complex>> = None;
    let mut frontier_metrics: Vec<(UncomputeStrategy, usize, usize, usize)> = Vec::new();

    for strategy in strategies8 {
        let schedule = dag8
            .solve_for_dag(strategy)
            .unwrap_or_else(|e| panic!("8-step chain failed for {:?}: {}", strategy, e));

        let budget_limit = match strategy {
            UncomputeStrategy::Balanced(k) => Some(k),
            _ => None,
        };
        let verified_peak = verify_pebble_schedule(&dag8, schedule.get_actions(), budget_limit)
            .expect("schedule must satisfy all reversible pebbling invariants");
        assert_eq!(verified_peak, schedule.get_peak_ancillas());

        // Build full quantum circuit starting from |+++> on (q0, q1, q2) and |0> on out (q3).
        let mut circuit = Circuit::new(format!("chain8_{}", strategy.get_name()));
        let reg_in = circuit.allocate_register(3);
        let phys_out = circuit.allocate_qubit();
        assert_eq!(phys_out, out8);
        for &q in &reg_in {
            circuit.push_gate(Gate::H(q));
        }

        let emission = schedule
            .emit_with_recycling(&dag8, &mut circuit)
            .expect("emit_with_recycling must succeed");
        assert_eq!(emission.get_output_qubits(7), Some(&[out8][..]));
        assert_eq!(
            emission.get_peak_physical_ancillas(),
            schedule.get_peak_ancillas()
        );
        assert_eq!(
            circuit.get_num_qubits(),
            4 + schedule.get_peak_ancillas(),
            "Total physical qubits must equal 3 inputs + 1 output + peak_ancillas"
        );

        let sv = Statevector::simulate(&circuit).expect("simulate 8-step chain");
        let sys_qubits = [inputs8[0], inputs8[1], inputs8[2], out8];
        let ket = extract_clean_subsystem_ket(&sv, &sys_qubits);

        // Verify exact truth table across all 8 input states.
        let norm = (8.0_f64).sqrt().recip();
        for x in 0..8usize {
            let a = (x & 1) as u8;
            let b = ((x >> 1) & 1) as u8;
            let c = ((x >> 2) & 1) as u8;
            let exp_out = expected_chain_output(8, a, b, c) as usize;
            let good = x | (exp_out << 3);
            let bad = x | ((exp_out ^ 1) << 3);
            assert!(
                (ket[good].get_re() - norm).abs() < EPS && ket[good].get_im().abs() < EPS,
                "8-step chain ({:?}) truth table mismatch at {:03b}",
                strategy,
                x
            );
            assert!(ket[bad].norm_sq() < EPS);
        }

        // Verify every recycled ancilla is strictly in |0>.
        for &anc in emission.get_ancilla_qubits() {
            let p = sv.get_marginal_probabilities(&[anc]);
            assert!((p[0] - 1.0).abs() < EPS);
        }

        if let Some(ref ref_ket) = reference_ket {
            let fid = ket_fidelity(ref_ket, &ket);
            assert!(
                (fid - 1.0).abs() < EPS,
                "Strategy {:?} diverged from GateOptimal (fidelity = {})",
                strategy,
                fid
            );
        } else {
            reference_ket = Some(ket);
        }

        frontier_metrics.push((
            strategy,
            schedule.get_peak_ancillas(),
            schedule.get_total_steps(),
            emission.get_total_gates_emitted(),
        ));
    }

    // Verify exact Pareto frontier numbers on the 8-step chain:
    // GateOptimal: 7 ancillas, 15 steps
    // Balanced(5): 5 ancillas, 19 steps
    // Balanced(4): 4 ancillas, 21 steps
    // Balanced(3): 3 ancillas, 27 steps
    // SpaceOptimal: 3 ancillas, 27 steps
    assert_eq!(frontier_metrics[0].1, 7);
    assert_eq!(frontier_metrics[0].2, 15);
    assert_eq!(frontier_metrics[1].1, 5);
    assert_eq!(frontier_metrics[1].2, 19);
    assert_eq!(frontier_metrics[2].1, 4);
    assert_eq!(frontier_metrics[2].2, 21);
    assert_eq!(frontier_metrics[3].1, 3);
    assert_eq!(frontier_metrics[3].2, 27);
    assert_eq!(frontier_metrics[4].1, 3);
    assert_eq!(frontier_metrics[4].2, 27);

    // Strictly monotone tradeoff: fewer ancillas => more total gates/steps.
    assert!(frontier_metrics[0].1 > frontier_metrics[1].1);
    assert!(frontier_metrics[1].1 > frontier_metrics[2].1);
    assert!(frontier_metrics[2].1 > frontier_metrics[3].1);
    assert!(frontier_metrics[0].3 < frontier_metrics[1].3);
    assert!(frontier_metrics[1].3 < frontier_metrics[2].3);
    assert!(frontier_metrics[2].3 < frontier_metrics[3].3);

    // 2. Verify 4-step and 6-step chains similarly.
    for (n, min_k, mid_k) in [(4usize, 2usize, 3usize), (6usize, 3usize, 4usize)] {
        let (dag, ins, out_q) = build_reversible_chain_dag(n);
        let gate_sched = dag.solve_for_dag(UncomputeStrategy::GateOptimal).unwrap();
        let mid_sched = dag.solve_for_dag(UncomputeStrategy::Balanced(mid_k)).unwrap();
        let space_sched = dag.solve_for_dag(UncomputeStrategy::SpaceOptimal).unwrap();

        assert_eq!(gate_sched.get_peak_ancillas(), n - 1);
        assert_eq!(gate_sched.get_total_steps(), 2 * n - 1);
        assert!(mid_sched.get_peak_ancillas() <= mid_k);
        assert_eq!(space_sched.get_peak_ancillas(), min_k);
        assert!(gate_sched.get_total_steps() <= mid_sched.get_total_steps());
        assert!(mid_sched.get_total_steps() <= space_sched.get_total_steps());

        let mut c_gate = Circuit::new(format!("chain{}_gate", n));
        let mut c_space = Circuit::new(format!("chain{}_space", n));
        for c in [&mut c_gate, &mut c_space] {
            let r = c.allocate_register(3);
            let _ = c.allocate_qubit();
            for q in r {
                c.push_gate(Gate::H(q));
            }
        }
        gate_sched.emit_with_recycling(&dag, &mut c_gate).unwrap();
        space_sched.emit_with_recycling(&dag, &mut c_space).unwrap();
        let sv_g = Statevector::simulate(&c_gate).unwrap();
        let sv_s = Statevector::simulate(&c_space).unwrap();
        let sys = [ins[0], ins[1], ins[2], out_q];
        let fid = ket_fidelity(
            &extract_clean_subsystem_ket(&sv_g, &sys),
            &extract_clean_subsystem_ket(&sv_s, &sys),
        );
        assert!((fid - 1.0).abs() < EPS);
    }

    // 3. Verify PebbleDag::solve_bennett directly on chains of length 1, 2, 4, 8, 16.
    for (steps, budget) in [(1, 1), (2, 1), (4, 2), (8, 3), (16, 4)] {
        let actions = PebbleDag::solve_bennett(steps, budget)
            .unwrap_or_else(|e| panic!("solve_bennett({}, {}) failed: {}", steps, budget, e));
        let chain = PebbleDag::linear_chain(steps).unwrap();
        let peak = verify_pebble_schedule(&chain, &actions, Some(budget)).unwrap();
        assert!(peak <= budget);
        assert!(actions.contains(&PebbleAction::Compute(steps - 1)));
    }
}

/// Verifies Bennett/topological pebbling on a SAT-style binary tree DAG `(a & b) & (c & d)`
/// on $|++++\rangle$, a deeper 7-node binary tree showing space reduction, and a diamond DAG
/// with a shared intermediate dependency.
#[test]
fn test_tree_and_diamond_dag_pebbling() {
    // 1. SAT-style tree: n0 = a & b, n1 = c & d, out = n0 & n1 on |++++>.
    let a = QubitId::new(0);
    let b = QubitId::new(1);
    let c = QubitId::new(2);
    let d = QubitId::new(3);
    let out = QubitId::new(4);
    let t0 = QubitId::new(5);
    let t1 = QubitId::new(6);

    let sat_tree = PebbleDag::new(vec![
        PebbleNode::new(
            0,
            vec![Gate::Ccx {
                control_a: a,
                control_b: b,
                target: t0,
            }],
            vec![],
            vec![t0],
        ),
        PebbleNode::new(
            1,
            vec![Gate::Ccx {
                control_a: c,
                control_b: d,
                target: t1,
            }],
            vec![],
            vec![t1],
        ),
        PebbleNode::new(
            2,
            vec![Gate::Ccx {
                control_a: t0,
                control_b: t1,
                target: out,
            }],
            vec![0, 1],
            vec![out],
        ),
    ])
    .expect("SAT tree DAG should be valid");

    for strategy in [
        UncomputeStrategy::GateOptimal,
        UncomputeStrategy::Balanced(2),
        UncomputeStrategy::SpaceOptimal,
    ] {
        let sched = sat_tree.solve_for_dag(strategy).expect("SAT tree schedule");
        assert_eq!(sched.get_peak_ancillas(), 2);

        let mut circuit = Circuit::new(format!("sat_tree_{}", strategy.get_name()));
        let inputs = circuit.allocate_register(4);
        let phys_out = circuit.allocate_qubit();
        assert_eq!(phys_out, out);
        for &q in &inputs {
            circuit.push_gate(Gate::H(q));
        }
        let em = sched.emit_with_recycling(&sat_tree, &mut circuit).unwrap();
        assert_eq!(circuit.get_num_qubits(), 7);

        let sv = Statevector::simulate(&circuit).unwrap();
        let ket = extract_clean_subsystem_ket(&sv, &[a, b, c, d, out]);
        let norm = (16.0_f64).sqrt().recip();
        for x in 0..16usize {
            let expected_bit = usize::from(x == 15);
            let idx = x | (expected_bit << 4);
            assert!(
                (ket[idx].get_re() - norm).abs() < EPS,
                "SAT tree ({:?}) mismatch at input {:04b}",
                strategy,
                x
            );
        }
        for &anc in em.get_ancilla_qubits() {
            assert!((sv.get_marginal_probabilities(&[anc])[0] - 1.0).abs() < EPS);
        }
    }

    // 2. Deeper 7-node binary tree: ((n0 & n1) -> n2), ((n3 & n4) -> n5), (n2 & n5 -> out6).
    // GateOptimal uses 6 ancillas; SpaceOptimal uses only 4 ancillas (recycling n0, n1 for n3, n4!).
    let deep_tree = PebbleDag::new(vec![
        PebbleNode::new(0, vec![], vec![], vec![QubitId::new(10)]),
        PebbleNode::new(1, vec![], vec![], vec![QubitId::new(11)]),
        PebbleNode::new(2, vec![], vec![0, 1], vec![QubitId::new(12)]),
        PebbleNode::new(3, vec![], vec![], vec![QubitId::new(13)]),
        PebbleNode::new(4, vec![], vec![], vec![QubitId::new(14)]),
        PebbleNode::new(5, vec![], vec![3, 4], vec![QubitId::new(15)]),
        PebbleNode::new(6, vec![], vec![2, 5], vec![QubitId::new(16)]),
    ])
    .expect("deep binary tree");

    let dt_gate = deep_tree.solve_for_dag(UncomputeStrategy::GateOptimal).unwrap();
    let dt_space = deep_tree.solve_for_dag(UncomputeStrategy::SpaceOptimal).unwrap();
    assert_eq!(dt_gate.get_peak_ancillas(), 6);
    assert_eq!(dt_space.get_peak_ancillas(), 4);
    assert!(dt_space.get_total_steps() > dt_gate.get_total_steps());

    // 3. Diamond DAG with shared ancestor chain:
    // n0 = a & b, n1 = n0 ^ c, n2 = n1 & a, n3 = n1 ^ d, out4 = n2 & n3 on |++++>.
    let d_t0 = QubitId::new(5);
    let d_t1 = QubitId::new(6);
    let d_t2 = QubitId::new(7);
    let d_t3 = QubitId::new(8);
    let diamond = PebbleDag::new(vec![
        PebbleNode::new(
            0,
            vec![Gate::Ccx {
                control_a: a,
                control_b: b,
                target: d_t0,
            }],
            vec![],
            vec![d_t0],
        ),
        PebbleNode::new(
            1,
            vec![
                Gate::Cx {
                    control: d_t0,
                    target: d_t1,
                },
                Gate::Cx {
                    control: c,
                    target: d_t1,
                },
            ],
            vec![0],
            vec![d_t1],
        ),
        PebbleNode::new(
            2,
            vec![Gate::Ccx {
                control_a: d_t1,
                control_b: a,
                target: d_t2,
            }],
            vec![1],
            vec![d_t2],
        ),
        PebbleNode::new(
            3,
            vec![
                Gate::Cx {
                    control: d_t1,
                    target: d_t3,
                },
                Gate::Cx {
                    control: d,
                    target: d_t3,
                },
            ],
            vec![1],
            vec![d_t3],
        ),
        PebbleNode::new(
            4,
            vec![Gate::Ccx {
                control_a: d_t2,
                control_b: d_t3,
                target: out,
            }],
            vec![2, 3],
            vec![out],
        ),
    ])
    .expect("diamond DAG should be valid");

    let dia_gate = diamond.solve_for_dag(UncomputeStrategy::GateOptimal).unwrap();
    let dia_space = diamond.solve_for_dag(UncomputeStrategy::SpaceOptimal).unwrap();
    assert_eq!(dia_gate.get_peak_ancillas(), 4);
    assert_eq!(
        dia_space.get_peak_ancillas(),
        3,
        "SpaceOptimal must uncompute n0 after n1, needing only 3 ancillas for the diamond"
    );

    let mut c_dia_g = Circuit::new("diamond_gate");
    let mut c_dia_s = Circuit::new("diamond_space");
    for circ in [&mut c_dia_g, &mut c_dia_s] {
        let r = circ.allocate_register(4);
        let _ = circ.allocate_qubit();
        for q in r {
            circ.push_gate(Gate::H(q));
        }
    }
    dia_gate.emit_with_recycling(&diamond, &mut c_dia_g).unwrap();
    dia_space.emit_with_recycling(&diamond, &mut c_dia_s).unwrap();
    assert_eq!(c_dia_g.get_num_qubits(), 9);
    assert_eq!(c_dia_s.get_num_qubits(), 8);

    let sv_dg = Statevector::simulate(&c_dia_g).unwrap();
    let sv_ds = Statevector::simulate(&c_dia_s).unwrap();
    let ket_dg = extract_clean_subsystem_ket(&sv_dg, &[a, b, c, d, out]);
    let ket_ds = extract_clean_subsystem_ket(&sv_ds, &[a, b, c, d, out]);
    assert!((ket_fidelity(&ket_dg, &ket_ds) - 1.0).abs() < EPS);

    // Check exact diamond truth table across all 16 inputs.
    let norm = (16.0_f64).sqrt().recip();
    for x in 0..16usize {
        let ab = (x & 1) & ((x >> 1) & 1);
        let n1 = ab ^ ((x >> 2) & 1);
        let n2 = n1 & (x & 1);
        let n3 = n1 ^ ((x >> 3) & 1);
        let exp = n2 & n3;
        let idx = x | (exp << 4);
        assert!(
            (ket_ds[idx].get_re() - norm).abs() < EPS,
            "Diamond truth table mismatch at {:04b}",
            x
        );
    }
}

/// Verifies that impossible ancilla budgets return descriptive `Err(...)` diagnostics.
#[test]
fn test_impossible_budget_rejection() {
    let (chain4, _, _) = build_reversible_chain_dag(4);
    let err4 = chain4
        .solve_for_dag(UncomputeStrategy::Balanced(1))
        .expect_err("Balanced(1) must be rejected on a depth-4 chain");
    assert!(
        err4.to_ascii_lowercase().contains("budget")
            && err4.contains('1')
            && err4.contains('2'),
        "Error must explain insufficient budget 1 vs minimum 2, got: {}",
        err4
    );

    let err8 = PebbleDag::solve_bennett(8, 2)
        .expect_err("solve_bennett(8, 2) must be rejected (minimum is 3)");
    assert!(
        err8.to_ascii_lowercase().contains("budget") && err8.contains('3'),
        "Error must mention minimum 3, got: {}",
        err8
    );

    // 3-node diamond (n0 -> {n1, n2} -> out3) requires 3 ancillas; budget 2 must fail.
    let tight_diamond = PebbleDag::new(vec![
        PebbleNode::new(0, vec![], vec![], vec![QubitId::new(0)]),
        PebbleNode::new(1, vec![], vec![0], vec![QubitId::new(1)]),
        PebbleNode::new(2, vec![], vec![0], vec![QubitId::new(2)]),
        PebbleNode::new(3, vec![], vec![1, 2], vec![QubitId::new(3)]),
    ])
    .unwrap();
    let err_dia = tight_diamond
        .solve_for_dag(UncomputeStrategy::Balanced(2))
        .expect_err("Diamond requiring 3 ancillas must reject Balanced(2)");
    assert!(err_dia.contains("Insufficient ancilla budget"));

    // Zero budget is rejected both directly and via strategy string parser.
    assert!(chain4.solve_for_dag(UncomputeStrategy::Balanced(0)).is_err());
    assert!(UncomputeStrategy::from_name("balanced:0").is_err());
    assert!(UncomputeStrategy::from_name("unknown_mode").is_err());
}

/// Verifies CLI / dispatch integration for `--uncompute-strategy` across `eval`, `qasm`, `verify`,
/// `resources`, `transpile`, and the new `qlang pebble --steps <N> --budget <K>` subcommand.
#[test]
fn test_cli_dispatch_uncompute_strategy_and_pebble_subcommand() {
    let loop_code = r#"
        mfree circuit phaseFlipAnd(const a: Qubit, const b: Qubit) {
            let tmp: Qubit = Qubit();
            ccx(a, b, tmp);
            tmp.z();
        }
        let reg: QRegister = QRegister(4);
        reg[0].h();
        reg[1].h();
        for (let k = 0; k < 6; k++) {
            phaseFlipAnd(reg[k % 4], reg[(k + 1) % 4]);
        }
        let m: Measurement = reg.measureAll();
    "#;

    // 1. `eval` with --uncompute-strategy space vs gate
    let eval_space = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--uncompute-strategy".to_string(),
        "space".to_string(),
        "--shots".to_string(),
        "64".to_string(),
        "--seed".to_string(),
        DEFAULT_SEED.to_string(),
        "--json".to_string(),
    ])
    .expect("eval --uncompute-strategy space");
    assert!(eval_space.contains("\"numQubits\":5"), "Got: {}", eval_space);

    let eval_gate = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--uncompute-strategy".to_string(),
        "gate".to_string(),
        "--shots".to_string(),
        "64".to_string(),
        "--seed".to_string(),
        DEFAULT_SEED.to_string(),
        "--json".to_string(),
    ])
    .expect("eval --uncompute-strategy gate");
    assert!(eval_gate.contains("\"numQubits\":10"), "Got: {}", eval_gate);

    // 2. `qasm` with --uncompute-strategy space vs gate
    let qasm_space = dispatch_command(&[
        "qasm".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--uncompute-strategy".to_string(),
        "space".to_string(),
    ])
    .expect("qasm space");
    assert!(qasm_space.contains("qubit[5] q;"), "Got: {}", qasm_space);

    let qasm_gate = dispatch_command(&[
        "qasm".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--uncompute-strategy".to_string(),
        "gate".to_string(),
    ])
    .expect("qasm gate");
    assert!(qasm_gate.contains("qubit[10] q;"), "Got: {}", qasm_gate);

    // 3. `verify`, `resources`, and `transpile` with --uncompute-strategy balanced:2
    let verify_json = dispatch_command(&[
        "verify".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--uncompute-strategy".to_string(),
        "balanced:2".to_string(),
        "--json".to_string(),
    ])
    .expect("verify balanced:2");
    assert!(verify_json.contains("\"verified\":true"), "Got: {}", verify_json);

    let res_space = dispatch_command(&[
        "resources".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--target".to_string(),
        "linear".to_string(),
        "--uncompute-strategy".to_string(),
        "space".to_string(),
    ])
    .expect("resources space");
    assert!(res_space.contains("\"logicalQubits\":5"), "Got: {}", res_space);

    let transpile_space = dispatch_command(&[
        "transpile".to_string(),
        "--code".to_string(),
        loop_code.to_string(),
        "--target".to_string(),
        "linear".to_string(),
        "--uncompute-strategy".to_string(),
        "space".to_string(),
    ])
    .expect("transpile space");
    assert!(
        transpile_space.contains("\"openQasm3\""),
        "Got: {}",
        transpile_space
    );

    // 4. `compile_and_run_with_options` direct library API check.
    let (compiled_bal, report_bal) = compile_and_run_with_options(
        "bal_test",
        loop_code,
        64,
        DEFAULT_SEED,
        &CompileOptions::new(UncomputeStrategy::Balanced(2)),
    )
    .expect("compile_and_run_with_options");
    assert_eq!(compiled_bal.get_optimized_circuit().get_num_qubits(), 5);
    assert_eq!(report_bal.get_num_qubits(), 5);

    // 5. `qlang pebble --steps 8 --budget 4` JSON diagnostic subcommand.
    let pebble_json = dispatch_command(&[
        "pebble".to_string(),
        "--steps".to_string(),
        "8".to_string(),
        "--budget".to_string(),
        "4".to_string(),
    ])
    .expect("pebble --steps 8 --budget 4");
    assert!(pebble_json.contains("\"steps\":8"), "Got: {}", pebble_json);
    assert!(pebble_json.contains("\"budget\":4"), "Got: {}", pebble_json);
    assert!(
        pebble_json.contains("\"minAncillas\":3"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"peakAncillas\":4"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"totalComputeSteps\":11"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"totalUncomputeSteps\":10"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"totalSteps\":21"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"gateOptimalAncillas\":7"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"gateOptimalSteps\":15"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"spaceOptimalAncillas\":3"),
        "Got: {}",
        pebble_json
    );
    assert!(
        pebble_json.contains("\"ancillaSavings\":3"),
        "Got: {}",
        pebble_json
    );

    // Impossible budget via CLI returns an Err.
    let pebble_err = dispatch_command(&[
        "pebble".to_string(),
        "--steps".to_string(),
        "4".to_string(),
        "--budget".to_string(),
        "1".to_string(),
    ])
    .expect_err("pebble --steps 4 --budget 1 must fail");
    assert!(pebble_err.contains("Insufficient ancilla budget"));
}
