//! Honest quantum resource estimator, idle-qubit latency analyzer, and dynamical decoupling pass.
//!
//! Computes exact gate counts, T-count, Toffoli count, full circuit depth,
//! two-qubit entangling depth, mid-circuit measurement and reset counts,
//! ASAP critical-path execution duration in nanoseconds, idle-qubit $T_2$
//! decoherence overhead across classical feedback windows, per-edge NISQ success
//! probability estimates, and explicit diagnostic warnings. Also provides an optional
//! basis-native `XX` / `Rx(pi); Rx(-pi)` dynamical decoupling pass protecting live
//! qubits waiting across mid-circuit measurement barriers.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, std::collections::BTreeSet, std::f64::consts::PI, transpile::target

use crate::ir::circuit::{CBitId, Circuit, ClassicalExpr, Gate, Op, QubitId};
use crate::transpile::target::{HardwareTarget, NativeBasis};
use std::collections::BTreeSet;
use std::f64::consts::PI;

/// Minimum opaque unitary arity triggering an exponential Abstraction Cliff warning.
const ABSTRACTION_CLIFF_QUBIT_THRESHOLD: usize = 3;

/// NISQ success probability threshold below which a fidelity hazard warning is emitted.
const NISQ_FIDELITY_WARNING_THRESHOLD: f64 = 0.5;

/// Routing overhead multiplier above which a SWAP inflation warning is emitted.
const SWAP_OVERHEAD_WARNING_RATIO: f64 = 2.0;

/// Exact hardware resource metrics, latency/coherence analysis, and warnings for a `Circuit`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceEstimate {
    logical_qubits: usize,
    total_gates: usize,
    single_qubit_gates: usize,
    two_qubit_gates: usize,
    t_count: usize,
    toffoli_count: usize,
    circuit_depth: usize,
    two_qubit_depth: usize,
    opaque_unitary_count: usize,
    max_opaque_unitary_qubits: usize,
    mid_circuit_measurements: usize,
    resets: usize,
    estimated_duration_ns: f64,
    idle_decoherence_loss: f64,
    estimated_success_probability: f64,
    warnings: Vec<String>,
}

impl ResourceEstimate {
    /// Returns the number of qubits allocated in the analyzed circuit.
    ///
    /// @return Qubit count.
    pub fn get_logical_qubits(&self) -> usize {
        self.logical_qubits
    }

    /// Returns total gate count across all instructions.
    ///
    /// @return Total gates.
    pub fn get_total_gates(&self) -> usize {
        self.total_gates
    }

    /// Returns count of single-qubit unitary instructions.
    ///
    /// @return Single-qubit gate count.
    pub fn get_single_qubit_gates(&self) -> usize {
        self.single_qubit_gates
    }

    /// Returns count of two-qubit entangling instructions (`Cx`, `Cz`, `Swap`, `CPhase`).
    ///
    /// @return Two-qubit gate count.
    pub fn get_two_qubit_gates(&self) -> usize {
        self.two_qubit_gates
    }

    /// Returns the non-Clifford $T$-gate count (`T` + `Tdg`).
    ///
    /// @return Explicit $T$-count.
    pub fn get_t_count(&self) -> usize {
        self.t_count
    }

    /// Returns the count of explicit `Ccx` (Toffoli) gates.
    ///
    /// @return Toffoli gate count.
    pub fn get_toffoli_count(&self) -> usize {
        self.toffoli_count
    }

    /// Returns full circuit depth in gate layers.
    ///
    /// @return Total circuit depth.
    pub fn get_circuit_depth(&self) -> usize {
        self.circuit_depth
    }

    /// Returns circuit depth counting only two-qubit and multi-qubit entangling layers.
    ///
    /// @return Entangling circuit depth.
    pub fn get_two_qubit_depth(&self) -> usize {
        self.two_qubit_depth
    }

    /// Returns the count of unsynthesized opaque blocks (`UnitaryMatrix` and `StatePrep`).
    ///
    /// @return Opaque block count.
    pub fn get_opaque_unitary_count(&self) -> usize {
        self.opaque_unitary_count
    }

    /// Returns the largest qubit arity among all opaque blocks (0 if none exist).
    ///
    /// @return Maximum opaque block qubit count.
    pub fn get_max_opaque_unitary_qubits(&self) -> usize {
        self.max_opaque_unitary_qubits
    }

    /// Returns the count of mid-circuit `MeasureBit` instructions.
    ///
    /// @return Mid-circuit measurement count.
    pub fn get_mid_circuit_measurements(&self) -> usize {
        self.mid_circuit_measurements
    }

    /// Returns the count of active mid-circuit `Reset` instructions.
    ///
    /// @return Active reset count.
    pub fn get_resets(&self) -> usize {
        self.resets
    }

    /// Returns the estimated ASAP critical-path execution duration in nanoseconds.
    ///
    /// @return Critical-path duration in nanoseconds.
    pub fn get_estimated_duration_ns(&self) -> f64 {
        self.estimated_duration_ns
    }

    /// Returns estimated idle $T_2$ decoherence loss $1 - \exp(-t_{\text{idle}} / T_2)$ on live waiting qubits.
    ///
    /// @return Idle decoherence loss in `[0.0, 1.0]`.
    pub fn get_idle_decoherence_loss(&self) -> f64 {
        self.idle_decoherence_loss
    }

    /// Returns the estimated NISQ circuit success probability incorporating gate, edge, readout, and idle decay.
    ///
    /// @return Estimated success probability in `[0.0, 1.0]`.
    pub fn get_estimated_success_probability(&self) -> f64 {
        self.estimated_success_probability
    }

    /// Returns diagnostic Abstraction Cliff, NISQ fidelity, routing overhead, and feedback latency warnings.
    ///
    /// @return Slice of human-readable warning strings.
    pub fn get_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Serializes this resource estimate into a compact JSON object string.
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        let warnings_json: Vec<String> = self
            .warnings
            .iter()
            .map(|w| format!("\"{}\"", escape_json(w)))
            .collect();
        format!(
            "{{\"logicalQubits\":{},\"totalGates\":{},\"singleQubitGates\":{},\"twoQubitGates\":{},\"tCount\":{},\"toffoliCount\":{},\"circuitDepth\":{},\"twoQubitDepth\":{},\"opaqueUnitaryCount\":{},\"maxOpaqueUnitaryQubits\":{},\"midCircuitMeasurements\":{},\"resets\":{},\"estimatedDurationNs\":{:.3},\"idleDecoherenceLoss\":{:.10},\"estimatedSuccessProbability\":{:.10},\"warnings\":[{}]}}",
            self.logical_qubits,
            self.total_gates,
            self.single_qubit_gates,
            self.two_qubit_gates,
            self.t_count,
            self.toffoli_count,
            self.circuit_depth,
            self.two_qubit_depth,
            self.opaque_unitary_count,
            self.max_opaque_unitary_qubits,
            self.mid_circuit_measurements,
            self.resets,
            self.estimated_duration_ns,
            self.idle_decoherence_loss,
            self.estimated_success_probability,
            warnings_json.join(",")
        )
    }
}

/// Mutable ASAP schedule state tracked while walking structured `Op` trees.
#[derive(Debug, Clone)]
struct ScheduleTracker {
    time_ns: Vec<f64>,
    busy_ns: Vec<f64>,
    first_active_ns: Vec<Option<f64>>,
    feedback_idle_ns: Vec<f64>,
    cbit_ready_ns: Vec<f64>,
    layer_2q: Vec<usize>,
    two_qubit_depth: usize,
    gate_survival: f64,
}

/// Static instruction inventory accumulated across all blocks of a `Circuit`.
#[derive(Debug, Default)]
struct OpInventory {
    total_gates: usize,
    single_qubit_gates: usize,
    two_qubit_gates: usize,
    t_count: usize,
    toffoli_count: usize,
    opaque_unitary_count: usize,
    max_opaque_unitary_qubits: usize,
    mid_circuit_measurements: usize,
    resets: usize,
}

/// Evaluates honest hardware resource metrics, timing, idle decoherence, and warnings for `circuit` on `target`.
///
/// Inspects structured `Vec<Op>` (including worst-case `IfBit` branch depth/duration, `MeasureBit`
/// feedback latency, `Reset`, and `WhileBit` bodies) and uses per-edge calibrated error rates
/// whenever configured on `target`.
///
/// @param circuit Core Quantum IR `Circuit` (either pre-synthesis or post-transpilation, static or dynamic).
/// @param target Physical `HardwareTarget` supplying error rates, durations, $T_1 / T_2$, and capacity.
/// @param pre_routing_two_qubit_gates Optional pre-routing 2-qubit gate count for SWAP overhead checks.
/// @return Computed `ResourceEstimate`.
pub fn estimate_resources(
    circuit: &Circuit,
    target: &HardwareTarget,
    pre_routing_two_qubit_gates: Option<usize>,
) -> ResourceEstimate {
    let logical_qubits = circuit.get_num_qubits();
    let mut inv = OpInventory::default();
    let mut tracker = ScheduleTracker {
        time_ns: vec![0.0f64; logical_qubits],
        busy_ns: vec![0.0f64; logical_qubits],
        first_active_ns: vec![None; logical_qubits],
        feedback_idle_ns: vec![0.0f64; logical_qubits],
        cbit_ready_ns: vec![0.0f64; circuit.get_num_cbits()],
        layer_2q: vec![0usize; logical_qubits],
        two_qubit_depth: 0,
        gate_survival: 1.0,
    };

    analyze_ops_resources(circuit.get_ops(), target, &mut inv, &mut tracker);

    let circuit_depth = circuit.compute_depth();
    let estimated_duration_ns = tracker
        .time_ns
        .iter()
        .copied()
        .fold(0.0f64, f64::max);

    // Compute total live-qubit idle waiting time across active qubits (in microseconds).
    let mut total_idle_ns = 0.0f64;
    for q in 0..logical_qubits {
        if let Some(first_t) = tracker.first_active_ns[q] {
            let live_span = (estimated_duration_ns - first_t).max(0.0);
            let slack_idle = (live_span - tracker.busy_ns[q]).max(0.0);
            total_idle_ns += tracker.feedback_idle_ns[q].max(slack_idle);
        }
    }
    let total_idle_us = total_idle_ns / 1_000.0;
    let idle_decoherence_loss = if total_idle_us > 0.0 {
        (1.0 - (-total_idle_us / target.get_t2_us()).exp()).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let active_qubit_count = tracker
        .first_active_ns
        .iter()
        .filter(|slot| slot.is_some())
        .count()
        .max(if logical_qubits > 0 && inv.total_gates == 0 {
            logical_qubits
        } else {
            0
        });
    let readout_qubits = if circuit.get_readouts().is_empty() {
        active_qubit_count.max(logical_qubits.min(active_qubit_count))
    } else {
        let mut ro_set = BTreeSet::new();
        for ro in circuit.get_readouts() {
            for q in ro.get_qubits() {
                ro_set.insert(q.get_index());
            }
        }
        ro_set.len()
    };
    let readout_count = if readout_qubits > 0 {
        readout_qubits
    } else {
        logical_qubits
    };

    let pro = target.get_readout_error_rate();
    let readout_survival = (1.0 - pro).powf((readout_count + inv.mid_circuit_measurements) as f64);
    let coherence_survival = 1.0 - idle_decoherence_loss;
    let estimated_success_probability =
        (tracker.gate_survival * readout_survival * coherence_survival).clamp(0.0, 1.0);

    let mut warnings = Vec::new();
    if inv.max_opaque_unitary_qubits >= ABSTRACTION_CLIFF_QUBIT_THRESHOLD {
        let approx_cost = 1usize.checked_shl((2 * inv.max_opaque_unitary_qubits) as u32);
        let cost_hint = match approx_cost {
            Some(c) => format!("~{}", c),
            None => format!("4^{}", inv.max_opaque_unitary_qubits),
        };
        warnings.push(format!(
            "Abstraction Cliff: {} opaque unitary/state-prep block(s) up to {} qubits; exact synthesis requires O(4^k) ({} elementary gates) and actual NISQ fidelity will be much lower than pre-synthesis estimates.",
            inv.opaque_unitary_count, inv.max_opaque_unitary_qubits, cost_hint
        ));
    } else if inv.opaque_unitary_count > 0 {
        warnings.push(format!(
            "Unsynthesized blocks: {} opaque unitary/state-prep block(s) (max {} qubits) require `qlang transpile` before hardware execution.",
            inv.opaque_unitary_count, inv.max_opaque_unitary_qubits
        ));
    }

    if logical_qubits > target.get_num_qubits() {
        warnings.push(format!(
            "Target capacity exceeded: circuit requires {} qubits, but '{}' provides only {} physical qubits.",
            logical_qubits,
            target.get_name(),
            target.get_num_qubits()
        ));
    }

    if inv.mid_circuit_measurements > 0 && idle_decoherence_loss > 0.0 {
        warnings.push(format!(
            "Mid-circuit feedback latency ({:.0} ns per measurement) introduces ~{:.2}% idle T2 decoherence on waiting qubits (T2 = {:.0} us; consider --dd dynamical decoupling).",
            target.get_measurement_feedback_latency_ns(),
            idle_decoherence_loss * 100.0,
            target.get_t2_us()
        ));
    }

    if estimated_success_probability < NISQ_FIDELITY_WARNING_THRESHOLD {
        warnings.push(format!(
            "NISQ fidelity hazard: estimated success probability is {:.2}% (< 50%) on '{}' (1q={}, 2q={}, depth_2q={}).",
            estimated_success_probability * 100.0,
            target.get_name(),
            inv.single_qubit_gates,
            inv.two_qubit_gates,
            tracker.two_qubit_depth
        ));
    }

    if let Some(before_2q) = pre_routing_two_qubit_gates {
        if before_2q > 0
            && (inv.two_qubit_gates as f64) > SWAP_OVERHEAD_WARNING_RATIO * (before_2q as f64)
        {
            let ratio = (inv.two_qubit_gates as f64) / (before_2q as f64);
            warnings.push(format!(
                "Routing overhead hazard: SWAP routing increased 2-qubit gate count by {:.2}x ({} -> {}) on '{}'.",
                ratio,
                before_2q,
                inv.two_qubit_gates,
                target.get_name()
            ));
        }
    }

    ResourceEstimate {
        logical_qubits,
        total_gates: inv.total_gates,
        single_qubit_gates: inv.single_qubit_gates,
        two_qubit_gates: inv.two_qubit_gates,
        t_count: inv.t_count,
        toffoli_count: inv.toffoli_count,
        circuit_depth,
        two_qubit_depth: tracker.two_qubit_depth,
        opaque_unitary_count: inv.opaque_unitary_count,
        max_opaque_unitary_qubits: inv.max_opaque_unitary_qubits,
        mid_circuit_measurements: inv.mid_circuit_measurements,
        resets: inv.resets,
        estimated_duration_ns,
        idle_decoherence_loss,
        estimated_success_probability,
        warnings,
    }
}

/// Inserts basis-native balanced Dynamical Decoupling refocusing pulses (`X; X`, or
/// `Rx(pi); Rx(-pi)` for `IonQ`) on idle active qubits waiting across mid-circuit
/// measurement/feedback barriers.
///
/// The inserted pulse pairs are algebraically exact identity ($X^2 = I$, $R_x(\pi)R_x(-\pi) = I$),
/// preserving noiseless equivalence ($F = 1.0$) while suppressing low-frequency $Z$ dephasing
/// during classical FPGA decode latency windows.
///
/// @param circuit Transpiled or native-basis `Circuit`.
/// @param target Physical `HardwareTarget` supplying the native gate basis.
/// @return New `Circuit` with DD refocusing pulses inserted on waiting live qubits.
pub fn insert_dynamical_decoupling(circuit: &Circuit, target: &HardwareTarget) -> Circuit {
    if !circuit.is_dynamic() {
        return circuit.clone();
    }

    let mut readout_qubits = BTreeSet::new();
    for ro in circuit.get_readouts() {
        for q in ro.get_qubits() {
            readout_qubits.insert(q.get_index());
        }
    }

    let mut active_before = BTreeSet::new();
    let dd_ops = insert_dd_in_ops(
        circuit.get_ops(),
        &mut active_before,
        &readout_qubits,
        target.get_basis(),
    );

    Circuit::from_ops_with_ancillas(
        circuit.get_name().to_string(),
        circuit.get_num_qubits(),
        circuit.get_num_cbits(),
        dd_ops,
        circuit.get_readouts().to_vec(),
        circuit.get_uncomputed_ancillas().to_vec(),
    )
    .with_params(circuit.get_params().to_vec())
}

/// Recursively inserts basis-native DD refocusing pulse pairs across contiguous `MeasureBit` barriers.
///
/// @param ops Slice of structured IR `Op` instructions.
/// @param active_before Set of qubit indices already excited/touched prior to current position.
/// @param future_live_after Set of qubit indices known to be read or touched after this block.
/// @param basis Target `NativeBasis` determining the exact native refocusing pulse pair.
/// @return Rewritten `Vec<Op>` with DD pulses inserted.
fn insert_dd_in_ops(
    ops: &[Op],
    active_before: &mut BTreeSet<usize>,
    future_live_after: &BTreeSet<usize>,
    basis: NativeBasis,
) -> Vec<Op> {
    // Precompute suffix sets of qubits used at or after index i in `ops`.
    let n = ops.len();
    let mut suffix_used: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); n + 1];
    suffix_used[n] = future_live_after.clone();
    for i in (0..n).rev() {
        let mut s = suffix_used[i + 1].clone();
        collect_qubits_in_op(&ops[i], &mut s);
        suffix_used[i] = s;
    }

    let mut out = Vec::with_capacity(n);
    let mut idx = 0usize;
    while idx < n {
        match &ops[idx] {
            Op::MeasureBit { .. } => {
                // Group contiguous mid-circuit measurements into one measurement barrier.
                let mut measured_in_barrier = BTreeSet::new();
                while idx < n {
                    if let Op::MeasureBit { qubit, target } = &ops[idx] {
                        measured_in_barrier.insert(qubit.get_index());
                        active_before.insert(qubit.get_index());
                        out.push(Op::MeasureBit {
                            qubit: *qubit,
                            target: *target,
                        });
                        idx += 1;
                    } else {
                        break;
                    }
                }
                // Protect every active live qubit waiting idly across this measurement barrier.
                let live_after = &suffix_used[idx];
                let waiting: Vec<usize> = active_before
                    .iter()
                    .copied()
                    .filter(|q| !measured_in_barrier.contains(q) && live_after.contains(q))
                    .collect();
                for q_idx in waiting {
                    emit_dd_refocus_pair(QubitId::new(q_idx), basis, &mut out);
                }
            }
            Op::Gate(gate) => {
                for q in gate.get_qubits() {
                    active_before.insert(q.get_index());
                }
                out.push(Op::Gate(gate.clone()));
                idx += 1;
            }
            Op::Reset(qubit) => {
                active_before.insert(qubit.get_index());
                out.push(Op::Reset(*qubit));
                idx += 1;
            }
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                let mut then_active = active_before.clone();
                let mut else_active = active_before.clone();
                let new_then =
                    insert_dd_in_ops(then_ops, &mut then_active, &suffix_used[idx + 1], basis);
                let new_else =
                    insert_dd_in_ops(else_ops, &mut else_active, &suffix_used[idx + 1], basis);
                active_before.extend(then_active);
                active_before.extend(else_active);
                out.push(Op::IfBit {
                    condition: condition.clone(),
                    then_ops: new_then,
                    else_ops: new_else,
                });
                idx += 1;
            }
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => {
                let mut body_future = suffix_used[idx + 1].clone();
                for b_op in body {
                    collect_qubits_in_op(b_op, &mut body_future);
                }
                let new_body = insert_dd_in_ops(body, active_before, &body_future, basis);
                out.push(Op::WhileBit {
                    condition: condition.clone(),
                    max_iterations: *max_iterations,
                    body: new_body,
                });
                idx += 1;
            }
        }
    }
    out
}

/// Emits one algebraically-identity native refocusing pulse pair on `qubit` for `basis`.
///
/// @param qubit Waiting idle `QubitId`.
/// @param basis Target `NativeBasis`.
/// @param out Destination `Vec<Op>`.
fn emit_dd_refocus_pair(qubit: QubitId, basis: NativeBasis, out: &mut Vec<Op>) {
    match basis {
        NativeBasis::IonQ => {
            out.push(Op::Gate(Gate::Rx(qubit, PI)));
            out.push(Op::Gate(Gate::Rx(qubit, -PI)));
        }
        NativeBasis::Elementary | NativeBasis::IbmEagle | NativeBasis::IbmHeron => {
            out.push(Op::Gate(Gate::X(qubit)));
            out.push(Op::Gate(Gate::X(qubit)));
        }
    }
}

/// Recursively walks `ops` to update gate inventory, ASAP timing, idle feedback wait, and survival probability.
///
/// @param ops Slice of structured IR `Op` instructions.
/// @param target Physical `HardwareTarget`.
/// @param inv Mutable `OpInventory` accumulating instruction counts.
/// @param tracker Mutable `ScheduleTracker` tracking ASAP timestamps and survival.
fn analyze_ops_resources(
    ops: &[Op],
    target: &HardwareTarget,
    inv: &mut OpInventory,
    tracker: &mut ScheduleTracker,
) {
    let p1 = target.get_single_qubit_error_rate();
    let p2_default = target.get_two_qubit_error_rate();
    let dur_1q = target.get_single_qubit_duration_ns();
    let dur_2q = target.get_two_qubit_duration_ns();
    let feedback_ns = target.get_measurement_feedback_latency_ns();

    for op in ops {
        match op {
            Op::Gate(gate) => {
                inv.total_gates += 1;
                let dur_ns = match gate {
                    Gate::H(_)
                    | Gate::X(_)
                    | Gate::Y(_)
                    | Gate::Z(_)
                    | Gate::S(_)
                    | Gate::Sdg(_)
                    | Gate::Rx(_, _)
                    | Gate::Ry(_, _)
                    | Gate::Rz(_, _)
                    | Gate::Phase(_, _)
                    | Gate::RxParam(_, _)
                    | Gate::RyParam(_, _)
                    | Gate::RzParam(_, _)
                    | Gate::PhaseParam(_, _) => {
                        inv.single_qubit_gates += 1;
                        tracker.gate_survival *= 1.0 - p1;
                        dur_1q
                    }
                    Gate::T(_) | Gate::Tdg(_) => {
                        inv.single_qubit_gates += 1;
                        inv.t_count += 1;
                        tracker.gate_survival *= 1.0 - p1;
                        dur_1q
                    }
                    Gate::Cx { control, target: t }
                    | Gate::Cz { control, target: t }
                    | Gate::CPhase {
                        control, target: t, ..
                    }
                    | Gate::CPhaseParam {
                        control, target: t, ..
                    } => {
                        inv.two_qubit_gates += 1;
                        let p_edge =
                            target.get_edge_error_rate(control.get_index(), t.get_index());
                        tracker.gate_survival *= 1.0 - p_edge;
                        advance_entangling_depth(
                            gate,
                            &mut tracker.layer_2q,
                            &mut tracker.two_qubit_depth,
                        );
                        dur_2q
                    }
                    Gate::Swap(a, b) => {
                        inv.two_qubit_gates += 1;
                        let p_edge = target.get_edge_error_rate(a.get_index(), b.get_index());
                        tracker.gate_survival *= (1.0 - p_edge).powi(3);
                        advance_entangling_depth(
                            gate,
                            &mut tracker.layer_2q,
                            &mut tracker.two_qubit_depth,
                        );
                        3.0 * dur_2q
                    }
                    Gate::Ccx { .. } => {
                        inv.toffoli_count += 1;
                        tracker.gate_survival *=
                            (1.0 - p1).powi(9) * (1.0 - p2_default).powi(6);
                        advance_entangling_depth(
                            gate,
                            &mut tracker.layer_2q,
                            &mut tracker.two_qubit_depth,
                        );
                        6.0 * dur_2q + 9.0 * dur_1q
                    }
                    Gate::StatePrep { qubits, .. } | Gate::UnitaryMatrix { qubits, .. } => {
                        inv.opaque_unitary_count += 1;
                        if qubits.len() > inv.max_opaque_unitary_qubits {
                            inv.max_opaque_unitary_qubits = qubits.len();
                        }
                        advance_entangling_depth(
                            gate,
                            &mut tracker.layer_2q,
                            &mut tracker.two_qubit_depth,
                        );
                        dur_2q
                    }
                    Gate::Channel { .. } | Gate::DensityPrep { .. } => 0.0,
                };
                schedule_gate_asap(&gate.get_qubits(), dur_ns, tracker);
            }
            Op::MeasureBit { qubit, target: cbit } => {
                inv.mid_circuit_measurements += 1;
                let q = qubit.get_index();
                if q < tracker.time_ns.len() {
                    let start = tracker.time_ns[q];
                    if tracker.first_active_ns[q].is_none() {
                        tracker.first_active_ns[q] = Some(start);
                    }
                    let end = start + feedback_ns;
                    tracker.time_ns[q] = end;
                    tracker.busy_ns[q] += feedback_ns;
                    if let Some(slot) = tracker.cbit_ready_ns.get_mut(cbit.get_index()) {
                        *slot = end;
                    }
                }
            }
            Op::Reset(qubit) => {
                inv.resets += 1;
                let q = qubit.get_index();
                if q < tracker.time_ns.len() {
                    let start = tracker.time_ns[q];
                    if tracker.first_active_ns[q].is_none() {
                        tracker.first_active_ns[q] = Some(start);
                    }
                    let reset_dur = dur_1q + 0.5 * feedback_ns;
                    tracker.time_ns[q] = start + reset_dur;
                    tracker.busy_ns[q] += reset_dur;
                }
            }
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                let cond_ready = condition_ready_time_ns(condition, &tracker.cbit_ready_ns);
                let mut branch_qubits = BTreeSet::new();
                for o in then_ops.iter().chain(else_ops.iter()) {
                    collect_qubits_in_op(o, &mut branch_qubits);
                }
                for q in branch_qubits {
                    if q < tracker.time_ns.len() && cond_ready > tracker.time_ns[q] {
                        let wait = cond_ready - tracker.time_ns[q];
                        if tracker.first_active_ns[q].is_some() {
                            tracker.feedback_idle_ns[q] += wait;
                        }
                        tracker.time_ns[q] = cond_ready;
                    }
                }

                let mut then_tracker = tracker.clone();
                let mut else_tracker = tracker.clone();
                analyze_ops_resources(then_ops, target, inv, &mut then_tracker);
                analyze_ops_resources(else_ops, target, inv, &mut else_tracker);

                // Merge worst-case branch timing, entangling depth, idle wait, and minimum survival.
                for q in 0..tracker.time_ns.len() {
                    tracker.time_ns[q] = then_tracker.time_ns[q].max(else_tracker.time_ns[q]);
                    tracker.busy_ns[q] = then_tracker.busy_ns[q].max(else_tracker.busy_ns[q]);
                    tracker.feedback_idle_ns[q] = then_tracker.feedback_idle_ns[q]
                        .max(else_tracker.feedback_idle_ns[q]);
                    tracker.layer_2q[q] = then_tracker.layer_2q[q].max(else_tracker.layer_2q[q]);
                    tracker.first_active_ns[q] = match (
                        then_tracker.first_active_ns[q],
                        else_tracker.first_active_ns[q],
                    ) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (Some(a), None) => Some(a),
                        (None, Some(b)) => Some(b),
                        (None, None) => None,
                    };
                }
                for c in 0..tracker.cbit_ready_ns.len() {
                    tracker.cbit_ready_ns[c] =
                        then_tracker.cbit_ready_ns[c].max(else_tracker.cbit_ready_ns[c]);
                }
                tracker.two_qubit_depth =
                    then_tracker.two_qubit_depth.max(else_tracker.two_qubit_depth);
                tracker.gate_survival = then_tracker.gate_survival.min(else_tracker.gate_survival);
            }
            Op::WhileBit {
                condition, body, ..
            } => {
                let cond_ready = condition_ready_time_ns(condition, &tracker.cbit_ready_ns);
                let mut body_qubits = BTreeSet::new();
                for o in body {
                    collect_qubits_in_op(o, &mut body_qubits);
                }
                for q in body_qubits {
                    if q < tracker.time_ns.len() && cond_ready > tracker.time_ns[q] {
                        let wait = cond_ready - tracker.time_ns[q];
                        if tracker.first_active_ns[q].is_some() {
                            tracker.feedback_idle_ns[q] += wait;
                        }
                        tracker.time_ns[q] = cond_ready;
                    }
                }
                analyze_ops_resources(body, target, inv, tracker);
            }
        }
    }
}

/// Schedules a gate ASAP across `qubits` for `dur_ns`, updating timestamps and first-active markers.
///
/// @param qubits Qubit operands of the scheduled gate.
/// @param dur_ns Gate duration in nanoseconds.
/// @param tracker Mutable `ScheduleTracker`.
fn schedule_gate_asap(qubits: &[QubitId], dur_ns: f64, tracker: &mut ScheduleTracker) {
    if qubits.is_empty() || dur_ns <= 0.0 {
        return;
    }
    let start = qubits
        .iter()
        .filter_map(|q| tracker.time_ns.get(q.get_index()).copied())
        .fold(0.0f64, f64::max);
    let end = start + dur_ns;
    for q in qubits {
        let idx = q.get_index();
        if idx < tracker.time_ns.len() {
            if tracker.first_active_ns[idx].is_none() {
                tracker.first_active_ns[idx] = Some(start);
            }
            tracker.time_ns[idx] = end;
            tracker.busy_ns[idx] += dur_ns;
        }
    }
}

/// Computes the earliest timestamp (ns) at which all classical bits referenced by `expr` are ready.
///
/// @param expr Runtime `ClassicalExpr` condition.
/// @param cbit_ready_ns Timestamp table indexed by `CBitId::get_index()`.
/// @return Maximum readiness timestamp in nanoseconds.
fn condition_ready_time_ns(expr: &ClassicalExpr, cbit_ready_ns: &[f64]) -> f64 {
    let mut cbits = Vec::new();
    collect_cbits_in_expr(expr, &mut cbits);
    cbits
        .into_iter()
        .filter_map(|c| cbit_ready_ns.get(c.get_index()).copied())
        .fold(0.0f64, f64::max)
}

/// Recursively collects every `CBitId` referenced in `expr`.
///
/// @param expr Classical boolean AST node.
/// @param out Destination accumulator vector.
fn collect_cbits_in_expr(expr: &ClassicalExpr, out: &mut Vec<CBitId>) {
    match expr {
        ClassicalExpr::Bit(id) | ClassicalExpr::Eq(id, _) => out.push(*id),
        ClassicalExpr::Not(inner) => collect_cbits_in_expr(inner, out),
        ClassicalExpr::And(lhs, rhs) | ClassicalExpr::Or(lhs, rhs) => {
            collect_cbits_in_expr(lhs, out);
            collect_cbits_in_expr(rhs, out);
        }
    }
}

/// Recursively collects every qubit index touched inside `op`.
///
/// @param op Structured IR `Op`.
/// @param out Destination qubit index set.
fn collect_qubits_in_op(op: &Op, out: &mut BTreeSet<usize>) {
    match op {
        Op::Gate(gate) => {
            for q in gate.get_qubits() {
                out.insert(q.get_index());
            }
        }
        Op::MeasureBit { qubit, .. } | Op::Reset(qubit) => {
            out.insert(qubit.get_index());
        }
        Op::IfBit {
            then_ops, else_ops, ..
        } => {
            for o in then_ops.iter().chain(else_ops.iter()) {
                collect_qubits_in_op(o, out);
            }
        }
        Op::WhileBit { body, .. } => {
            for o in body {
                collect_qubits_in_op(o, out);
            }
        }
    }
}

/// Updates the per-qubit entangling layer depths for a multi-qubit gate.
///
/// @param gate Multi-qubit gate instruction.
/// @param layer_2q Per-qubit entangling layer counters (mutated in-place).
/// @param max_depth Running maximum entangling depth (mutated in-place).
fn advance_entangling_depth(gate: &Gate, layer_2q: &mut [usize], max_depth: &mut usize) {
    let qubits = gate.get_qubits();
    let start = qubits
        .iter()
        .filter_map(|q| layer_2q.get(q.get_index()).copied())
        .max()
        .unwrap_or(0);
    let next = start + 1;
    for q in qubits {
        if let Some(slot) = layer_2q.get_mut(q.get_index()) {
            *slot = next;
        }
    }
    if next > *max_depth {
        *max_depth = next;
    }
}

/// Escapes special characters for embedding inside a JSON string literal.
///
/// @param raw Unescaped string slice.
/// @return JSON-safe string.
fn escape_json(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}
