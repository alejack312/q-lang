//! Peephole and algebraic optimization passes over the Core Quantum IR.
//!
//! Implements fixed-point circuit optimization inspired by CSCI 1260 optimization
//! passes and Qiskit's transpiler:
//! 1. Zero-angle rotation elimination ($R(\theta \equiv 0) = I$).
//! 2. Dependency-aware adjacent self-inverse cancellation ($H \cdot H = I$,
//!    $X \cdot X = I$, $\text{CX}^2 = I$, $S \cdot S^\dagger = I$, etc.).
//! 3. Adjacent rotation merging ($R_z(\alpha)R_z(\beta) = R_z(\alpha + \beta)$)
//!    and Clifford folding ($S \cdot S = Z$, $T \cdot T = S$).
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, ir::param, std::f64::consts::PI

use crate::ir::circuit::{Circuit, Gate, Op, QubitId};
use crate::ir::param::AngleExpr;
use std::f64::consts::PI;

/// Tolerance below which a rotation angle is treated as zero identity.
const ANGLE_EPSILON: f64 = 1e-12;

/// Maximum fixed-point iterations preventing pathological cycles.
const MAX_OPTIMIZATION_PASSES: usize = 32;

/// Summary metrics emitted alongside an optimized `Circuit`.
#[derive(Debug, Clone, PartialEq)]
pub struct OptimizationReport {
    circuit: Circuit,
    gates_before: usize,
    gates_after: usize,
    depth_before: usize,
    depth_after: usize,
    passes_applied: usize,
}

impl OptimizationReport {
    /// Returns a reference to the optimized `Circuit`.
    ///
    /// @return Reference to optimized `Circuit`.
    pub fn get_circuit(&self) -> &Circuit {
        &self.circuit
    }

    /// Consumes the report and returns the optimized `Circuit`.
    ///
    /// @return Owned optimized `Circuit`.
    pub fn into_circuit(self) -> Circuit {
        self.circuit
    }

    /// Returns the gate count prior to optimization.
    ///
    /// @return Initial gate count.
    pub fn get_gates_before(&self) -> usize {
        self.gates_before
    }

    /// Returns the gate count after optimization.
    ///
    /// @return Optimized gate count.
    pub fn get_gates_after(&self) -> usize {
        self.gates_after
    }

    /// Returns the circuit depth prior to optimization.
    ///
    /// @return Initial depth in gate layers.
    pub fn get_depth_before(&self) -> usize {
        self.depth_before
    }

    /// Returns the circuit depth after optimization.
    ///
    /// @return Optimized depth in gate layers.
    pub fn get_depth_after(&self) -> usize {
        self.depth_after
    }

    /// Returns the number of fixed-point optimization rounds executed.
    ///
    /// @return Pass count.
    pub fn get_passes_applied(&self) -> usize {
        self.passes_applied
    }
}

/// Outcome of attempting to combine two adjacent dependency-free gates on identical qubits.
enum PairCombination {
    /// The two gates are exact inverses and cancel to identity.
    Cancel,
    /// The two gates fold into a single equivalent gate.
    Merge(Gate),
    /// No algebraic simplification applies.
    None,
}

/// Runs fixed-point algebraic gate optimization on `circuit` across basic blocks.
///
/// Operates recursively over `Vec<Op>` on maximal contiguous runs of `Op::Gate(...)`,
/// never commuting gates across `MeasureBit`, `Reset`, `IfBit`, or `WhileBit` boundaries,
/// while optimizing gate blocks inside conditional branches and loop bodies.
///
/// @param circuit Unoptimized Core Quantum IR `Circuit`.
/// @return `OptimizationReport` containing the simplified `Circuit` and before/after metrics.
pub fn optimize_circuit(circuit: &Circuit) -> OptimizationReport {
    let gates_before = circuit.get_gates().len();
    let depth_before = circuit.compute_depth();

    let (optimized_ops, passes_applied) = optimize_ops(circuit.get_ops());

    let optimized = Circuit::from_ops_with_ancillas(
        circuit.get_name().to_string(),
        circuit.get_num_qubits(),
        circuit.get_num_cbits(),
        optimized_ops,
        circuit.get_readouts().to_vec(),
        circuit.get_uncomputed_ancillas().to_vec(),
    )
    .with_params(circuit.get_params().to_vec());
    let gates_after = optimized.get_gates().len();
    let depth_after = optimized.compute_depth();

    OptimizationReport {
        circuit: optimized,
        gates_before,
        gates_after,
        depth_before,
        depth_after,
        passes_applied: passes_applied.max(1),
    }
}

/// Optimizes a sequence of structured `Op` instructions by basic block, recursing into branches/loops.
///
/// @param ops Input operation slice.
/// @return `(optimized_ops, max_passes_applied)` tuple.
fn optimize_ops(ops: &[Op]) -> (Vec<Op>, usize) {
    let mut out = Vec::with_capacity(ops.len());
    let mut gate_block = Vec::new();
    let mut max_passes = 0usize;

    for op in ops {
        match op {
            Op::Gate(gate) => gate_block.push(gate.clone()),
            Op::MeasureBit { .. } | Op::Reset(_) => {
                flush_gate_block(&mut gate_block, &mut out, &mut max_passes);
                out.push(op.clone());
            }
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                flush_gate_block(&mut gate_block, &mut out, &mut max_passes);
                let (opt_then, p_then) = optimize_ops(then_ops);
                let (opt_else, p_else) = optimize_ops(else_ops);
                max_passes = max_passes.max(p_then).max(p_else);
                out.push(Op::IfBit {
                    condition: condition.clone(),
                    then_ops: opt_then,
                    else_ops: opt_else,
                });
            }
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => {
                flush_gate_block(&mut gate_block, &mut out, &mut max_passes);
                let (opt_body, p_body) = optimize_ops(body);
                max_passes = max_passes.max(p_body);
                out.push(Op::WhileBit {
                    condition: condition.clone(),
                    max_iterations: *max_iterations,
                    body: opt_body,
                });
            }
        }
    }

    flush_gate_block(&mut gate_block, &mut out, &mut max_passes);
    (out, max_passes)
}

/// Flushes an accumulated basic block of contiguous gates through fixed-point algebraic passes.
///
/// @param gate_block Mutable buffer of contiguous `Gate` instructions (cleared on return).
/// @param out Destination `Vec<Op>` receiving the optimized `Op::Gate` sequence.
/// @param max_passes Running maximum of fixed-point pass rounds executed.
fn flush_gate_block(gate_block: &mut Vec<Gate>, out: &mut Vec<Op>, max_passes: &mut usize) {
    if gate_block.is_empty() {
        return;
    }
    let (simplified, passes) = optimize_gate_block(gate_block);
    *max_passes = (*max_passes).max(passes);
    out.extend(simplified.into_iter().map(Op::Gate));
    gate_block.clear();
}

/// Executes fixed-point zero-rotation removal and adjacent gate pair simplification on one basic block.
///
/// @param gates Contiguous slice of `Gate` instructions within a single basic block.
/// @return `(simplified_gates, passes_applied)` tuple.
fn optimize_gate_block(gates: &[Gate]) -> (Vec<Gate>, usize) {
    let mut current_gates: Vec<Gate> = gates.to_vec();
    let mut passes_applied = 0usize;

    for _ in 0..MAX_OPTIMIZATION_PASSES {
        let mut changed = false;

        let after_zero = remove_identity_rotations(&current_gates, &mut changed);
        let after_pairs = simplify_adjacent_pairs(&after_zero, &mut changed);

        current_gates = after_pairs;
        passes_applied += 1;
        if !changed {
            break;
        }
    }

    (current_gates, passes_applied)
}

/// Drops rotation and phase gates whose normalized angle is equivalent to zero.
///
/// Note: `Rx`, `Ry`, `Rz` are reduced modulo $4\pi$ (preserving exact global phase $+1$),
/// whereas diagonal `Phase` and `CPhase` are reduced modulo $2\pi$.
///
/// @param gates Input gate slice.
/// @param changed Flag set to `true` if any gate is removed.
/// @return Filtered gate vector.
fn remove_identity_rotations(gates: &[Gate], changed: &mut bool) -> Vec<Gate> {
    let mut out = Vec::with_capacity(gates.len());
    for gate in gates {
        match gate {
            Gate::Rx(_, theta) | Gate::Ry(_, theta) | Gate::Rz(_, theta)
                if is_zero_mod(*theta, 4.0 * PI) =>
            {
                *changed = true;
            }
            Gate::Phase(_, theta) | Gate::CPhase { angle: theta, .. }
                if is_zero_mod(*theta, 2.0 * PI) =>
            {
                *changed = true;
            }
            Gate::RxParam(q, expr) => {
                if let Some(theta) = expr.as_constant() {
                    *changed = true;
                    if !is_zero_mod(theta, 4.0 * PI) {
                        out.push(Gate::Rx(*q, normalize_angle(theta, 4.0 * PI)));
                    }
                } else {
                    out.push(gate.clone());
                }
            }
            Gate::RyParam(q, expr) => {
                if let Some(theta) = expr.as_constant() {
                    *changed = true;
                    if !is_zero_mod(theta, 4.0 * PI) {
                        out.push(Gate::Ry(*q, normalize_angle(theta, 4.0 * PI)));
                    }
                } else {
                    out.push(gate.clone());
                }
            }
            Gate::RzParam(q, expr) => {
                if let Some(theta) = expr.as_constant() {
                    *changed = true;
                    if !is_zero_mod(theta, 4.0 * PI) {
                        out.push(Gate::Rz(*q, normalize_angle(theta, 4.0 * PI)));
                    }
                } else {
                    out.push(gate.clone());
                }
            }
            Gate::PhaseParam(q, expr) => {
                if let Some(theta) = expr.as_constant() {
                    *changed = true;
                    if !is_zero_mod(theta, 2.0 * PI) {
                        out.push(Gate::Phase(*q, normalize_angle(theta, 2.0 * PI)));
                    }
                } else {
                    out.push(gate.clone());
                }
            }
            Gate::CPhaseParam {
                control,
                target,
                angle,
            } => {
                if let Some(theta) = angle.as_constant() {
                    *changed = true;
                    if !is_zero_mod(theta, 2.0 * PI) {
                        out.push(Gate::CPhase {
                            control: *control,
                            target: *target,
                            angle: normalize_angle(theta, 2.0 * PI),
                        });
                    }
                } else {
                    out.push(gate.clone());
                }
            }
            _ => out.push(gate.clone()),
        }
    }
    out
}

/// Performs one dependency-aware pass canceling inverse pairs and merging consecutive rotations.
///
/// For each gate `i`, scans forward until encountering the first gate `j` that shares at
/// least one qubit with gate `i`. Because gates on disjoint qubits commute, gate `i` and
/// gate `j` are logically adjacent in the circuit DAG and can safely cancel or merge.
///
/// @param gates Input gate slice.
/// @param changed Flag set to `true` if any cancellation or merge occurs.
/// @return Simplified gate vector.
fn simplify_adjacent_pairs(gates: &[Gate], changed: &mut bool) -> Vec<Gate> {
    let len = gates.len();
    let mut active: Vec<Option<Gate>> = gates.iter().cloned().map(Some).collect();

    for i in 0..len {
        let Some(gate_i) = active[i].clone() else {
            continue;
        };
        // Never reorder or cancel synthesized multi-qubit blocks, state preps, or open-system channels.
        if matches!(
            gate_i,
            Gate::StatePrep { .. }
                | Gate::UnitaryMatrix { .. }
                | Gate::Channel { .. }
                | Gate::DensityPrep { .. }
        ) {
            continue;
        }
        let qubits_i = gate_i.get_qubits();

        // Find the first subsequent active gate touching any qubit of gate_i.
        let mut partner_index = None;
        for j in (i + 1)..len {
            let Some(gate_j) = &active[j] else {
                continue;
            };
            let qubits_j = gate_j.get_qubits();
            if shares_any_qubit(&qubits_i, &qubits_j) {
                partner_index = Some(j);
                break;
            }
        }

        if let Some(j) = partner_index {
            if let Some(gate_j) = active[j].clone() {
                match combine_gate_pair(&gate_i, &gate_j) {
                    PairCombination::Cancel => {
                        active[i] = None;
                        active[j] = None;
                        *changed = true;
                    }
                    PairCombination::Merge(merged) => {
                        active[i] = Some(merged);
                        active[j] = None;
                        *changed = true;
                    }
                    PairCombination::None => {}
                }
            }
        }
    }

    active.into_iter().flatten().collect()
}

/// Tests whether two qubit slices share at least one `QubitId`.
///
/// @param lhs First qubit slice.
/// @param rhs Second qubit slice.
/// @return `true` if the intersection is non-empty.
fn shares_any_qubit(lhs: &[QubitId], rhs: &[QubitId]) -> bool {
    lhs.iter().any(|q| rhs.contains(q))
}

/// Checks whether two logically adjacent gates cancel or merge algebraically.
///
/// @param first Earlier gate in circuit order.
/// @param second Immediately following dependent gate.
/// @return `PairCombination` describing cancellation, merging, or no-op.
fn combine_gate_pair(first: &Gate, second: &Gate) -> PairCombination {
    match (first, second) {
        // Single-qubit self-inverses
        (Gate::H(a), Gate::H(b))
        | (Gate::X(a), Gate::X(b))
        | (Gate::Y(a), Gate::Y(b))
        | (Gate::Z(a), Gate::Z(b))
            if a == b =>
        {
            PairCombination::Cancel
        }

        // Single-qubit adjoint pairs
        (Gate::S(a), Gate::Sdg(b))
        | (Gate::Sdg(a), Gate::S(b))
        | (Gate::T(a), Gate::Tdg(b))
        | (Gate::Tdg(a), Gate::T(b))
            if a == b =>
        {
            PairCombination::Cancel
        }

        // Clifford folding: S^2 = Z, T^2 = S
        (Gate::S(a), Gate::S(b)) if a == b => PairCombination::Merge(Gate::Z(*a)),
        (Gate::T(a), Gate::T(b)) if a == b => PairCombination::Merge(Gate::S(*a)),

        // Rotation merging (numeric + symbolic)
        (Gate::Rx(a, t1), Gate::Rx(b, t2)) if a == b => {
            let sum = normalize_angle(t1 + t2, 4.0 * PI);
            if sum.abs() < ANGLE_EPSILON {
                PairCombination::Cancel
            } else {
                PairCombination::Merge(Gate::Rx(*a, sum))
            }
        }
        (Gate::RxParam(a, e1), Gate::RxParam(b, e2)) if a == b => {
            combine_symbolic_angle(e1, e2, 4.0 * PI, |t| Gate::Rx(*a, t), |e| Gate::RxParam(*a, e))
        }
        (Gate::Rx(a, t1), Gate::RxParam(b, e2)) if a == b => combine_symbolic_angle(
            &AngleExpr::constant(*t1),
            e2,
            4.0 * PI,
            |t| Gate::Rx(*a, t),
            |e| Gate::RxParam(*a, e),
        ),
        (Gate::RxParam(a, e1), Gate::Rx(b, t2)) if a == b => combine_symbolic_angle(
            e1,
            &AngleExpr::constant(*t2),
            4.0 * PI,
            |t| Gate::Rx(*a, t),
            |e| Gate::RxParam(*a, e),
        ),

        (Gate::Ry(a, t1), Gate::Ry(b, t2)) if a == b => {
            let sum = normalize_angle(t1 + t2, 4.0 * PI);
            if sum.abs() < ANGLE_EPSILON {
                PairCombination::Cancel
            } else {
                PairCombination::Merge(Gate::Ry(*a, sum))
            }
        }
        (Gate::RyParam(a, e1), Gate::RyParam(b, e2)) if a == b => {
            combine_symbolic_angle(e1, e2, 4.0 * PI, |t| Gate::Ry(*a, t), |e| Gate::RyParam(*a, e))
        }
        (Gate::Ry(a, t1), Gate::RyParam(b, e2)) if a == b => combine_symbolic_angle(
            &AngleExpr::constant(*t1),
            e2,
            4.0 * PI,
            |t| Gate::Ry(*a, t),
            |e| Gate::RyParam(*a, e),
        ),
        (Gate::RyParam(a, e1), Gate::Ry(b, t2)) if a == b => combine_symbolic_angle(
            e1,
            &AngleExpr::constant(*t2),
            4.0 * PI,
            |t| Gate::Ry(*a, t),
            |e| Gate::RyParam(*a, e),
        ),

        (Gate::Rz(a, t1), Gate::Rz(b, t2)) if a == b => {
            let sum = normalize_angle(t1 + t2, 4.0 * PI);
            if sum.abs() < ANGLE_EPSILON {
                PairCombination::Cancel
            } else {
                PairCombination::Merge(Gate::Rz(*a, sum))
            }
        }
        (Gate::RzParam(a, e1), Gate::RzParam(b, e2)) if a == b => {
            combine_symbolic_angle(e1, e2, 4.0 * PI, |t| Gate::Rz(*a, t), |e| Gate::RzParam(*a, e))
        }
        (Gate::Rz(a, t1), Gate::RzParam(b, e2)) if a == b => combine_symbolic_angle(
            &AngleExpr::constant(*t1),
            e2,
            4.0 * PI,
            |t| Gate::Rz(*a, t),
            |e| Gate::RzParam(*a, e),
        ),
        (Gate::RzParam(a, e1), Gate::Rz(b, t2)) if a == b => combine_symbolic_angle(
            e1,
            &AngleExpr::constant(*t2),
            4.0 * PI,
            |t| Gate::Rz(*a, t),
            |e| Gate::RzParam(*a, e),
        ),

        (Gate::Phase(a, t1), Gate::Phase(b, t2)) if a == b => {
            let sum = normalize_angle(t1 + t2, 2.0 * PI);
            if sum.abs() < ANGLE_EPSILON {
                PairCombination::Cancel
            } else {
                PairCombination::Merge(Gate::Phase(*a, sum))
            }
        }
        (Gate::PhaseParam(a, e1), Gate::PhaseParam(b, e2)) if a == b => combine_symbolic_angle(
            e1,
            e2,
            2.0 * PI,
            |t| Gate::Phase(*a, t),
            |e| Gate::PhaseParam(*a, e),
        ),
        (Gate::Phase(a, t1), Gate::PhaseParam(b, e2)) if a == b => combine_symbolic_angle(
            &AngleExpr::constant(*t1),
            e2,
            2.0 * PI,
            |t| Gate::Phase(*a, t),
            |e| Gate::PhaseParam(*a, e),
        ),
        (Gate::PhaseParam(a, e1), Gate::Phase(b, t2)) if a == b => combine_symbolic_angle(
            e1,
            &AngleExpr::constant(*t2),
            2.0 * PI,
            |t| Gate::Phase(*a, t),
            |e| Gate::PhaseParam(*a, e),
        ),

        // Multi-qubit self-inverses
        (
            Gate::Cx {
                control: c1,
                target: t1,
            },
            Gate::Cx {
                control: c2,
                target: t2,
            },
        ) if c1 == c2 && t1 == t2 => PairCombination::Cancel,

        (
            Gate::Cz {
                control: c1,
                target: t1,
            },
            Gate::Cz {
                control: c2,
                target: t2,
            },
        ) if (c1 == c2 && t1 == t2) || (c1 == t2 && t1 == c2) => PairCombination::Cancel,

        (Gate::Swap(a1, b1), Gate::Swap(a2, b2))
            if (a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2) =>
        {
            PairCombination::Cancel
        }

        (
            Gate::CPhase {
                control: c1,
                target: t1,
                angle: a1,
            },
            Gate::CPhase {
                control: c2,
                target: t2,
                angle: a2,
            },
        ) if (c1 == c2 && t1 == t2) || (c1 == t2 && t1 == c2) => {
            let sum = normalize_angle(a1 + a2, 2.0 * PI);
            if sum.abs() < ANGLE_EPSILON {
                PairCombination::Cancel
            } else {
                PairCombination::Merge(Gate::CPhase {
                    control: *c1,
                    target: *t1,
                    angle: sum,
                })
            }
        }
        (
            Gate::CPhaseParam {
                control: c1,
                target: t1,
                angle: e1,
            },
            Gate::CPhaseParam {
                control: c2,
                target: t2,
                angle: e2,
            },
        ) if (c1 == c2 && t1 == t2) || (c1 == t2 && t1 == c2) => combine_symbolic_angle(
            e1,
            e2,
            2.0 * PI,
            |a| Gate::CPhase {
                control: *c1,
                target: *t1,
                angle: a,
            },
            |e| Gate::CPhaseParam {
                control: *c1,
                target: *t1,
                angle: e,
            },
        ),
        (
            Gate::CPhase {
                control: c1,
                target: t1,
                angle: a1,
            },
            Gate::CPhaseParam {
                control: c2,
                target: t2,
                angle: e2,
            },
        ) if (c1 == c2 && t1 == t2) || (c1 == t2 && t1 == c2) => combine_symbolic_angle(
            &AngleExpr::constant(*a1),
            e2,
            2.0 * PI,
            |a| Gate::CPhase {
                control: *c1,
                target: *t1,
                angle: a,
            },
            |e| Gate::CPhaseParam {
                control: *c1,
                target: *t1,
                angle: e,
            },
        ),
        (
            Gate::CPhaseParam {
                control: c1,
                target: t1,
                angle: e1,
            },
            Gate::CPhase {
                control: c2,
                target: t2,
                angle: a2,
            },
        ) if (c1 == c2 && t1 == t2) || (c1 == t2 && t1 == c2) => combine_symbolic_angle(
            e1,
            &AngleExpr::constant(*a2),
            2.0 * PI,
            |a| Gate::CPhase {
                control: *c1,
                target: *t1,
                angle: a,
            },
            |e| Gate::CPhaseParam {
                control: *c1,
                target: *t1,
                angle: e,
            },
        ),

        (
            Gate::Ccx {
                control_a: a1,
                control_b: b1,
                target: t1,
            },
            Gate::Ccx {
                control_a: a2,
                control_b: b2,
                target: t2,
            },
        ) if t1 == t2 && ((a1 == a2 && b1 == b2) || (a1 == b2 && b1 == a2)) => {
            PairCombination::Cancel
        }

        _ => PairCombination::None,
    }
}

/// Merges two symbolic `AngleExpr`s, canceling when constant zero modulo `period`
/// and folding back to an unboxed numeric gate when constant non-zero.
///
/// @param lhs First symbolic angle expression.
/// @param rhs Second symbolic angle expression.
/// @param period Equivalence period ($2\pi$ or $4\pi$).
/// @param make_numeric Constructor for unboxed numeric gate.
/// @param make_param Constructor for symbolic parametric gate.
/// @return `PairCombination::Cancel` or `PairCombination::Merge`.
fn combine_symbolic_angle(
    lhs: &AngleExpr,
    rhs: &AngleExpr,
    period: f64,
    make_numeric: impl Fn(f64) -> Gate,
    make_param: impl Fn(AngleExpr) -> Gate,
) -> PairCombination {
    let sum = lhs.add(rhs);
    if let Some(val) = sum.as_constant() {
        let reduced = normalize_angle(val, period);
        if reduced.abs() < ANGLE_EPSILON {
            PairCombination::Cancel
        } else {
            PairCombination::Merge(make_numeric(reduced))
        }
    } else {
        PairCombination::Merge(make_param(sum))
    }
}

/// Normalizes an angle modulo `period` into the symmetric range `[-period/2, period/2)`.
///
/// @param angle Angle in radians.
/// @param period Equivalence period ($2\pi$ or $4\pi$).
/// @return Reduced angle in `[-period/2, period/2)`.
fn normalize_angle(angle: f64, period: f64) -> f64 {
    let mut reduced = angle.rem_euclid(period);
    if reduced >= period / 2.0 {
        reduced -= period;
    }
    reduced
}

/// Tests whether `angle` is within `ANGLE_EPSILON` of a multiple of `period`.
///
/// @param angle Angle in radians.
/// @param period Equivalence period ($2\pi$ or $4\pi$).
/// @return `true` when equivalent to zero rotation.
fn is_zero_mod(angle: f64, period: f64) -> bool {
    normalize_angle(angle, period).abs() < ANGLE_EPSILON
}
