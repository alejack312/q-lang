//! Core Quantum Intermediate Representation (IR) for `q-lang`.
//!
//! All high-level `.ql` surface constructs (dot-operator quantum walks, Grover
//! search, QFT, QPE, loops, and user `circuit`s) desugar into a flat, explicit
//! `Circuit` over dense integer `QubitId` slots. Optimization passes, the
//! statevector simulator, differential verification, and OpenQASM/TypeScript
//! code generators all consume this single canonical IR.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::param, std::fmt

use crate::ir::param::{AngleExpr, ParamDecl, ParamId};
use std::collections::HashMap;
use std::fmt;

/// Zero-based index identifying a physical/logical qubit inside a compiled `Circuit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct QubitId(usize);

impl QubitId {
    /// Constructs a `QubitId` from a zero-based index.
    ///
    /// @param index Zero-based qubit slot index.
    /// @return Immutable `QubitId`.
    pub fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the underlying zero-based qubit slot index.
    ///
    /// @return Qubit slot index.
    pub fn get_index(self) -> usize {
        self.0
    }
}

impl fmt::Display for QubitId {
    /// Formats a qubit identifier as `q[index]`.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "q[{}]", self.0)
    }
}

/// Zero-based index identifying a classical runtime bit slot inside a dynamic `Circuit`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct CBitId(usize);

impl CBitId {
    /// Constructs a `CBitId` from a zero-based index.
    ///
    /// @param index Zero-based classical bit slot index.
    /// @return Immutable `CBitId`.
    pub fn new(index: usize) -> Self {
        Self(index)
    }

    /// Returns the underlying zero-based classical bit slot index.
    ///
    /// @return Classical bit slot index.
    pub fn get_index(self) -> usize {
        self.0
    }
}

impl fmt::Display for CBitId {
    /// Formats a classical bit identifier as `c[index]`.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "c[{}]", self.0)
    }
}

/// Runtime classical boolean expression evaluated over mid-circuit measurement bits.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ClassicalExpr {
    /// True iff classical bit `c[id]` equals `1`.
    Bit(CBitId),
    /// True iff classical bit `c[id]` equals `value` (`0` or `1`).
    Eq(CBitId, u8),
    /// Logical negation `!inner`.
    Not(Box<ClassicalExpr>),
    /// Logical conjunction `lhs && rhs`.
    And(Box<ClassicalExpr>, Box<ClassicalExpr>),
    /// Logical disjunction `lhs || rhs`.
    Or(Box<ClassicalExpr>, Box<ClassicalExpr>),
}

impl ClassicalExpr {
    /// Evaluates this classical predicate against concrete classical bit values.
    ///
    /// @param cbits Slice of measured bit values (`0` or `1`) indexed by `CBitId`.
    /// @return Boolean truth value of the predicate.
    pub fn evaluate(&self, cbits: &[u8]) -> bool {
        match self {
            ClassicalExpr::Bit(id) => cbits.get(id.get_index()).copied().unwrap_or(0) != 0,
            ClassicalExpr::Eq(id, expected) => {
                cbits.get(id.get_index()).copied().unwrap_or(0) == *expected
            }
            ClassicalExpr::Not(inner) => !inner.evaluate(cbits),
            ClassicalExpr::And(lhs, rhs) => lhs.evaluate(cbits) && rhs.evaluate(cbits),
            ClassicalExpr::Or(lhs, rhs) => lhs.evaluate(cbits) || rhs.evaluate(cbits),
        }
    }
}

/// Structured Core Quantum IR operation supporting both static gates and dynamic feedback.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    /// Unitary gate, synthesized block, or open-system channel instruction.
    Gate(Gate),
    /// Mid-circuit computational-basis measurement writing outcome into classical bit `target`.
    MeasureBit { qubit: QubitId, target: CBitId },
    /// Active mid-circuit reset returning `qubit` to $|0\rangle$.
    Reset(QubitId),
    /// Runtime classical conditional branch conditioned on measured `CBitId` values.
    IfBit {
        condition: ClassicalExpr,
        then_ops: Vec<Op>,
        else_ops: Vec<Op>,
    },
    /// Bounded runtime classical feedback loop (repeat-until-success).
    WhileBit {
        condition: ClassicalExpr,
        max_iterations: usize,
        body: Vec<Op>,
    },
}

impl Op {
    /// Recursively binds all symbolic parameters inside this `Op` to concrete angles.
    ///
    /// @param values Concrete parameter vector indexed by `ParamId::get_index()`.
    /// @return Concrete `Op` with all `*Param` gates resolved to numeric gates, or `Err(String)`.
    pub fn bind_params(&self, values: &[f64]) -> Result<Op, String> {
        match self {
            Op::Gate(gate) => Ok(Op::Gate(gate.bind_params(values)?)),
            Op::MeasureBit { qubit, target } => Ok(Op::MeasureBit {
                qubit: *qubit,
                target: *target,
            }),
            Op::Reset(qubit) => Ok(Op::Reset(*qubit)),
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                let bound_then: Result<Vec<Op>, String> =
                    then_ops.iter().map(|op| op.bind_params(values)).collect();
                let bound_else: Result<Vec<Op>, String> =
                    else_ops.iter().map(|op| op.bind_params(values)).collect();
                Ok(Op::IfBit {
                    condition: condition.clone(),
                    then_ops: bound_then?,
                    else_ops: bound_else?,
                })
            }
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => {
                let bound_body: Result<Vec<Op>, String> =
                    body.iter().map(|op| op.bind_params(values)).collect();
                Ok(Op::WhileBit {
                    condition: condition.clone(),
                    max_iterations: *max_iterations,
                    body: bound_body?,
                })
            }
        }
    }

    /// Recursively shifts symbolic parameter `param` by `delta` radians inside this `Op`.
    ///
    /// @param param Parameter identifier to shift.
    /// @param delta Shift in radians.
    /// @return Shifted `Op`.
    pub fn shift_param(&self, param: ParamId, delta: f64) -> Op {
        match self {
            Op::Gate(gate) => Op::Gate(gate.shift_param(param, delta)),
            Op::MeasureBit { .. } | Op::Reset(_) => self.clone(),
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => Op::IfBit {
                condition: condition.clone(),
                then_ops: then_ops.iter().map(|op| op.shift_param(param, delta)).collect(),
                else_ops: else_ops.iter().map(|op| op.shift_param(param, delta)).collect(),
            },
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => Op::WhileBit {
                condition: condition.clone(),
                max_iterations: *max_iterations,
                body: body.iter().map(|op| op.shift_param(param, delta)).collect(),
            },
        }
    }
}

/// Complex amplitude pair `(re, im)` stored in IR unitary blocks and state preparations.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Amplitude {
    real: f64,
    imag: f64,
}

impl Amplitude {
    /// Constructs a complex amplitude from real and imaginary parts.
    ///
    /// @param real Real component.
    /// @param imag Imaginary component.
    /// @return Immutable `Amplitude`.
    pub fn new(real: f64, imag: f64) -> Self {
        Self { real, imag }
    }

    /// Returns the real component.
    ///
    /// @return Real part `f64`.
    pub fn get_real(self) -> f64 {
        self.real
    }

    /// Returns the imaginary component.
    ///
    /// @return Imaginary part `f64`.
    pub fn get_imag(self) -> f64 {
        self.imag
    }
}

/// Unitary quantum gate or synthesized unitary operator in the Core Quantum IR.
#[derive(Debug, Clone, PartialEq)]
pub enum Gate {
    /// Hadamard gate $H$.
    H(QubitId),
    /// Pauli-X (NOT) gate.
    X(QubitId),
    /// Pauli-Y gate.
    Y(QubitId),
    /// Pauli-Z gate.
    Z(QubitId),
    /// Phase gate $S = \text{diag}(1, i)$.
    S(QubitId),
    /// Inverse phase gate $S^\dagger = \text{diag}(1, -i)$.
    Sdg(QubitId),
    /// $\pi/8$ gate $T = \text{diag}(1, e^{i\pi/4})$.
    T(QubitId),
    /// Inverse $T$ gate $T^\dagger = \text{diag}(1, e^{-i\pi/4})$.
    Tdg(QubitId),
    /// X-axis rotation $R_x(\theta) = e^{-i\theta X/2}$ (angle in radians).
    Rx(QubitId, f64),
    /// Y-axis rotation $R_y(\theta) = e^{-i\theta Y/2}$ (angle in radians).
    Ry(QubitId, f64),
    /// Z-axis rotation $R_z(\theta) = e^{-i\theta Z/2}$ (angle in radians).
    Rz(QubitId, f64),
    /// Diagonal phase gate $P(\theta) = \text{diag}(1, e^{i\theta})$ (angle in radians).
    Phase(QubitId, f64),
    /// Controlled-NOT gate.
    Cx { control: QubitId, target: QubitId },
    /// Controlled-Z gate.
    Cz { control: QubitId, target: QubitId },
    /// Controlled phase gate $CP(\theta)$ applying $e^{i\theta}$ to $|11\rangle$.
    CPhase {
        control: QubitId,
        target: QubitId,
        angle: f64,
    },
    /// Symbolic X-axis rotation $R_x(\theta(\vec{p}))$.
    RxParam(QubitId, AngleExpr),
    /// Symbolic Y-axis rotation $R_y(\theta(\vec{p}))$.
    RyParam(QubitId, AngleExpr),
    /// Symbolic Z-axis rotation $R_z(\theta(\vec{p}))$.
    RzParam(QubitId, AngleExpr),
    /// Symbolic diagonal phase gate $P(\theta(\vec{p}))$.
    PhaseParam(QubitId, AngleExpr),
    /// Symbolic controlled phase gate $CP(\theta(\vec{p}))$.
    CPhaseParam {
        control: QubitId,
        target: QubitId,
        angle: AngleExpr,
    },
    /// Two-qubit SWAP gate.
    Swap(QubitId, QubitId),
    /// Doubly-controlled NOT (Toffoli) gate.
    Ccx {
        control_a: QubitId,
        control_b: QubitId,
        target: QubitId,
    },
    /// Exact state preparation replacing amplitudes on `qubits` (used for irregular graph walks).
    StatePrep {
        label: String,
        qubits: Vec<QubitId>,
        amplitudes: Vec<Amplitude>,
    },
    /// Synthesized dense unitary operator acting on `qubits` (row-major $2^k \times 2^k$ matrix).
    UnitaryMatrix {
        label: String,
        qubits: Vec<QubitId>,
        dimension: usize,
        entries: Vec<Amplitude>,
    },
    /// Non-unitary CPTP quantum channel $\Lambda(\rho) = \sum_m K_m \rho K_m^\dagger$ acting on `qubits`.
    Channel {
        label: String,
        qubits: Vec<QubitId>,
        dimension: usize,
        kraus_operators: Vec<Vec<Amplitude>>,
    },
    /// Mixed or pure density-matrix state preparation on `qubits` (row-major $2^k \times 2^k$ matrix).
    DensityPrep {
        label: String,
        qubits: Vec<QubitId>,
        dimension: usize,
        entries: Vec<Amplitude>,
    },
}

impl Gate {
    /// Returns the list of `QubitId`s touched by this gate.
    ///
    /// @return Vector of qubit identifiers read or modified by this gate.
    pub fn get_qubits(&self) -> Vec<QubitId> {
        match self {
            Gate::H(q)
            | Gate::X(q)
            | Gate::Y(q)
            | Gate::Z(q)
            | Gate::S(q)
            | Gate::Sdg(q)
            | Gate::T(q)
            | Gate::Tdg(q)
            | Gate::Rx(q, _)
            | Gate::Ry(q, _)
            | Gate::Rz(q, _)
            | Gate::Phase(q, _)
            | Gate::RxParam(q, _)
            | Gate::RyParam(q, _)
            | Gate::RzParam(q, _)
            | Gate::PhaseParam(q, _) => vec![*q],
            Gate::Cx { control, target }
            | Gate::Cz { control, target }
            | Gate::CPhase {
                control, target, ..
            }
            | Gate::CPhaseParam {
                control, target, ..
            } => vec![*control, *target],
            Gate::Swap(a, b) => vec![*a, *b],
            Gate::Ccx {
                control_a,
                control_b,
                target,
            } => vec![*control_a, *control_b, *target],
            Gate::StatePrep { qubits, .. }
            | Gate::UnitaryMatrix { qubits, .. }
            | Gate::Channel { qubits, .. }
            | Gate::DensityPrep { qubits, .. } => qubits.clone(),
        }
    }

    /// Returns the exact unitary adjoint $G^\dagger$ of this gate, or `None` for non-unitary ops.
    ///
    /// Self-inverse gates (`H`, `X`, `Y`, `Z`, `Cx`, `Cz`, `Swap`, `Ccx`) return `Some(self.clone())`,
    /// `S`/`Sdg` and `T`/`Tdg` swap, parametric rotations negate their angle, and `UnitaryMatrix`
    /// returns the conjugate transpose $U^\dagger$. Non-unitary `Channel`, `DensityPrep`, and
    /// `StatePrep` instructions return `None`.
    ///
    /// @return `Some(Gate)` representing $G^\dagger$, or `None` if non-unitary.
    pub fn adjoint(&self) -> Option<Gate> {
        match self {
            Gate::H(_)
            | Gate::X(_)
            | Gate::Y(_)
            | Gate::Z(_)
            | Gate::Cx { .. }
            | Gate::Cz { .. }
            | Gate::Swap(_, _)
            | Gate::Ccx { .. } => Some(self.clone()),
            Gate::S(q) => Some(Gate::Sdg(*q)),
            Gate::Sdg(q) => Some(Gate::S(*q)),
            Gate::T(q) => Some(Gate::Tdg(*q)),
            Gate::Tdg(q) => Some(Gate::T(*q)),
            Gate::Rx(q, theta) => Some(Gate::Rx(*q, -*theta)),
            Gate::Ry(q, theta) => Some(Gate::Ry(*q, -*theta)),
            Gate::Rz(q, theta) => Some(Gate::Rz(*q, -*theta)),
            Gate::Phase(q, theta) => Some(Gate::Phase(*q, -*theta)),
            Gate::CPhase {
                control,
                target,
                angle,
            } => Some(Gate::CPhase {
                control: *control,
                target: *target,
                angle: -*angle,
            }),
            Gate::RxParam(q, expr) => Some(Gate::RxParam(*q, expr.neg())),
            Gate::RyParam(q, expr) => Some(Gate::RyParam(*q, expr.neg())),
            Gate::RzParam(q, expr) => Some(Gate::RzParam(*q, expr.neg())),
            Gate::PhaseParam(q, expr) => Some(Gate::PhaseParam(*q, expr.neg())),
            Gate::CPhaseParam {
                control,
                target,
                angle,
            } => Some(Gate::CPhaseParam {
                control: *control,
                target: *target,
                angle: angle.neg(),
            }),
            Gate::UnitaryMatrix {
                label,
                qubits,
                dimension,
                entries,
            } => {
                let d = *dimension;
                if entries.len() != d.checked_mul(d)? {
                    return None;
                }
                let mut dagger = Vec::with_capacity(entries.len());
                for r in 0..d {
                    for c in 0..d {
                        let entry = entries[c * d + r];
                        dagger.push(Amplitude::new(entry.get_real(), -entry.get_imag()));
                    }
                }
                Some(Gate::UnitaryMatrix {
                    label: format!("{}_dag", label),
                    qubits: qubits.clone(),
                    dimension: d,
                    entries: dagger,
                })
            }
            Gate::Channel { .. } | Gate::DensityPrep { .. } | Gate::StatePrep { .. } => None,
        }
    }

    /// Returns `true` if this gate is a classical basis-preserving permutation (`X`, `Cx`, `Ccx`, `Swap`).
    ///
    /// @return Whether the gate is strictly `qfree`.
    pub fn is_qfree(&self) -> bool {
        matches!(
            self,
            Gate::X(_) | Gate::Cx { .. } | Gate::Ccx { .. } | Gate::Swap(_, _)
        )
    }

    /// Returns `true` if this gate is diagonal in the computational basis (preserves basis states up to phase).
    ///
    /// @return Whether the gate is diagonal (`Z`, `S`, `Sdg`, `T`, `Tdg`, `Rz`, `Phase`, `Cz`, `CPhase`, and symbolic counterparts).
    pub fn is_diagonal(&self) -> bool {
        matches!(
            self,
            Gate::Z(_)
                | Gate::S(_)
                | Gate::Sdg(_)
                | Gate::T(_)
                | Gate::Tdg(_)
                | Gate::Rz(_, _)
                | Gate::Phase(_, _)
                | Gate::Cz { .. }
                | Gate::CPhase { .. }
                | Gate::RzParam(_, _)
                | Gate::PhaseParam(_, _)
                | Gate::CPhaseParam { .. }
        )
    }

    /// Returns `true` if this gate is unitary (neither a Kraus `Channel` nor `DensityPrep`).
    ///
    /// @return Whether the gate is measurement-free and channel-free (`mfree`).
    pub fn is_mfree(&self) -> bool {
        !matches!(self, Gate::Channel { .. } | Gate::DensityPrep { .. })
    }

    /// Returns `true` if this gate carries an unbound symbolic `AngleExpr`.
    ///
    /// @return `true` for `RxParam`, `RyParam`, `RzParam`, `PhaseParam`, `CPhaseParam`.
    pub fn is_parametric(&self) -> bool {
        matches!(
            self,
            Gate::RxParam(_, _)
                | Gate::RyParam(_, _)
                | Gate::RzParam(_, _)
                | Gate::PhaseParam(_, _)
                | Gate::CPhaseParam { .. }
        )
    }

    /// Evaluates any symbolic `AngleExpr` on this gate using `values` and lowers it to an unboxed numeric gate.
    ///
    /// @param values Concrete parameter vector indexed by `ParamId::get_index()`.
    /// @return Concrete numeric `Gate` or `Err(String)` if parameter evaluation fails.
    pub fn bind_params(&self, values: &[f64]) -> Result<Gate, String> {
        match self {
            Gate::RxParam(q, expr) => Ok(Gate::Rx(*q, expr.evaluate(values)?)),
            Gate::RyParam(q, expr) => Ok(Gate::Ry(*q, expr.evaluate(values)?)),
            Gate::RzParam(q, expr) => Ok(Gate::Rz(*q, expr.evaluate(values)?)),
            Gate::PhaseParam(q, expr) => Ok(Gate::Phase(*q, expr.evaluate(values)?)),
            Gate::CPhaseParam {
                control,
                target,
                angle,
            } => Ok(Gate::CPhase {
                control: *control,
                target: *target,
                angle: angle.evaluate(values)?,
            }),
            other => Ok(other.clone()),
        }
    }

    /// Symbolically shifts parameter `param` by `delta` radians inside this gate.
    ///
    /// @param param Parameter identifier to shift.
    /// @param delta Shift amount in radians.
    /// @return Shifted `Gate` (unchanged for non-parametric gates).
    pub fn shift_param(&self, param: ParamId, delta: f64) -> Gate {
        match self {
            Gate::RxParam(q, expr) => Gate::RxParam(*q, expr.shift_param(param, delta)),
            Gate::RyParam(q, expr) => Gate::RyParam(*q, expr.shift_param(param, delta)),
            Gate::RzParam(q, expr) => Gate::RzParam(*q, expr.shift_param(param, delta)),
            Gate::PhaseParam(q, expr) => Gate::PhaseParam(*q, expr.shift_param(param, delta)),
            Gate::CPhaseParam {
                control,
                target,
                angle,
            } => Gate::CPhaseParam {
                control: *control,
                target: *target,
                angle: angle.shift_param(param, delta),
            },
            other => other.clone(),
        }
    }

    /// Returns a reference to this gate's symbolic `AngleExpr` if it is a parametric gate.
    ///
    /// @return `Some(&AngleExpr)` for `*Param` gates, `None` otherwise.
    pub fn get_param_angle(&self) -> Option<&AngleExpr> {
        match self {
            Gate::RxParam(_, expr)
            | Gate::RyParam(_, expr)
            | Gate::RzParam(_, expr)
            | Gate::PhaseParam(_, expr)
            | Gate::CPhaseParam { angle: expr, .. } => Some(expr),
            _ => None,
        }
    }

    /// Evaluates this gate with an explicit additive angle offset `angle_delta` applied directly to its own angle.
    ///
    /// @param values Concrete parameter vector.
    /// @param angle_delta Additional offset in radians added to this gate's rotation angle.
    /// @return Concrete numeric `Gate` or `Err(String)`.
    pub fn bind_params_with_angle_delta(
        &self,
        values: &[f64],
        angle_delta: f64,
    ) -> Result<Gate, String> {
        match self {
            Gate::RxParam(q, expr) => Ok(Gate::Rx(*q, expr.evaluate(values)? + angle_delta)),
            Gate::RyParam(q, expr) => Ok(Gate::Ry(*q, expr.evaluate(values)? + angle_delta)),
            Gate::RzParam(q, expr) => Ok(Gate::Rz(*q, expr.evaluate(values)? + angle_delta)),
            Gate::PhaseParam(q, expr) => Ok(Gate::Phase(*q, expr.evaluate(values)? + angle_delta)),
            Gate::CPhaseParam {
                control,
                target,
                angle,
            } => Ok(Gate::CPhase {
                control: *control,
                target: *target,
                angle: angle.evaluate(values)? + angle_delta,
            }),
            other => Ok(other.clone()),
        }
    }
}

/// High-level semantic classification of a compiled measurement readout.
#[derive(Debug, Clone, PartialEq)]
pub enum ReadoutKind {
    /// Raw computational-basis bitstring measurement.
    Bitstring,
    /// Graph quantum walk readout over vertex qubits (marginalizing coin qubits if present).
    GraphWalk {
        num_vertices: usize,
        marked_vertices: Vec<usize>,
        algorithm: String,
    },
    /// Grover quantum search readout over item indices.
    QuantumSearch {
        num_items: usize,
        marked_indices: Vec<usize>,
        iterations: usize,
    },
    /// Quantum Phase Estimation readout decoding measured bits into $\phi \in [0, 1)$.
    PhaseEstimation {
        precision_qubits: usize,
        expected_phase: f64,
    },
    /// Generalized POVM measurement $\{M_i \ge 0, \sum_i M_i = I\}$ on `qubits`.
    Povm {
        label: String,
        dimension: usize,
        effects: Vec<Vec<Amplitude>>,
    },
}

/// Named measurement record produced by a compiled `.ql` program.
#[derive(Debug, Clone, PartialEq)]
pub struct Readout {
    name: String,
    qubits: Vec<QubitId>,
    kind: ReadoutKind,
}

impl Readout {
    /// Constructs a new named readout specification.
    ///
    /// @param name Binding or label associated with this measurement output.
    /// @param qubits Ordered qubits read out (index 0 is LSB or vertex bit 0 per convention).
    /// @param kind High-level interpretation of the measured qubits.
    /// @return Immutable `Readout`.
    pub fn new(name: impl Into<String>, qubits: Vec<QubitId>, kind: ReadoutKind) -> Self {
        Self {
            name: name.into(),
            qubits,
            kind,
        }
    }

    /// Returns the readout binding name.
    ///
    /// @return Readout name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the measured qubit slice.
    ///
    /// @return Slice of `QubitId`.
    pub fn get_qubits(&self) -> &[QubitId] {
        &self.qubits
    }

    /// Returns the high-level semantic kind of this readout.
    ///
    /// @return Reference to `ReadoutKind`.
    pub fn get_kind(&self) -> &ReadoutKind {
        &self.kind
    }
}

/// Sequential Core Quantum IR representation of a compiled `.ql` program or sub-circuit.
#[derive(Debug, Clone, PartialEq)]
pub struct Circuit {
    name: String,
    num_qubits: usize,
    num_cbits: usize,
    ops: Vec<Op>,
    gates: Vec<Gate>,
    readouts: Vec<Readout>,
    uncomputed_ancillas: Vec<QubitId>,
    params: Vec<ParamDecl>,
}

impl Circuit {
    /// Constructs a new empty `Circuit`.
    ///
    /// @param name Logical circuit or program name.
    /// @return Empty `Circuit` with zero allocated qubits and classical bits.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            num_qubits: 0,
            num_cbits: 0,
            ops: Vec::new(),
            gates: Vec::new(),
            readouts: Vec::new(),
            uncomputed_ancillas: Vec::new(),
            params: Vec::new(),
        }
    }

    /// Constructs a static `Circuit` from explicit gate components (backward-compatible helper).
    ///
    /// @param name Logical circuit name.
    /// @param num_qubits Total allocated qubit count.
    /// @param gates Ordered gate sequence.
    /// @param readouts Declared measurement readouts.
    /// @return Constructed `Circuit`.
    pub fn from_parts(
        name: impl Into<String>,
        num_qubits: usize,
        gates: Vec<Gate>,
        readouts: Vec<Readout>,
    ) -> Self {
        Self::from_parts_with_ancillas(name, num_qubits, gates, readouts, Vec::new())
    }

    /// Constructs a static `Circuit` from explicit components including automatically uncomputed ancilla metadata.
    ///
    /// @param name Logical circuit name.
    /// @param num_qubits Total allocated qubit count.
    /// @param gates Ordered gate sequence.
    /// @param readouts Declared measurement readouts.
    /// @param uncomputed_ancillas Local ancilla qubits automatically restored to $|0\rangle$.
    /// @return Constructed `Circuit`.
    pub fn from_parts_with_ancillas(
        name: impl Into<String>,
        num_qubits: usize,
        gates: Vec<Gate>,
        readouts: Vec<Readout>,
        uncomputed_ancillas: Vec<QubitId>,
    ) -> Self {
        let ops: Vec<Op> = gates.iter().cloned().map(Op::Gate).collect();
        Self {
            name: name.into(),
            num_qubits,
            num_cbits: 0,
            ops,
            gates,
            readouts,
            uncomputed_ancillas,
            params: Vec::new(),
        }
    }

    /// Constructs a `Circuit` from structured `Op` instructions (supporting dynamic feedback).
    ///
    /// @param name Logical circuit name.
    /// @param num_qubits Total allocated qubit count.
    /// @param num_cbits Total allocated classical bit count.
    /// @param ops Ordered structured `Op` sequence.
    /// @param readouts Declared terminal measurement readouts.
    /// @return Constructed `Circuit`.
    pub fn from_ops(
        name: impl Into<String>,
        num_qubits: usize,
        num_cbits: usize,
        ops: Vec<Op>,
        readouts: Vec<Readout>,
    ) -> Self {
        Self::from_ops_with_ancillas(name, num_qubits, num_cbits, ops, readouts, Vec::new())
    }

    /// Constructs a `Circuit` from structured `Op` instructions including uncomputed ancilla metadata.
    ///
    /// @param name Logical circuit name.
    /// @param num_qubits Total allocated qubit count.
    /// @param num_cbits Total allocated classical bit count.
    /// @param ops Ordered structured `Op` sequence.
    /// @param readouts Declared terminal measurement readouts.
    /// @param uncomputed_ancillas Local ancilla qubits automatically restored to $|0\rangle$.
    /// @return Constructed `Circuit`.
    pub fn from_ops_with_ancillas(
        name: impl Into<String>,
        num_qubits: usize,
        num_cbits: usize,
        ops: Vec<Op>,
        readouts: Vec<Readout>,
        uncomputed_ancillas: Vec<QubitId>,
    ) -> Self {
        let mut gates = Vec::new();
        collect_gates_from_ops(&ops, &mut gates);
        Self {
            name: name.into(),
            num_qubits,
            num_cbits,
            ops,
            gates,
            readouts,
            uncomputed_ancillas,
            params: Vec::new(),
        }
    }

    /// Attaches symbolic parameter declarations to this `Circuit` (builder helper).
    ///
    /// @param params Ordered symbolic `ParamDecl` declarations.
    /// @return Updated `Circuit`.
    pub fn with_params(mut self, params: Vec<ParamDecl>) -> Self {
        self.params = params;
        self
    }

    /// Allocates a new symbolic variational parameter and returns its `ParamId`.
    ///
    /// @param name Parameter name (e.g., `"theta"` or `"theta_0"`).
    /// @return Newly allocated `ParamId`.
    pub fn allocate_param(&mut self, name: impl Into<String>) -> ParamId {
        let id = ParamId::new(self.params.len());
        self.params.push(ParamDecl::new(id, name));
        id
    }

    /// Returns the slice of declared symbolic parameters on this `Circuit`.
    ///
    /// @return Slice of `ParamDecl`.
    pub fn get_params(&self) -> &[ParamDecl] {
        &self.params
    }

    /// Returns `true` if this circuit declares symbolic parameters or contains any parametric gate.
    ///
    /// @return `true` when symbolic parameters are present.
    pub fn is_parametric(&self) -> bool {
        !self.params.is_empty() || self.gates.iter().any(Gate::is_parametric)
    }

    /// Binds all symbolic parameters to concrete values `values` and returns a pure numeric `Circuit`.
    ///
    /// Preserves `num_qubits`, `num_cbits`, `readouts`, and `uncomputed_ancillas`, clearing `params`.
    ///
    /// @param values Slice of concrete parameter values in radians matching `self.get_params().len()`.
    /// @return Bound numeric `Circuit` or `Err(String)` on length mismatch or non-finite values.
    pub fn bind(&self, values: &[f64]) -> Result<Circuit, String> {
        if values.len() != self.params.len() {
            return Err(format!(
                "Parameter binding length mismatch for circuit '{}': expected {} parameter(s), got {}",
                self.name,
                self.params.len(),
                values.len()
            ));
        }
        for (idx, &val) in values.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!(
                    "Parameter '{}' (index {}) bound to non-finite value {}",
                    self.params[idx].get_name(),
                    idx,
                    val
                ));
            }
        }
        let bound_ops: Result<Vec<Op>, String> =
            self.ops.iter().map(|op| op.bind_params(values)).collect();
        Ok(Circuit::from_ops_with_ancillas(
            self.name.clone(),
            self.num_qubits,
            self.num_cbits,
            bound_ops?,
            self.readouts.clone(),
            self.uncomputed_ancillas.clone(),
        ))
    }

    /// Binds all symbolic parameters by parameter name and returns a pure numeric `Circuit`.
    ///
    /// @param bindings Slice of `(param_name, radians_value)` pairs.
    /// @return Bound numeric `Circuit` or `Err(String)` if any name is unknown, duplicated, or missing.
    pub fn bind_named(&self, bindings: &[(String, f64)]) -> Result<Circuit, String> {
        let mut name_to_idx: HashMap<&str, usize> = HashMap::with_capacity(self.params.len());
        for (idx, decl) in self.params.iter().enumerate() {
            name_to_idx.insert(decl.get_name(), idx);
        }

        let mut values: Vec<Option<f64>> = vec![None; self.params.len()];
        for (name, val) in bindings {
            let Some(&idx) = name_to_idx.get(name.as_str()) else {
                return Err(format!(
                    "Unknown parameter '{}' for circuit '{}'",
                    name, self.name
                ));
            };
            if values[idx].is_some() {
                return Err(format!(
                    "Duplicate binding for parameter '{}' in circuit '{}'",
                    name, self.name
                ));
            }
            values[idx] = Some(*val);
        }

        let mut resolved = Vec::with_capacity(self.params.len());
        for (idx, slot) in values.into_iter().enumerate() {
            match slot {
                Some(v) => resolved.push(v),
                None => {
                    return Err(format!(
                        "Missing binding for parameter '{}' (index {}) in circuit '{}'",
                        self.params[idx].get_name(),
                        idx,
                        self.name
                    ));
                }
            }
        }
        self.bind(&resolved)
    }

    /// Produces the bound `(plus, minus)` circuit pair at $\vec{\theta} + s e_i$ and $\vec{\theta} - s e_i$.
    ///
    /// @param param_id Target parameter identifier to shift.
    /// @param values Base concrete parameter vector $\vec{\theta}$.
    /// @param shift Shift amount $s$ in radians (typically $\pi / 2$).
    /// @return `Ok((plus_circuit, minus_circuit))` or `Err(String)` on invalid parameter or shift.
    pub fn parameter_shift_pair(
        &self,
        param_id: ParamId,
        values: &[f64],
        shift: f64,
    ) -> Result<(Circuit, Circuit), String> {
        let idx = param_id.get_index();
        if idx >= self.params.len() {
            return Err(format!(
                "Parameter index {} out of bounds for circuit '{}' ({} parameter(s))",
                idx,
                self.name,
                self.params.len()
            ));
        }
        if values.len() != self.params.len() {
            return Err(format!(
                "Parameter binding length mismatch for circuit '{}': expected {} parameter(s), got {}",
                self.name,
                self.params.len(),
                values.len()
            ));
        }
        if !shift.is_finite() || shift.sin().abs() < 1e-12 {
            return Err(format!(
                "Invalid parameter-shift delta {}: must be finite with sin(shift) != 0",
                shift
            ));
        }
        let mut plus_vals = values.to_vec();
        let mut minus_vals = values.to_vec();
        plus_vals[idx] += shift;
        minus_vals[idx] -= shift;
        Ok((self.bind(&plus_vals)?, self.bind(&minus_vals)?))
    }

    /// Generates exact chain-rule parameter-shift circuit terms for differentiating with respect to `param_id`.
    ///
    /// For every static gate occurrence $g$ whose symbolic angle depends on `param_id` with linear
    /// coefficient $\alpha \neq 0$, returns `(weight, plus_circuit, minus_circuit)` where
    /// $\text{weight} = \alpha / (2 \sin s)$ and `plus_circuit`/`minus_circuit` shift only gate $g$'s
    /// rotation angle by $\pm s$. Summing $\text{weight} \cdot (f(\text{plus}) - f(\text{minus}))$
    /// yields the exact analytic partial derivative $\partial f / \partial \theta_{\text{param}}$
    /// even when a parameter is shared across multiple gates or multiplied by arbitrary scalars.
    ///
    /// @param param_id Target parameter identifier to differentiate with respect to.
    /// @param values Base concrete parameter vector $\vec{\theta}$.
    /// @param shift Shift amount $s$ in radians (typically $\pi / 2$).
    /// @return Vector of `(weight, plus_circuit, minus_circuit)` tuples or `Err(String)`.
    pub fn parameter_shift_terms(
        &self,
        param_id: ParamId,
        values: &[f64],
        shift: f64,
    ) -> Result<Vec<(f64, Circuit, Circuit)>, String> {
        let idx = param_id.get_index();
        if idx >= self.params.len() {
            return Err(format!(
                "Parameter index {} out of bounds for circuit '{}' ({} parameter(s))",
                idx,
                self.name,
                self.params.len()
            ));
        }
        if values.len() != self.params.len() {
            return Err(format!(
                "Parameter binding length mismatch for circuit '{}': expected {} parameter(s), got {}",
                self.name,
                self.params.len(),
                values.len()
            ));
        }
        if !shift.is_finite() || shift.sin().abs() < 1e-12 {
            return Err(format!(
                "Invalid parameter-shift delta {}: must be finite with sin(shift) != 0",
                shift
            ));
        }
        for (p_idx, &val) in values.iter().enumerate() {
            if !val.is_finite() {
                return Err(format!(
                    "Parameter '{}' (index {}) bound to non-finite value {}",
                    self.params[p_idx].get_name(),
                    p_idx,
                    val
                ));
            }
        }
        if self.is_dynamic() {
            return Err(
                "Per-gate parameter_shift_terms requires a static circuit without dynamic control flow"
                    .to_string(),
            );
        }

        let inv_denom = 1.0 / (2.0 * shift.sin());
        let base_gates: Result<Vec<Gate>, String> =
            self.gates.iter().map(|g| g.bind_params(values)).collect();
        let base_gates = base_gates?;

        let mut terms = Vec::new();
        for (gate_idx, orig_gate) in self.gates.iter().enumerate() {
            let Some(angle_expr) = orig_gate.get_param_angle() else {
                continue;
            };
            let coeff = angle_expr.coeff_of(param_id);
            if coeff == 0.0 {
                continue;
            }
            let mut plus_gates = base_gates.clone();
            let mut minus_gates = base_gates.clone();
            plus_gates[gate_idx] = orig_gate.bind_params_with_angle_delta(values, shift)?;
            minus_gates[gate_idx] = orig_gate.bind_params_with_angle_delta(values, -shift)?;

            let plus_circuit = Circuit::from_parts_with_ancillas(
                self.name.clone(),
                self.num_qubits,
                plus_gates,
                self.readouts.clone(),
                self.uncomputed_ancillas.clone(),
            );
            let minus_circuit = Circuit::from_parts_with_ancillas(
                self.name.clone(),
                self.num_qubits,
                minus_gates,
                self.readouts.clone(),
                self.uncomputed_ancillas.clone(),
            );
            terms.push((coeff * inv_denom, plus_circuit, minus_circuit));
        }

        Ok(terms)
    }

    /// Records a local ancilla `QubitId` that was automatically uncomputed back to $|0\rangle$.
    ///
    /// @param qubit Automatically uncomputed ancilla qubit identifier.
    pub fn record_uncomputed_ancilla(&mut self, qubit: QubitId) {
        if !self.uncomputed_ancillas.contains(&qubit) {
            self.uncomputed_ancillas.push(qubit);
        }
    }

    /// Removes `qubit` from the uncomputed-ancilla list (e.g., when a recycled wire is
    /// re-acquired for a new allocation before being uncomputed again).
    ///
    /// @param qubit Qubit identifier to remove.
    pub fn unmark_uncomputed_ancilla(&mut self, qubit: QubitId) {
        self.uncomputed_ancillas.retain(|&q| q != qubit);
    }

    /// Returns the slice of local ancilla `QubitId`s automatically uncomputed during lowering.
    ///
    /// @return Slice of uncomputed ancilla `QubitId`s.
    pub fn get_uncomputed_ancillas(&self) -> &[QubitId] {
        &self.uncomputed_ancillas
    }

    /// Removes and returns all gates starting at `start_index` (synchronizing `ops` for static circuits).
    ///
    /// @param start_index Starting index in the gate/op buffer.
    /// @return Drained tail of `Gate` instructions.
    pub fn drain_gates_from(&mut self, start_index: usize) -> Vec<Gate> {
        let drained_ops = self.drain_ops_from(start_index);
        let mut drained_gates = Vec::new();
        collect_gates_from_ops(&drained_ops, &mut drained_gates);
        drained_gates
    }

    /// Allocates one fresh qubit initialized to $|0\rangle$ and returns its `QubitId`.
    ///
    /// @return Newly allocated `QubitId`.
    pub fn allocate_qubit(&mut self) -> QubitId {
        let id = QubitId::new(self.num_qubits);
        self.num_qubits += 1;
        id
    }

    /// Allocates `count` contiguous fresh qubits initialized to $|0\rangle$.
    ///
    /// @param count Number of qubits to allocate.
    /// @return Vector of `QubitId`s in allocation order.
    pub fn allocate_register(&mut self, count: usize) -> Vec<QubitId> {
        (0..count).map(|_| self.allocate_qubit()).collect()
    }

    /// Allocates one fresh classical runtime bit initialized to `0` and returns its `CBitId`.
    ///
    /// @return Newly allocated `CBitId`.
    pub fn allocate_cbit(&mut self) -> CBitId {
        let id = CBitId::new(self.num_cbits);
        self.num_cbits += 1;
        id
    }

    /// Appends a single `Gate` to the circuit.
    ///
    /// @param gate Quantum gate instruction to emit.
    pub fn push_gate(&mut self, gate: Gate) {
        self.ops.push(Op::Gate(gate.clone()));
        self.gates.push(gate);
    }

    /// Appends a structured `Op` instruction (gate, measurement, reset, or control-flow) to the circuit.
    ///
    /// @param op Structured IR operation to emit.
    pub fn push_op(&mut self, op: Op) {
        collect_gates_from_op(&op, &mut self.gates);
        self.ops.push(op);
    }

    /// Drains all operations emitted at or after `start_index`, keeping the flat `gates` view synchronized.
    ///
    /// @param start_index Starting index in `self.ops`.
    /// @return Drained `Vec<Op>`.
    pub fn drain_ops_from(&mut self, start_index: usize) -> Vec<Op> {
        let drained: Vec<Op> = self.ops.drain(start_index..).collect();
        self.gates.clear();
        collect_gates_from_ops(&self.ops, &mut self.gates);
        drained
    }

    /// Registers a named measurement readout on a subset of allocated qubits.
    ///
    /// @param readout Measurement descriptor.
    pub fn push_readout(&mut self, readout: Readout) {
        self.readouts.push(readout);
    }

    /// Renames the most recently added readout matching `old_name` to `new_name`.
    ///
    /// @param old_name Existing readout label.
    /// @param new_name Replacement readout label.
    /// @return `true` if a matching readout was renamed, `false` otherwise.
    pub fn rename_last_readout(&mut self, old_name: &str, new_name: &str) -> bool {
        if let Some(slot) = self
            .readouts
            .iter_mut()
            .rev()
            .find(|r| r.get_name() == old_name)
        {
            *slot = Readout::new(
                new_name.to_string(),
                slot.get_qubits().to_vec(),
                slot.get_kind().clone(),
            );
            true
        } else {
            false
        }
    }

    /// Returns the circuit name.
    ///
    /// @return Name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the total number of allocated qubits.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the total number of allocated classical runtime bits.
    ///
    /// @return Classical bit count.
    pub fn get_num_cbits(&self) -> usize {
        self.num_cbits
    }

    /// Returns an immutable slice of all structured operations in execution order.
    ///
    /// @return Slice of `Op`.
    pub fn get_ops(&self) -> &[Op] {
        &self.ops
    }

    /// Returns an immutable slice of all gates (exact flat sequence for static circuits,
    /// or flattened gate inventory across blocks for dynamic circuits).
    ///
    /// @return Slice of `Gate`.
    pub fn get_gates(&self) -> &[Gate] {
        &self.gates
    }

    /// Returns the flat gate sequence if this circuit is purely static, or `None` if dynamic.
    ///
    /// @return `Some(Vec<Gate>)` for static circuits, `None` for circuits with mid-circuit control flow.
    pub fn flatten_static_gates(&self) -> Option<Vec<Gate>> {
        if self.is_dynamic() {
            None
        } else {
            Some(self.gates.clone())
        }
    }

    /// Returns an immutable slice of all registered measurement readouts.
    ///
    /// @return Slice of `Readout`.
    pub fn get_readouts(&self) -> &[Readout] {
        &self.readouts
    }

    /// Returns `true` if this circuit contains any mid-circuit measurement, reset, or runtime classical control flow.
    ///
    /// @return `true` for dynamic circuits, `false` for static circuits.
    pub fn is_dynamic(&self) -> bool {
        self.num_cbits > 0 || ops_contain_dynamic(&self.ops)
    }

    /// Returns `true` if this circuit contains any open-system (non-unitary) instruction
    /// such as a Kraus `Channel` or mixed-state `DensityPrep`.
    ///
    /// @return `true` when density-matrix simulation is required, `false` for pure unitary circuits.
    pub fn is_noisy(&self) -> bool {
        self.gates
            .iter()
            .any(|g| matches!(g, Gate::Channel { .. } | Gate::DensityPrep { .. }))
    }

    /// Computes the circuit depth (longest dependency chain over qubits, branching conservatively over `IfBit`).
    ///
    /// @return Circuit depth in instruction layers.
    pub fn compute_depth(&self) -> usize {
        let mut layer = vec![0usize; self.num_qubits];
        compute_ops_depth(&self.ops, &mut layer)
    }
}

/// Recursively collects all `Gate` instructions from a slice of `Op`s into `out`.
///
/// @param ops Slice of structured operations.
/// @param out Output gate accumulator.
fn collect_gates_from_ops(ops: &[Op], out: &mut Vec<Gate>) {
    for op in ops {
        collect_gates_from_op(op, out);
    }
}

/// Recursively collects all `Gate` instructions from a single `Op` into `out`.
///
/// @param op Structured operation.
/// @param out Output gate accumulator.
fn collect_gates_from_op(op: &Op, out: &mut Vec<Gate>) {
    match op {
        Op::Gate(g) => out.push(g.clone()),
        Op::MeasureBit { .. } | Op::Reset(_) => {}
        Op::IfBit {
            then_ops, else_ops, ..
        } => {
            collect_gates_from_ops(then_ops, out);
            collect_gates_from_ops(else_ops, out);
        }
        Op::WhileBit { body, .. } => {
            collect_gates_from_ops(body, out);
        }
    }
}

/// Tests whether an `Op` slice contains any dynamic mid-circuit instruction.
///
/// @param ops Slice of structured operations.
/// @return `true` if any `MeasureBit`, `Reset`, `IfBit`, or `WhileBit` is present.
fn ops_contain_dynamic(ops: &[Op]) -> bool {
    ops.iter().any(|op| !matches!(op, Op::Gate(_)))
}

/// Computes worst-case circuit depth recursively over `ops`, updating per-qubit layer watermarks.
///
/// @param ops Slice of structured operations.
/// @param layer Mutable per-qubit layer depth array.
/// @return Maximum depth reached across all qubits.
fn compute_ops_depth(ops: &[Op], layer: &mut [usize]) -> usize {
    let mut max_depth = layer.iter().copied().max().unwrap_or(0);
    for op in ops {
        match op {
            Op::Gate(gate) => {
                let qubits = gate.get_qubits();
                let start_layer = qubits
                    .iter()
                    .map(|q| layer[q.get_index()])
                    .max()
                    .unwrap_or(0);
                let next_layer = start_layer + 1;
                for q in qubits {
                    layer[q.get_index()] = next_layer;
                }
                if next_layer > max_depth {
                    max_depth = next_layer;
                }
            }
            Op::MeasureBit { qubit, .. } | Op::Reset(qubit) => {
                let next_layer = layer[qubit.get_index()] + 1;
                layer[qubit.get_index()] = next_layer;
                if next_layer > max_depth {
                    max_depth = next_layer;
                }
            }
            Op::IfBit {
                then_ops, else_ops, ..
            } => {
                let mut then_layer = layer.to_vec();
                let mut else_layer = layer.to_vec();
                let then_max = compute_ops_depth(then_ops, &mut then_layer);
                let else_max = compute_ops_depth(else_ops, &mut else_layer);
                for (dst, (t, e)) in layer
                    .iter_mut()
                    .zip(then_layer.iter().zip(else_layer.iter()))
                {
                    *dst = (*t).max(*e);
                }
                max_depth = max_depth.max(then_max).max(else_max);
            }
            Op::WhileBit { body, .. } => {
                let body_max = compute_ops_depth(body, layer);
                max_depth = max_depth.max(body_max);
            }
        }
    }
    max_depth
}
