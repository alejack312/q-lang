//! Core Quantum Intermediate Representation (IR) for `q-lang`.
//!
//! All high-level `.ql` surface constructs (dot-operator quantum walks, Grover
//! search, QFT, QPE, loops, and user `circuit`s) desugar into a flat, explicit
//! `Circuit` over dense integer `QubitId` slots. Optimization passes, the
//! statevector simulator, differential verification, and OpenQASM/TypeScript
//! code generators all consume this single canonical IR.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends std::fmt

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
            | Gate::Phase(q, _) => vec![*q],
            Gate::Cx { control, target }
            | Gate::Cz { control, target }
            | Gate::CPhase {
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
    /// @return Whether the gate is diagonal (`Z`, `S`, `Sdg`, `T`, `Tdg`, `Rz`, `Phase`, `Cz`, `CPhase`).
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
        )
    }

    /// Returns `true` if this gate is unitary (neither a Kraus `Channel` nor `DensityPrep`).
    ///
    /// @return Whether the gate is measurement-free and channel-free (`mfree`).
    pub fn is_mfree(&self) -> bool {
        !matches!(self, Gate::Channel { .. } | Gate::DensityPrep { .. })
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
    gates: Vec<Gate>,
    readouts: Vec<Readout>,
    uncomputed_ancillas: Vec<QubitId>,
}

impl Circuit {
    /// Constructs a new empty `Circuit`.
    ///
    /// @param name Logical circuit or program name.
    /// @return Empty `Circuit` with zero allocated qubits.
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            num_qubits: 0,
            gates: Vec::new(),
            readouts: Vec::new(),
            uncomputed_ancillas: Vec::new(),
        }
    }

    /// Constructs a `Circuit` from explicit components (used by optimization passes).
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

    /// Constructs a `Circuit` from explicit components including automatically uncomputed ancilla metadata.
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
        Self {
            name: name.into(),
            num_qubits,
            gates,
            readouts,
            uncomputed_ancillas,
        }
    }

    /// Records a local ancilla `QubitId` that was automatically uncomputed back to $|0\rangle$.
    ///
    /// @param qubit Automatically uncomputed ancilla qubit identifier.
    pub fn record_uncomputed_ancilla(&mut self, qubit: QubitId) {
        if !self.uncomputed_ancillas.contains(&qubit) {
            self.uncomputed_ancillas.push(qubit);
        }
    }

    /// Returns the slice of local ancilla `QubitId`s automatically uncomputed during lowering.
    ///
    /// @return Slice of uncomputed ancilla `QubitId`s.
    pub fn get_uncomputed_ancillas(&self) -> &[QubitId] {
        &self.uncomputed_ancillas
    }

    /// Removes and returns all gates starting at `start_index` (used by adjoint lowering).
    ///
    /// @param start_index Starting index in the gate buffer.
    /// @return Drained tail of `Gate` instructions.
    pub fn drain_gates_from(&mut self, start_index: usize) -> Vec<Gate> {
        if start_index >= self.gates.len() {
            Vec::new()
        } else {
            self.gates.split_off(start_index)
        }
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

    /// Appends a single `Gate` to the circuit.
    ///
    /// @param gate Quantum gate instruction to emit.
    pub fn push_gate(&mut self, gate: Gate) {
        self.gates.push(gate);
    }

    /// Registers a named measurement readout on a subset of allocated qubits.
    ///
    /// @param readout Measurement descriptor.
    pub fn push_readout(&mut self, readout: Readout) {
        self.readouts.push(readout);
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

    /// Returns an immutable slice of all gates in execution order.
    ///
    /// @return Slice of `Gate`.
    pub fn get_gates(&self) -> &[Gate] {
        &self.gates
    }

    /// Returns an immutable slice of all registered measurement readouts.
    ///
    /// @return Slice of `Readout`.
    pub fn get_readouts(&self) -> &[Readout] {
        &self.readouts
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

    /// Computes the circuit depth (longest dependency chain over qubits).
    ///
    /// @return Circuit depth in gate layers.
    pub fn compute_depth(&self) -> usize {
        let mut layer = vec![0usize; self.num_qubits];
        let mut max_depth = 0usize;
        for gate in &self.gates {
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
        max_depth
    }
}
