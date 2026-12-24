//! Scoped automatic uncomputation tracker for `q-lang` circuit lowering.
//!
//! Tracks local ancilla qubits (`Qubit` and `QRegister`) allocated inside `circuit`
//! bodies and nested blocks, records the chronological `qfree` producing gate slices
//! that write to each ancilla, and emits exact reversed adjoint sequences at scope
//! exit in LIFO order to disentangle every unmeasured, unreturned ancilla back to
//! $|0\rangle$.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, std::collections::HashSet

use crate::ir::circuit::{Circuit, Gate, QubitId};
use std::collections::HashSet;

/// A single producing `qfree` gate slice targeting one or more local ancilla qubits.
#[derive(Debug, Clone)]
struct UncomputeRecord {
    targets: Vec<QubitId>,
    gates: Vec<Gate>,
}

impl UncomputeRecord {
    /// Constructs a new producing gate record.
    ///
    /// @param targets Ancilla `QubitId`s written by this producing step.
    /// @param gates Forward IR gate sequence to invert upon scope exit.
    /// @return Immutable `UncomputeRecord`.
    fn new(targets: Vec<QubitId>, gates: Vec<Gate>) -> Self {
        Self { targets, gates }
    }
}

/// Lexical scope tracking local ancillas allocated inside a circuit body or nested block.
#[derive(Debug, Default)]
struct AncillaScope {
    /// Local ancilla qubits owned by this scope in allocation order.
    allocated: Vec<QubitId>,
    /// Ancilla qubits that were measured or returned (excluded from auto-uncomputation).
    consumed: HashSet<QubitId>,
    /// Chronological producing `qfree` gate slices for ancillas owned by this scope.
    records: Vec<UncomputeRecord>,
}

impl AncillaScope {
    /// Returns `true` if this scope owns `qubit`.
    ///
    /// @param qubit Qubit identifier to test.
    /// @return `true` when `qubit` was allocated in this scope.
    fn owns(&self, qubit: QubitId) -> bool {
        self.allocated.contains(&qubit)
    }

    /// Returns `true` if this scope owns `qubit` and `qubit` has not been consumed.
    ///
    /// @param qubit Qubit identifier to test.
    /// @return `true` when `qubit` is still an active unconsumed ancilla of this scope.
    fn owns_live(&self, qubit: QubitId) -> bool {
        self.owns(qubit) && !self.consumed.contains(&qubit)
    }
}

/// Isolated stack of `AncillaScope`s belonging to one inlined `circuit` invocation.
#[derive(Debug, Default)]
struct CircuitFrame {
    scopes: Vec<AncillaScope>,
}

/// Stack of active circuit uncomputation frames managed during AST-to-IR lowering.
#[derive(Debug, Default)]
pub struct UncomputeStack {
    frames: Vec<CircuitFrame>,
}

impl UncomputeStack {
    /// Creates an empty `UncomputeStack` (representing top-level non-circuit execution).
    ///
    /// @return Fresh `UncomputeStack`.
    pub fn new() -> Self {
        Self { frames: Vec::new() }
    }

    /// Returns `true` when lowering is currently inside a user `circuit` invocation.
    ///
    /// @return Whether at least one circuit uncomputation frame is active.
    pub fn is_active(&self) -> bool {
        !self.frames.is_empty()
    }

    /// Pushes an isolated `CircuitFrame` with one root `AncillaScope` for a new circuit call.
    pub fn push_circuit_frame(&mut self) {
        self.frames.push(CircuitFrame {
            scopes: vec![AncillaScope::default()],
        });
    }

    /// Pushes a nested block `AncillaScope` (e.g., for `if` or `for` inside a circuit).
    pub fn push_block_scope(&mut self) {
        if let Some(frame) = self.frames.last_mut() {
            frame.scopes.push(AncillaScope::default());
        }
    }

    /// Registers a newly allocated local ancilla `QubitId` in the innermost active scope.
    ///
    /// @param qubit Freshly allocated ancilla `QubitId`.
    pub fn register_ancilla(&mut self, qubit: QubitId) {
        let Some(frame) = self.frames.last_mut() else {
            return;
        };
        if frame.scopes.iter().any(|s| s.owns(qubit)) {
            return;
        }
        if let Some(scope) = frame.scopes.last_mut() {
            scope.allocated.push(qubit);
        }
    }

    /// Registers every `QubitId` of a newly allocated local `QRegister` ancilla.
    ///
    /// @param qubits Slice of freshly allocated `QubitId`s.
    pub fn register_ancillas(&mut self, qubits: &[QubitId]) {
        for &q in qubits {
            self.register_ancilla(q);
        }
    }

    /// Marks `qubit` as consumed (measured or returned) so it will not be uncomputed.
    ///
    /// @param qubit Consumed `QubitId`.
    pub fn mark_consumed(&mut self, qubit: QubitId) {
        let Some(frame) = self.frames.last_mut() else {
            return;
        };
        for scope in frame.scopes.iter_mut().rev() {
            if scope.owns(qubit) {
                scope.consumed.insert(qubit);
                return;
            }
        }
    }

    /// Marks every `QubitId` in `qubits` as consumed (measured or returned).
    ///
    /// @param qubits Consumed `QubitId` slice.
    pub fn mark_consumed_all(&mut self, qubits: &[QubitId]) {
        for &q in qubits {
            self.mark_consumed(q);
        }
    }

    /// Returns `true` if the current circuit frame owns `qubit` as a live unconsumed ancilla.
    ///
    /// @param qubit Qubit identifier to check.
    /// @return `true` if `qubit` is an active local ancilla in the current circuit frame.
    pub fn owns_live_ancilla(&self, qubit: QubitId) -> bool {
        let Some(frame) = self.frames.last() else {
            return false;
        };
        frame.scopes.iter().any(|s| s.owns_live(qubit))
    }

    /// Records an elementary `qfree` gate if it writes to a live local ancilla in the current frame.
    ///
    /// Diagonal phase gates (`Z`, `S`, `T`, `Rz`, `Phase`, `Cz`, `CPhase`) and gates where
    /// an ancilla is only used as a read-only control are intentionally NOT recorded so that
    /// phase kickback and oracle outputs are preserved when the ancilla is uncomputed.
    ///
    /// @param gate Emitted IR `Gate` to inspect.
    pub fn record_single_gate_producer(&mut self, gate: &Gate) {
        let target = match gate {
            Gate::X(target)
            | Gate::Cx { target, .. }
            | Gate::Ccx { target, .. } => *target,
            _ => return,
        };
        self.record_producers(&[target], vec![gate.clone()]);
    }

    /// Records the full gate slice emitted by a nested `qfree` circuit call targeting `targets`.
    ///
    /// @param targets Local ancilla `QubitId`s computed by the nested `qfree` call.
    /// @param emitted_gates Exact forward IR gate slice emitted by that call.
    pub fn record_qfree_call_producer(&mut self, targets: &[QubitId], emitted_gates: Vec<Gate>) {
        if targets.is_empty() || emitted_gates.is_empty() {
            return;
        }
        self.record_producers(targets, emitted_gates);
    }

    /// Pops the innermost nested block `AncillaScope` and emits LIFO adjoint uncomputation.
    ///
    /// @param circuit Target IR `Circuit` receiving the uncomputation gates.
    /// @return `Ok(Vec<QubitId>)` listing uncomputed ancillas, or `Err(String)` if non-unitary.
    pub fn pop_block_scope_and_uncompute(
        &mut self,
        circuit: &mut Circuit,
    ) -> Result<Vec<QubitId>, String> {
        let Some(frame) = self.frames.last_mut() else {
            return Ok(Vec::new());
        };
        let Some(scope) = frame.scopes.pop() else {
            return Ok(Vec::new());
        };
        emit_scope_uncomputation(scope, circuit)
    }

    /// Pops the current `CircuitFrame`, unwinding all remaining scopes in LIFO order and emitting
    /// exact reversed adjoint uncomputation into `circuit`.
    ///
    /// @param circuit Target IR `Circuit` receiving the uncomputation gates.
    /// @return `Ok(Vec<QubitId>)` listing all uncomputed ancillas, or `Err(String)` if non-unitary.
    pub fn pop_circuit_frame_and_uncompute(
        &mut self,
        circuit: &mut Circuit,
    ) -> Result<Vec<QubitId>, String> {
        let Some(mut frame) = self.frames.pop() else {
            return Ok(Vec::new());
        };
        let mut all_uncomputed = Vec::new();
        while let Some(scope) = frame.scopes.pop() {
            let uncomputed = emit_scope_uncomputation(scope, circuit)?;
            all_uncomputed.extend(uncomputed);
        }
        Ok(all_uncomputed)
    }

    /// Appends a producing `UncomputeRecord` to the `AncillaScope` that owns `targets`.
    ///
    /// @param targets Ancilla `QubitId`s written by `gates`.
    /// @param gates Forward IR gate sequence to reverse upon scope exit.
    fn record_producers(&mut self, targets: &[QubitId], gates: Vec<Gate>) {
        let Some(frame) = self.frames.last_mut() else {
            return;
        };
        let Some(&anchor) = targets.first() else {
            return;
        };
        for scope in frame.scopes.iter_mut().rev() {
            if scope.owns_live(anchor) {
                scope
                    .records
                    .push(UncomputeRecord::new(targets.to_vec(), gates));
                return;
            }
        }
    }
}

/// Emits reversed adjoint gates for every unconsumed local ancilla exiting `scope`.
///
/// @param scope Exiting `AncillaScope` containing local ancillas and producing records.
/// @param circuit Target IR `Circuit` receiving uncomputation gates and ancilla metadata.
/// @return `Ok(Vec<QubitId>)` of uncomputed ancillas in LIFO order, or `Err(String)`.
fn emit_scope_uncomputation(
    scope: AncillaScope,
    circuit: &mut Circuit,
) -> Result<Vec<QubitId>, String> {
    let uncomputed_set: HashSet<QubitId> = scope
        .allocated
        .iter()
        .copied()
        .filter(|q| !scope.consumed.contains(q))
        .collect();

    if uncomputed_set.is_empty() {
        return Ok(Vec::new());
    }

    for record in scope.records.iter().rev() {
        if record.targets.iter().any(|t| uncomputed_set.contains(t)) {
            for gate in record.gates.iter().rev() {
                let adjoint = gate.adjoint().ok_or_else(|| {
                    "Cannot automatically uncompute non-unitary gate in circuit scope".to_string()
                })?;
                circuit.push_gate(adjoint);
            }
        }
    }

    let uncomputed_lifo: Vec<QubitId> = scope
        .allocated
        .into_iter()
        .rev()
        .filter(|q| uncomputed_set.contains(q))
        .collect();

    for &q in &uncomputed_lifo {
        circuit.record_uncomputed_ancilla(q);
    }

    Ok(uncomputed_lifo)
}
