//! Scoped automatic uncomputation tracker with strategy selection and ancilla recycling.
//!
//! Tracks local ancilla qubits (`Qubit` and `QRegister`) allocated inside `circuit`
//! bodies and nested blocks, records chronological `qfree` producing gate slices,
//! and uncomputes every unmeasured, unreturned ancilla back to $|0\rangle$ according
//! to the active `UncomputeStrategy`:
//! - `SpaceOptimal`: eager LIFO uncomputation + physical `AncillaPool` recycling.
//! - `GateOptimal`: lazy uncomputation deferred to the outermost enclosing unitary
//!   boundary (with dependency-mutation safety flushing) for exact $2\times$ gate overhead.
//! - `Balanced(K)`: lazy deferral while live ancillas stay within budget `K`, falling back
//!   to eager LIFO uncomputation + physical `AncillaPool` recycling beyond `K`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends desugar::pebble, ir::circuit, std::collections

use crate::desugar::pebble::{AncillaPool, UncomputeStrategy};
use crate::ir::circuit::{Circuit, Gate, QubitId};
use std::collections::HashSet;

/// Outcome of exiting a `CircuitFrame`, reporting whether local ancillas were uncomputed
/// eagerly or deferred into an enclosing unitary circuit frame.
#[derive(Debug, Clone)]
pub enum FrameExitOutcome {
    /// Local ancillas were eagerly uncomputed at frame exit.
    EagerlyUncomputed(Vec<QubitId>),
    /// Local ancillas and their producing records were deferred into the parent unitary frame.
    DeferredToParent {
        /// Ancilla `QubitId`s whose producing records are already merged into the parent scope.
        deferred_targets: HashSet<QubitId>,
    },
}

/// A single producing `qfree` gate slice targeting one or more local ancilla qubits.
#[derive(Debug, Clone)]
struct UncomputeRecord {
    targets: Vec<QubitId>,
    gates: Vec<Gate>,
    deferred: bool,
}

impl UncomputeRecord {
    /// Constructs a new producing gate record.
    ///
    /// @param targets Ancilla `QubitId`s written by this producing step.
    /// @param gates Forward IR gate sequence to invert upon scope exit.
    /// @param deferred Whether this record was lifted from a nested unitary scope.
    /// @return Immutable `UncomputeRecord`.
    fn new(targets: Vec<QubitId>, gates: Vec<Gate>, deferred: bool) -> Self {
        Self {
            targets,
            gates,
            deferred,
        }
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
    /// Scratch ancillas from nested eager calls pinned in `AncillaPool` until this scope exits.
    pinned_ancillas: Vec<QubitId>,
    /// Ancillas lifted from a nested unitary scope together with their read-only dependency qubits.
    deferred_ancillas: Vec<(QubitId, HashSet<QubitId>)>,
}

impl AncillaScope {
    /// Returns `true` if this scope owns `qubit`.
    ///
    /// @param qubit Qubit identifier to test.
    /// @return `true` when `qubit` was allocated in or deferred into this scope.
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

    /// Counts currently live (allocated and unconsumed) ancillas in this scope.
    ///
    /// @return Live ancilla count.
    fn live_count(&self) -> usize {
        self.allocated
            .iter()
            .filter(|q| !self.consumed.contains(q))
            .count()
    }
}

/// Isolated stack of `AncillaScope`s belonging to one inlined `circuit` invocation.
#[derive(Debug, Default)]
struct CircuitFrame {
    /// Whether this circuit is strictly unitary (`mfree` or `qfree`), eligible to host deferred ancillas.
    is_unitary: bool,
    scopes: Vec<AncillaScope>,
}

impl CircuitFrame {
    /// Counts live unconsumed ancillas across all scopes of this circuit frame.
    ///
    /// @return Total live ancilla count in this frame.
    fn live_count(&self) -> usize {
        self.scopes.iter().map(AncillaScope::live_count).sum()
    }
}

/// Stack of active circuit uncomputation frames and physical ancilla recycling pool.
#[derive(Debug)]
pub struct UncomputeStack {
    frames: Vec<CircuitFrame>,
    strategy: UncomputeStrategy,
    pool: AncillaPool,
}

impl Default for UncomputeStack {
    /// Defaults to `UncomputeStrategy::SpaceOptimal`.
    ///
    /// @return Fresh `UncomputeStack`.
    fn default() -> Self {
        Self::new()
    }
}

impl UncomputeStack {
    /// Creates an empty `UncomputeStack` using the default `SpaceOptimal` strategy.
    ///
    /// @return Fresh `UncomputeStack`.
    pub fn new() -> Self {
        Self::with_strategy(UncomputeStrategy::SpaceOptimal)
    }

    /// Creates an empty `UncomputeStack` configured with `strategy`.
    ///
    /// @param strategy Uncomputation and recycling strategy (`SpaceOptimal`, `GateOptimal`, `Balanced(K)`).
    /// @return Fresh `UncomputeStack`.
    pub fn with_strategy(strategy: UncomputeStrategy) -> Self {
        Self {
            frames: Vec::new(),
            strategy,
            pool: AncillaPool::new(),
        }
    }

    /// Returns the active `UncomputeStrategy`.
    ///
    /// @return Copy of `UncomputeStrategy`.
    pub fn get_strategy(&self) -> UncomputeStrategy {
        self.strategy
    }

    /// Returns `true` if physical ancilla qubit recycling is enabled under the current strategy.
    ///
    /// @return `true` for `SpaceOptimal` and `Balanced(_)`, `false` for `GateOptimal`.
    pub fn is_recycling_enabled(&self) -> bool {
        matches!(
            self.strategy,
            UncomputeStrategy::SpaceOptimal | UncomputeStrategy::Balanced(_)
        )
    }

    /// Returns the cumulative number of local ancilla allocations satisfied via physical recycling.
    ///
    /// @return Recycled allocation count.
    pub fn get_recycled_allocations(&self) -> usize {
        self.pool.get_recycled_allocations()
    }

    /// Returns `true` when lowering is currently inside a user `circuit` invocation.
    ///
    /// @return Whether at least one circuit uncomputation frame is active.
    pub fn is_active(&self) -> bool {
        !self.frames.is_empty()
    }

    /// Allocates a single qubit, reusing a recycled $|0\rangle$ ancilla from `AncillaPool`
    /// when inside a circuit frame with recycling enabled, or allocating a fresh qubit otherwise.
    ///
    /// @param circuit Target IR `Circuit`.
    /// @return Allocated or recycled `QubitId`.
    pub fn allocate_qubit(&mut self, circuit: &mut Circuit) -> QubitId {
        if self.is_active() && self.is_recycling_enabled() {
            self.pool.acquire(circuit)
        } else {
            circuit.allocate_qubit()
        }
    }

    /// Allocates `count` qubits, reusing recycled $|0\rangle$ ancillas when inside a circuit frame
    /// with recycling enabled, or allocating fresh qubits otherwise.
    ///
    /// @param count Number of qubits requested.
    /// @param circuit Target IR `Circuit`.
    /// @return Vector of `count` distinct `QubitId`s.
    pub fn allocate_register(&mut self, count: usize, circuit: &mut Circuit) -> Vec<QubitId> {
        if self.is_active() && self.is_recycling_enabled() {
            self.pool.acquire_register(count, circuit)
        } else {
            circuit.allocate_register(count)
        }
    }

    /// Pushes an isolated `CircuitFrame` with one root `AncillaScope` for a new circuit call.
    ///
    /// @param is_unitary `true` for `mfree`/`qfree` circuits, `false` for general circuits.
    pub fn push_circuit_frame(&mut self, is_unitary: bool) {
        self.frames.push(CircuitFrame {
            is_unitary,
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

    /// Flushes any deferred ancillas in the current circuit frame whose read-only dependencies
    /// are about to be mutated in the computational basis by an upcoming gate or operation.
    ///
    /// Guarantees `GateOptimal` / `Balanced` lazy deferral remains 100% sound even when a caller
    /// modifies a non-`const` qubit after invoking a `qfree` helper.
    ///
    /// @param mutated Qubits about to be modified in the computational basis.
    /// @param circuit Target IR `Circuit` receiving any flushed uncomputation gates.
    pub fn flush_deferred_if_mutated(&mut self, mutated: &[QubitId], circuit: &mut Circuit) {
        if mutated.is_empty() {
            return;
        }
        let mutated_set: HashSet<QubitId> = mutated.iter().copied().collect();
        let recycling = self.is_recycling_enabled();
        let Some(frame) = self.frames.last_mut() else {
            return;
        };

        for scope in frame.scopes.iter_mut().rev() {
            let earliest = scope
                .deferred_ancillas
                .iter()
                .position(|(_, deps)| deps.iter().any(|d| mutated_set.contains(d)));
            let Some(cut_idx) = earliest else {
                continue;
            };

            let to_flush: Vec<QubitId> = scope
                .deferred_ancillas
                .drain(cut_idx..)
                .map(|(q, _)| q)
                .collect();
            let flush_set: HashSet<QubitId> = to_flush
                .iter()
                .copied()
                .filter(|q| !scope.consumed.contains(q))
                .collect();

            if !flush_set.is_empty() {
                for record in scope.records.iter().rev() {
                    if record.deferred && record.targets.iter().any(|t| flush_set.contains(t)) {
                        for gate in record.gates.iter().rev() {
                            if let Some(adjoint) = gate.adjoint() {
                                circuit.push_gate(adjoint);
                            }
                        }
                    }
                }
                for &q in to_flush.iter().rev() {
                    if flush_set.contains(&q) {
                        circuit.record_uncomputed_ancilla(q);
                        if recycling {
                            self.pool.release(q);
                        }
                    }
                }
            }

            scope.records.retain(|rec| {
                !(rec.deferred && rec.targets.iter().any(|t| flush_set.contains(t)))
            });
            scope.allocated.retain(|q| !flush_set.contains(q));
        }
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
        self.record_producers(&[target], vec![gate.clone()], false);
    }

    /// Records the full gate slice emitted by a nested `qfree` circuit call targeting `targets`,
    /// pinning any scratch ancillas referenced inside `emitted_gates` until the owning scope exits.
    ///
    /// @param targets Local ancilla `QubitId`s computed by the nested `qfree` call.
    /// @param emitted_gates Forward IR gate slice emitted by that call.
    /// @param pin_scratch Whether to pin non-target qubits touched by `emitted_gates` in `AncillaPool`.
    pub fn record_qfree_call_producer(
        &mut self,
        targets: &[QubitId],
        emitted_gates: Vec<Gate>,
        pin_scratch: bool,
    ) {
        if targets.is_empty() || emitted_gates.is_empty() {
            return;
        }
        let target_set: HashSet<QubitId> = targets.iter().copied().collect();
        let mut scratch_to_pin: Vec<QubitId> = Vec::new();
        if pin_scratch && self.is_recycling_enabled() {
            let mut seen = HashSet::new();
            for gate in &emitted_gates {
                for q in gate.get_qubits() {
                    if !target_set.contains(&q) && seen.insert(q) {
                        scratch_to_pin.push(q);
                    }
                }
            }
        }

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
                    .push(UncomputeRecord::new(targets.to_vec(), emitted_gates, false));
                for q in scratch_to_pin {
                    self.pool.pin(q);
                    scope.pinned_ancillas.push(q);
                }
                return;
            }
        }
    }

    /// Pops the innermost nested block `AncillaScope` and either defers its ancillas to the
    /// enclosing scope (under `GateOptimal` / within `Balanced` budget inside a unitary frame)
    /// or emits eager LIFO adjoint uncomputation and releases freed qubits into `AncillaPool`.
    ///
    /// @param circuit Target IR `Circuit` receiving any uncomputation gates.
    /// @param force_eager Must be `true` for runtime classical branches (`IfBit`/`WhileBit`).
    /// @return `Ok(Vec<QubitId>)` listing eagerly uncomputed ancillas, or `Err(String)`.
    pub fn pop_block_scope_and_uncompute(
        &mut self,
        circuit: &mut Circuit,
        force_eager: bool,
    ) -> Result<Vec<QubitId>, String> {
        let should_defer = !force_eager && self.should_defer_block_scope();
        let Some(frame) = self.frames.last_mut() else {
            return Ok(Vec::new());
        };
        let Some(scope) = frame.scopes.pop() else {
            return Ok(Vec::new());
        };

        if should_defer {
            if let Some(parent_scope) = frame.scopes.last_mut() {
                merge_scope_into_parent(scope, parent_scope);
                return Ok(Vec::new());
            }
        }

        let pinned = scope.pinned_ancillas.clone();
        let uncomputed = emit_scope_uncomputation(scope, circuit)?;
        if self.is_recycling_enabled() {
            self.pool.release_all(&uncomputed);
            for q in pinned {
                self.pool.unpin(q);
            }
        }
        Ok(uncomputed)
    }

    /// Pops the current `CircuitFrame`, either deferring its unconsumed ancillas into an enclosing
    /// unitary parent frame (under `GateOptimal` or within `Balanced` budget when `child_is_qfree`)
    /// or unwinding all scopes in LIFO order and releasing uncomputed ancillas into `AncillaPool`.
    ///
    /// @param circuit Target IR `Circuit` receiving any uncomputation gates.
    /// @param child_is_qfree Whether the exiting circuit is strictly `qfree`.
    /// @return `Ok(FrameExitOutcome)` describing whether ancillas were uncomputed or deferred.
    pub fn pop_circuit_frame_and_uncompute(
        &mut self,
        circuit: &mut Circuit,
        child_is_qfree: bool,
    ) -> Result<FrameExitOutcome, String> {
        let can_defer = child_is_qfree && self.should_defer_child_frame();
        let Some(mut frame) = self.frames.pop() else {
            return Ok(FrameExitOutcome::EagerlyUncomputed(Vec::new()));
        };

        if can_defer {
            if let Some(parent_frame) = self.frames.last_mut() {
                if let Some(parent_scope) = parent_frame.scopes.last_mut() {
                    let mut deferred_targets = HashSet::new();
                    for scope in frame.scopes.drain(..) {
                        for &q in &scope.allocated {
                            if !scope.consumed.contains(&q) {
                                deferred_targets.insert(q);
                            }
                        }
                        merge_scope_into_parent(scope, parent_scope);
                    }
                    return Ok(FrameExitOutcome::DeferredToParent { deferred_targets });
                }
            }
        }

        let mut all_uncomputed = Vec::new();
        let recycling = self.is_recycling_enabled();
        while let Some(scope) = frame.scopes.pop() {
            let pinned = scope.pinned_ancillas.clone();
            let uncomputed = emit_scope_uncomputation(scope, circuit)?;
            if recycling {
                self.pool.release_all(&uncomputed);
                for q in pinned {
                    self.pool.unpin(q);
                }
            }
            all_uncomputed.extend(uncomputed);
        }
        Ok(FrameExitOutcome::EagerlyUncomputed(all_uncomputed))
    }

    /// Returns `true` if the current nested block scope should defer its ancillas up to its
    /// parent block scope under the active `UncomputeStrategy`.
    ///
    /// @return Whether block-scope deferral is permitted.
    fn should_defer_block_scope(&self) -> bool {
        let Some(frame) = self.frames.last() else {
            return false;
        };
        if !frame.is_unitary || frame.scopes.len() < 2 {
            return false;
        }
        match self.strategy {
            UncomputeStrategy::SpaceOptimal => false,
            UncomputeStrategy::GateOptimal => true,
            UncomputeStrategy::Balanced(budget) => frame.live_count() <= budget,
        }
    }

    /// Returns `true` if the exiting nested `qfree` circuit frame should defer its ancillas
    /// into its enclosing unitary parent circuit frame under the active `UncomputeStrategy`.
    ///
    /// @return Whether child-frame deferral is permitted.
    fn should_defer_child_frame(&self) -> bool {
        if self.frames.len() < 2 {
            return false;
        }
        let parent = &self.frames[self.frames.len() - 2];
        let child = &self.frames[self.frames.len() - 1];
        if !parent.is_unitary || !child.is_unitary {
            return false;
        }
        match self.strategy {
            UncomputeStrategy::SpaceOptimal => false,
            UncomputeStrategy::GateOptimal => true,
            UncomputeStrategy::Balanced(budget) => {
                parent.live_count() + child.live_count() <= budget
            }
        }
    }

    /// Appends a producing `UncomputeRecord` to the `AncillaScope` that owns `targets`.
    ///
    /// @param targets Ancilla `QubitId`s written by `gates`.
    /// @param gates Forward IR gate sequence to reverse upon scope exit.
    /// @param deferred Whether this record originated from a deferred nested scope.
    fn record_producers(&mut self, targets: &[QubitId], gates: Vec<Gate>, deferred: bool) {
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
                    .push(UncomputeRecord::new(targets.to_vec(), gates, deferred));
                return;
            }
        }
    }
}

/// Returns the qubits whose computational-basis state may be modified by `gate`.
///
/// Diagonal phase gates (`Z`, `S`, `T`, `Rz`, `Phase`, `Cz`, `CPhase`) preserve basis states
/// and return an empty vector. Read-only controls of `Cx` and `Ccx` are excluded.
///
/// @param gate IR `Gate` to inspect.
/// @return Vector of basis-mutated `QubitId`s.
pub fn mutated_basis_qubits(gate: &Gate) -> Vec<QubitId> {
    match gate {
        Gate::Z(_)
        | Gate::S(_)
        | Gate::Sdg(_)
        | Gate::T(_)
        | Gate::Tdg(_)
        | Gate::Rz(_, _)
        | Gate::RzParam(_, _)
        | Gate::Phase(_, _)
        | Gate::PhaseParam(_, _)
        | Gate::Cz { .. }
        | Gate::CPhase { .. }
        | Gate::CPhaseParam { .. } => Vec::new(),
        Gate::X(q)
        | Gate::Y(q)
        | Gate::H(q)
        | Gate::Rx(q, _)
        | Gate::Ry(q, _)
        | Gate::RxParam(q, _)
        | Gate::RyParam(q, _) => vec![*q],
        Gate::Cx { target, .. } | Gate::Ccx { target, .. } => vec![*target],
        Gate::Swap(a, b) => vec![*a, *b],
        Gate::StatePrep { qubits, .. }
        | Gate::UnitaryMatrix { qubits, .. }
        | Gate::Channel { qubits, .. }
        | Gate::DensityPrep { qubits, .. } => qubits.clone(),
    }
}

/// Merges an exiting child `AncillaScope`'s unconsumed ancillas and producing records into
/// `parent_scope` for deferred `GateOptimal` / `Balanced` uncomputation.
///
/// @param child Exiting child `AncillaScope`.
/// @param parent_scope Enclosing unitary `AncillaScope` adopting the deferred ancillas.
fn merge_scope_into_parent(child: AncillaScope, parent_scope: &mut AncillaScope) {
    let unconsumed_set: HashSet<QubitId> = child
        .allocated
        .iter()
        .copied()
        .filter(|q| !child.consumed.contains(q))
        .collect();

    if unconsumed_set.is_empty() && child.pinned_ancillas.is_empty() {
        return;
    }

    let mut per_ancilla_deps: std::collections::HashMap<QubitId, HashSet<QubitId>> =
        std::collections::HashMap::new();
    for (q, deps) in child.deferred_ancillas {
        if unconsumed_set.contains(&q) {
            per_ancilla_deps.entry(q).or_default().extend(deps);
        }
    }

    for mut record in child.records {
        if record.targets.iter().any(|t| unconsumed_set.contains(t)) {
            let target_set: HashSet<QubitId> = record.targets.iter().copied().collect();
            for gate in &record.gates {
                for q in gate.get_qubits() {
                    if !target_set.contains(&q) {
                        for &t in &record.targets {
                            if unconsumed_set.contains(&t) {
                                per_ancilla_deps.entry(t).or_default().insert(q);
                            }
                        }
                    }
                }
            }
            record.deferred = true;
            parent_scope.records.push(record);
        }
    }

    for q in child.allocated {
        if unconsumed_set.contains(&q) {
            if !parent_scope.allocated.contains(&q) {
                parent_scope.allocated.push(q);
            }
            let deps = per_ancilla_deps.remove(&q).unwrap_or_default();
            parent_scope.deferred_ancillas.push((q, deps));
        }
    }
    parent_scope.pinned_ancillas.extend(child.pinned_ancillas);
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
