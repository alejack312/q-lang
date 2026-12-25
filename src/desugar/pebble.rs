//! Bennett reversible pebble-game scheduler and physical ancilla qubit recycling pool.
//!
//! Provides space–time optimal uncomputation strategies (`SpaceOptimal`, `GateOptimal`,
//! and `Balanced(K)`), an exact dynamic-programming and state-space Bennett reversible
//! pebble-game solver over arbitrary `qfree` dependency DAGs, and a physical ancilla
//! free-list recycling pool (`AncillaPool`) with scratch-pinning safety.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, std::collections

use crate::ir::circuit::{Circuit, Gate, QubitId};
use std::collections::{BTreeSet, HashMap, HashSet, VecDeque};

/// Strategy controlling when local `qfree` ancillas are uncomputed and physically recycled.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UncomputeStrategy {
    /// Eager LIFO uncomputation with physical ancilla qubit recycling (minimizes peak qubits).
    SpaceOptimal,
    /// Lazy uncomputation deferred to outermost enclosing unitary boundary (exact 2x gate overhead).
    GateOptimal,
    /// Bennett reversible pebbling respecting an explicit peak ancilla qubit budget `K >= 1`.
    Balanced(usize),
}

impl Default for UncomputeStrategy {
    /// Defaults to `UncomputeStrategy::SpaceOptimal` for backward-compatible minimal-qubit compilation.
    ///
    /// @return `UncomputeStrategy::SpaceOptimal`.
    fn default() -> Self {
        UncomputeStrategy::SpaceOptimal
    }
}

impl UncomputeStrategy {
    /// Parses a CLI/API strategy label (`"space"`, `"gate"`, or `"balanced:<K>"`).
    ///
    /// @param name Case-insensitive strategy identifier.
    /// @return Parsed `UncomputeStrategy` or descriptive error string.
    pub fn from_name(name: &str) -> Result<Self, String> {
        let trimmed = name.trim().to_ascii_lowercase();
        match trimmed.as_str() {
            "space" | "space-optimal" | "space_optimal" => Ok(UncomputeStrategy::SpaceOptimal),
            "gate" | "gate-optimal" | "gate_optimal" => Ok(UncomputeStrategy::GateOptimal),
            other => {
                if let Some(rest) = other
                    .strip_prefix("balanced:")
                    .or_else(|| other.strip_prefix("balanced="))
                {
                    let budget = rest.parse::<usize>().map_err(|_| {
                        format!(
                            "Invalid ancilla budget '{}' in '{}': expected positive integer K >= 1",
                            rest, name
                        )
                    })?;
                    if budget == 0 {
                        return Err(
                            "Balanced uncomputation budget must be at least 1 ancilla qubit"
                                .to_string(),
                        );
                    }
                    Ok(UncomputeStrategy::Balanced(budget))
                } else {
                    Err(format!(
                        "Unknown uncomputation strategy '{}': expected 'space', 'gate', or 'balanced:<K>'",
                        name
                    ))
                }
            }
        }
    }

    /// Returns the canonical human/JSON label for this uncomputation strategy.
    ///
    /// @return Strategy label string (e.g., `"space"`, `"gate"`, `"balanced:4"`).
    pub fn get_name(&self) -> String {
        match self {
            UncomputeStrategy::SpaceOptimal => "space".to_string(),
            UncomputeStrategy::GateOptimal => "gate".to_string(),
            UncomputeStrategy::Balanced(k) => format!("balanced:{}", k),
        }
    }
}

/// Physical ancilla qubit recycling free-list pool with reference-counted scratch pinning.
///
/// Tracks `QubitId` wires proven restored to $|0\rangle$ by automatic uncomputation and hands
/// them back to subsequent local ancilla allocations in deterministic lowest-index order.
/// Qubits referenced as scratch inside an enclosing scope's pending uncomputation record are
/// pinned until that enclosing scope finishes unwinding.
#[derive(Debug, Default, Clone)]
pub struct AncillaPool {
    free: BTreeSet<QubitId>,
    pinned: HashMap<QubitId, usize>,
    pending_release: HashSet<QubitId>,
    recycled_allocations: usize,
}

impl AncillaPool {
    /// Creates an empty `AncillaPool`.
    ///
    /// @return Fresh `AncillaPool` with no free or pinned qubits.
    pub fn new() -> Self {
        Self::default()
    }

    /// Acquires one clean $|0\rangle$ physical qubit, reusing the lowest-index recycled ancilla
    /// if available, or allocating a fresh qubit in `circuit` otherwise.
    ///
    /// @param circuit Target IR `Circuit` to allocate from when the free-list is empty.
    /// @return Physical `QubitId` guaranteed to be in state $|0\rangle$.
    pub fn acquire(&mut self, circuit: &mut Circuit) -> QubitId {
        if let Some(&reused) = self.free.iter().next() {
            self.free.remove(&reused);
            self.recycled_allocations += 1;
            circuit.unmark_uncomputed_ancilla(reused);
            reused
        } else {
            circuit.allocate_qubit()
        }
    }

    /// Acquires `count` clean $|0\rangle$ physical qubits, reusing recycled ancillas first.
    ///
    /// @param count Number of qubits requested.
    /// @param circuit Target IR `Circuit` to allocate fresh qubits from as needed.
    /// @return Vector of `count` distinct `QubitId`s in state $|0\rangle$.
    pub fn acquire_register(&mut self, count: usize, circuit: &mut Circuit) -> Vec<QubitId> {
        (0..count).map(|_| self.acquire(circuit)).collect()
    }

    /// Returns a qubit proven restored to $|0\rangle$ back into the recycling pool.
    ///
    /// If `qubit` is currently pinned by an enclosing scope's pending uncomputation record,
    /// its release is deferred until its pin count drops to zero.
    ///
    /// @param qubit Uncomputed ancilla `QubitId`.
    pub fn release(&mut self, qubit: QubitId) {
        if self.pinned.get(&qubit).copied().unwrap_or(0) > 0 {
            self.pending_release.insert(qubit);
        } else {
            self.free.insert(qubit);
        }
    }

    /// Releases every qubit in `qubits` back into the recycling pool.
    ///
    /// @param qubits Slice of uncomputed ancilla `QubitId`s.
    pub fn release_all(&mut self, qubits: &[QubitId]) {
        for &q in qubits {
            self.release(q);
        }
    }

    /// Pins `qubit` so it cannot be reallocated while referenced by a pending outer uncomputation.
    ///
    /// If `qubit` is currently in the free-list, it is removed and marked `pending_release` so it
    /// automatically returns to the free-list once all pins are released.
    ///
    /// @param qubit Qubit referenced by a pending uncomputation record.
    pub fn pin(&mut self, qubit: QubitId) {
        *self.pinned.entry(qubit).or_insert(0) += 1;
        if self.free.remove(&qubit) {
            self.pending_release.insert(qubit);
        }
    }

    /// Decrements the pin count on `qubit`, returning it to the free-list if unpinned and released.
    ///
    /// @param qubit Previously pinned `QubitId`.
    pub fn unpin(&mut self, qubit: QubitId) {
        let should_remove = match self.pinned.get_mut(&qubit) {
            Some(count) if *count > 1 => {
                *count -= 1;
                false
            }
            Some(_) => true,
            None => false,
        };
        if should_remove {
            self.pinned.remove(&qubit);
            if self.pending_release.remove(&qubit) {
                self.free.insert(qubit);
            }
        }
    }

    /// Returns the number of currently free $|0\rangle$ qubits awaiting reuse.
    ///
    /// @return Count of available recycled qubits.
    pub fn get_free_count(&self) -> usize {
        self.free.len()
    }

    /// Returns the cumulative number of allocations satisfied by recycling an existing qubit.
    ///
    /// @return Total recycled allocation count.
    pub fn get_recycled_allocations(&self) -> usize {
        self.recycled_allocations
    }
}

/// A single reversible `qfree` computation step in a `PebbleDag`.
#[derive(Debug, Clone)]
pub struct PebbleNode {
    /// Zero-based unique node identifier matching its index in `PebbleDag`.
    pub id: usize,
    /// Forward `qfree` gate sequence computing this step's output into `target_qubits`.
    pub compute_gates: Vec<Gate>,
    /// Direct predecessor node IDs that must be pebbled during both compute and uncompute.
    pub deps: Vec<usize>,
    /// Logical target qubit(s) written by this node (allocated/recycled during emission).
    pub target_qubits: Vec<QubitId>,
}

impl PebbleNode {
    /// Constructs a new `PebbleNode`.
    ///
    /// @param id Zero-based node identifier.
    /// @param compute_gates Forward reversible gate slice computing this node.
    /// @param deps Direct dependency node IDs.
    /// @param target_qubits Logical target `QubitId`s written by this node.
    /// @return Constructed `PebbleNode`.
    pub fn new(
        id: usize,
        compute_gates: Vec<Gate>,
        deps: Vec<usize>,
        target_qubits: Vec<QubitId>,
    ) -> Self {
        Self {
            id,
            compute_gates,
            deps,
            target_qubits,
        }
    }
}

/// Atomic move in Bennett's reversible pebble game.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PebbleAction {
    /// Places a pebble on node `id` by applying its forward `compute_gates`.
    Compute(usize),
    /// Removes the pebble from node `id` by applying the reversed adjoint of `compute_gates`.
    Uncompute(usize),
}

impl PebbleAction {
    /// Returns the node identifier acted upon by this move.
    ///
    /// @return Node index `usize`.
    pub fn get_node_id(self) -> usize {
        match self {
            PebbleAction::Compute(id) | PebbleAction::Uncompute(id) => id,
        }
    }

    /// Formats this action compactly (e.g., `"C(3)"` or `"U(3)"`).
    ///
    /// @return Compact action string.
    pub fn to_compact_label(self) -> String {
        match self {
            PebbleAction::Compute(id) => format!("C({})", id),
            PebbleAction::Uncompute(id) => format!("U({})", id),
        }
    }
}

/// Result of emitting a `PebbleSchedule` into a `Circuit` with physical ancilla recycling.
#[derive(Debug, Clone)]
pub struct PebbleEmission {
    output_qubits: HashMap<usize, Vec<QubitId>>,
    ancilla_qubits: Vec<QubitId>,
    peak_physical_ancillas: usize,
    total_gates_emitted: usize,
    recycled_allocations: usize,
}

impl PebbleEmission {
    /// Returns the physical `QubitId`s assigned to output node `node_id`, if present.
    ///
    /// @param node_id Output node index in the `PebbleDag`.
    /// @return Optional slice of physical output `QubitId`s.
    pub fn get_output_qubits(&self, node_id: usize) -> Option<&[QubitId]> {
        self.output_qubits.get(&node_id).map(Vec::as_slice)
    }

    /// Returns the deduplicated physical ancilla `QubitId`s used (and restored to $|0\rangle$).
    ///
    /// @return Slice of physical ancilla `QubitId`s.
    pub fn get_ancilla_qubits(&self) -> &[QubitId] {
        &self.ancilla_qubits
    }

    /// Returns the peak number of simultaneously active physical ancilla qubits.
    ///
    /// @return Peak physical ancilla count.
    pub fn get_peak_physical_ancillas(&self) -> usize {
        self.peak_physical_ancillas
    }

    /// Returns the total number of elementary gates pushed into the target `Circuit`.
    ///
    /// @return Emitted gate count.
    pub fn get_total_gates_emitted(&self) -> usize {
        self.total_gates_emitted
    }

    /// Returns how many ancilla allocations reused a recycled physical qubit wire.
    ///
    /// @return Recycled allocation count.
    pub fn get_recycled_allocations(&self) -> usize {
        self.recycled_allocations
    }
}

/// Verified reversible pebbling schedule produced for a `PebbleDag`.
#[derive(Debug, Clone)]
pub struct PebbleSchedule {
    actions: Vec<PebbleAction>,
    peak_ancillas: usize,
    total_compute_steps: usize,
    total_uncompute_steps: usize,
    strategy: UncomputeStrategy,
}

impl PebbleSchedule {
    /// Returns the ordered sequence of `Compute` and `Uncompute` actions.
    ///
    /// @return Slice of `PebbleAction`.
    pub fn get_actions(&self) -> &[PebbleAction] {
        &self.actions
    }

    /// Returns the peak number of simultaneously pebbled intermediate ancilla nodes.
    ///
    /// @return Peak simultaneous ancilla pebble count.
    pub fn get_peak_ancillas(&self) -> usize {
        self.peak_ancillas
    }

    /// Returns the total number of `PebbleAction::Compute` steps in this schedule.
    ///
    /// @return Compute step count.
    pub fn get_total_compute_steps(&self) -> usize {
        self.total_compute_steps
    }

    /// Returns the total number of `PebbleAction::Uncompute` steps in this schedule.
    ///
    /// @return Uncompute step count.
    pub fn get_total_uncompute_steps(&self) -> usize {
        self.total_uncompute_steps
    }

    /// Returns the total number of pebbling steps (`compute + uncompute`).
    ///
    /// @return Total step count.
    pub fn get_total_steps(&self) -> usize {
        self.actions.len()
    }

    /// Returns the `UncomputeStrategy` used to synthesize this schedule.
    ///
    /// @return Copy of `UncomputeStrategy`.
    pub fn get_strategy(&self) -> UncomputeStrategy {
        self.strategy
    }

    /// Emits this schedule's forward and adjoint gates into `circuit`, remapping logical
    /// intermediate ancilla `QubitId`s onto recycled physical qubit wires via an `AncillaPool`.
    ///
    /// Output nodes whose `target_qubits` are already pre-allocated in `circuit` write directly
    /// to those wires; otherwise physical wires are allocated in `circuit` and reported in the
    /// returned `PebbleEmission`.
    ///
    /// @param dag Source `PebbleDag` defining each node's forward gates and logical targets.
    /// @param circuit Target IR `Circuit` receiving remapped compute/uncompute gates.
    /// @return `Ok(PebbleEmission)` with physical output/ancilla mappings, or `Err(String)`.
    pub fn emit_with_recycling(
        &self,
        dag: &PebbleDag,
        circuit: &mut Circuit,
    ) -> Result<PebbleEmission, String> {
        let initial_num_qubits = circuit.get_num_qubits();
        let output_set: HashSet<usize> = dag.get_output_nodes().iter().copied().collect();
        let mut pool = AncillaPool::new();
        let mut active_map: HashMap<QubitId, QubitId> = HashMap::new();
        let mut node_phys: HashMap<usize, Vec<QubitId>> = HashMap::new();
        let mut output_qubits: HashMap<usize, Vec<QubitId>> = HashMap::new();
        let mut used_ancillas: BTreeSet<QubitId> = BTreeSet::new();
        let mut live_ancilla_qubits = 0usize;
        let mut peak_physical_ancillas = 0usize;
        let mut total_gates_emitted = 0usize;

        for &action in &self.actions {
            match action {
                PebbleAction::Compute(node_id) => {
                    let node = dag.get_node(node_id).ok_or_else(|| {
                        format!("Schedule references unknown node {}", node_id)
                    })?;
                    let is_output = output_set.contains(&node_id);
                    let mut phys_targets = Vec::with_capacity(node.target_qubits.len());
                    for &logical_q in &node.target_qubits {
                        let phys_q = if is_output && logical_q.get_index() < initial_num_qubits {
                            logical_q
                        } else if is_output {
                            circuit.allocate_qubit()
                        } else {
                            let q = pool.acquire(circuit);
                            used_ancillas.insert(q);
                            live_ancilla_qubits += 1;
                            if live_ancilla_qubits > peak_physical_ancillas {
                                peak_physical_ancillas = live_ancilla_qubits;
                            }
                            q
                        };
                        active_map.insert(logical_q, phys_q);
                        phys_targets.push(phys_q);
                    }
                    if is_output {
                        output_qubits.insert(node_id, phys_targets.clone());
                    }
                    node_phys.insert(node_id, phys_targets);

                    for gate in &node.compute_gates {
                        let remapped = remap_gate(gate, &active_map);
                        circuit.push_gate(remapped);
                        total_gates_emitted += 1;
                    }
                }
                PebbleAction::Uncompute(node_id) => {
                    let node = dag.get_node(node_id).ok_or_else(|| {
                        format!("Schedule references unknown node {}", node_id)
                    })?;
                    if output_set.contains(&node_id) {
                        return Err(format!(
                            "Cannot uncompute designated output node {}",
                            node_id
                        ));
                    }
                    for gate in node.compute_gates.iter().rev() {
                        let remapped = remap_gate(gate, &active_map);
                        let adj = remapped.adjoint().ok_or_else(|| {
                            format!(
                                "Node {} contains non-unitary gate that cannot be uncomputed",
                                node_id
                            )
                        })?;
                        circuit.push_gate(adj);
                        total_gates_emitted += 1;
                    }
                    let phys_targets = node_phys.remove(&node_id).unwrap_or_default();
                    for &logical_q in &node.target_qubits {
                        active_map.remove(&logical_q);
                    }
                    for phys_q in phys_targets {
                        live_ancilla_qubits = live_ancilla_qubits.saturating_sub(1);
                        pool.release(phys_q);
                        circuit.record_uncomputed_ancilla(phys_q);
                    }
                }
            }
        }

        Ok(PebbleEmission {
            output_qubits,
            ancilla_qubits: used_ancillas.into_iter().collect(),
            peak_physical_ancillas,
            total_gates_emitted,
            recycled_allocations: pool.get_recycled_allocations(),
        })
    }
}

/// Directed acyclic graph of reversible `qfree` computation steps for Bennett pebbling.
#[derive(Debug, Clone)]
pub struct PebbleDag {
    nodes: Vec<PebbleNode>,
    output_nodes: Vec<usize>,
}

impl PebbleDag {
    /// Constructs and validates a `PebbleDag`, automatically marking all sink nodes
    /// (out-degree 0) as the designated output nodes.
    ///
    /// @param nodes Ordered list of `PebbleNode`s with `nodes[i].id == i`.
    /// @return Validated `PebbleDag` or `Err(String)` on invalid IDs or cycles.
    pub fn new(nodes: Vec<PebbleNode>) -> Result<Self, String> {
        if nodes.is_empty() {
            return Err("PebbleDag must contain at least one node".to_string());
        }
        let n = nodes.len();
        let mut has_dependent = vec![false; n];
        for (idx, node) in nodes.iter().enumerate() {
            if node.id != idx {
                return Err(format!(
                    "PebbleNode at index {} has mismatched id {}",
                    idx, node.id
                ));
            }
            for &dep in &node.deps {
                if dep >= n {
                    return Err(format!(
                        "PebbleNode {} references out-of-range dependency {}",
                        idx, dep
                    ));
                }
                if dep == idx {
                    return Err(format!("PebbleNode {} cannot depend on itself", idx));
                }
                has_dependent[dep] = true;
            }
        }
        let output_nodes: Vec<usize> = (0..n).filter(|&i| !has_dependent[i]).collect();
        Self::with_outputs(nodes, output_nodes)
    }

    /// Constructs and validates a `PebbleDag` with explicit `output_nodes`.
    ///
    /// @param nodes Ordered list of `PebbleNode`s with `nodes[i].id == i`.
    /// @param output_nodes Non-empty list of sink node IDs that remain pebbled at completion.
    /// @return Validated `PebbleDag` or `Err(String)` on cycles or invalid outputs.
    pub fn with_outputs(
        nodes: Vec<PebbleNode>,
        output_nodes: Vec<usize>,
    ) -> Result<Self, String> {
        if nodes.is_empty() {
            return Err("PebbleDag must contain at least one node".to_string());
        }
        if output_nodes.is_empty() {
            return Err("PebbleDag must designate at least one output node".to_string());
        }
        let n = nodes.len();
        let mut seen_out = HashSet::new();
        for &out in &output_nodes {
            if out >= n {
                return Err(format!("Output node {} is out of range (n = {})", out, n));
            }
            if !seen_out.insert(out) {
                return Err(format!("Duplicate output node {}", out));
            }
        }
        for (idx, node) in nodes.iter().enumerate() {
            if node.id != idx {
                return Err(format!(
                    "PebbleNode at index {} has mismatched id {}",
                    idx, node.id
                ));
            }
            for &dep in &node.deps {
                if dep >= n || dep == idx {
                    return Err(format!(
                        "PebbleNode {} has invalid dependency {}",
                        idx, dep
                    ));
                }
                if seen_out.contains(&dep) {
                    return Err(format!(
                        "Designated output node {} cannot be a dependency of node {}",
                        dep, idx
                    ));
                }
            }
        }
        let dag = Self {
            nodes,
            output_nodes,
        };
        let _ = dag.topological_order()?;
        Ok(dag)
    }

    /// Builds a pure structural linear chain DAG of `num_steps` steps (`0 -> 1 -> ... -> N-1`)
    /// with empty gate lists for schedule analysis and CLI diagnostics.
    ///
    /// @param num_steps Number of steps $N \ge 1$.
    /// @return Linear chain `PebbleDag` or `Err(String)` if `num_steps == 0`.
    pub fn linear_chain(num_steps: usize) -> Result<Self, String> {
        if num_steps == 0 {
            return Err("Linear chain must have at least 1 step".to_string());
        }
        let mut nodes = Vec::with_capacity(num_steps);
        for i in 0..num_steps {
            let deps = if i == 0 { Vec::new() } else { vec![i - 1] };
            nodes.push(PebbleNode::new(i, Vec::new(), deps, vec![QubitId::new(i)]));
        }
        Self::new(nodes)
    }

    /// Returns all nodes in the DAG.
    ///
    /// @return Slice of `PebbleNode`.
    pub fn get_nodes(&self) -> &[PebbleNode] {
        &self.nodes
    }

    /// Returns the node with identifier `id`, if present.
    ///
    /// @param id Node index.
    /// @return Optional reference to `PebbleNode`.
    pub fn get_node(&self, id: usize) -> Option<&PebbleNode> {
        self.nodes.get(id)
    }

    /// Returns the designated output node IDs that remain pebbled at the end of a schedule.
    ///
    /// @return Slice of output node IDs.
    pub fn get_output_nodes(&self) -> &[usize] {
        &self.output_nodes
    }

    /// Computes the theoretical minimum number of intermediate ancilla pebbles required
    /// for a linear reversible chain of `num_steps` steps: $\lceil \log_2 N \rceil$ (0 for $N = 1$).
    ///
    /// @param num_steps Number of steps $N \ge 1$.
    /// @return Minimum intermediate ancilla pebble count.
    pub fn min_chain_ancillas(num_steps: usize) -> usize {
        if num_steps <= 1 {
            return 0;
        }
        let mut k = 1usize;
        let mut cap = 2usize;
        while cap < num_steps {
            k += 1;
            cap = cap.saturating_mul(2);
        }
        k
    }

    /// Solves Bennett's reversible pebble game on a linear chain of `num_steps` nodes
    /// (`0 -> 1 -> ... -> num_steps - 1`) under an ancilla budget of `max_pebbles`.
    ///
    /// Guarantees via exact dynamic programming (minimum total steps for the given budget)
    /// and post-synthesis verification that:
    /// 1. Every `Compute(v)` / `Uncompute(v)` executes only when all direct dependencies of `v`
    ///    are currently pebbled.
    /// 2. Peak simultaneous intermediate ancilla pebbles never exceeds `max_pebbles`.
    /// 3. At completion, the final output node `num_steps - 1` is pebbled and all intermediate
    ///    ancillas `0..num_steps - 1` are unpebbled (restored to $|0\rangle$).
    ///
    /// @param num_steps Number of steps $N \ge 1$ in the chain.
    /// @param max_pebbles Maximum simultaneous intermediate ancilla pebbles $K$.
    /// @return `Ok(Vec<PebbleAction>)` or `Err(String)` if `max_pebbles` is below the lower bound.
    pub fn solve_bennett(
        num_steps: usize,
        max_pebbles: usize,
    ) -> Result<Vec<PebbleAction>, String> {
        if num_steps == 0 {
            return Err("Bennett pebble game requires num_steps >= 1".to_string());
        }
        let min_needed = Self::min_chain_ancillas(num_steps);
        if max_pebbles < min_needed {
            return Err(format!(
                "Insufficient ancilla budget: budget {} is below theoretical minimum {} for {}-step reversible chain",
                max_pebbles, min_needed, num_steps
            ));
        }
        if num_steps == 1 {
            return Ok(vec![PebbleAction::Compute(0)]);
        }

        let num_ancillas = num_steps - 1;
        let k_eff = max_pebbles.min(num_ancillas);
        let actions = solve_chain_optimal_dp(num_steps, k_eff)?;

        let chain_dag = Self::linear_chain(num_steps)?;
        verify_pebble_schedule(&chain_dag, &actions, Some(max_pebbles))?;
        Ok(actions)
    }

    /// Synthesizes and verifies a `PebbleSchedule` for this arbitrary `qfree` DAG under `strategy`.
    ///
    /// Supports linear chains (via exact Bennett DP), trees, diamond DAGs, and multi-output DAGs.
    ///
    /// @param strategy Desired uncomputation tradeoff (`SpaceOptimal`, `GateOptimal`, `Balanced(K)`).
    /// @return Verified `PebbleSchedule` or `Err(String)` if `Balanced(K)` is infeasible.
    pub fn solve_for_dag(&self, strategy: UncomputeStrategy) -> Result<PebbleSchedule, String> {
        if let UncomputeStrategy::Balanced(0) = strategy {
            return Err("Balanced ancilla budget must be at least 1".to_string());
        }

        let output_set: HashSet<usize> = self.output_nodes.iter().copied().collect();
        let ancilla_nodes: Vec<usize> = (0..self.nodes.len())
            .filter(|id| !output_set.contains(id))
            .collect();

        let actions = match strategy {
            UncomputeStrategy::GateOptimal => self.solve_gate_optimal(&output_set)?,
            UncomputeStrategy::SpaceOptimal => {
                if let Some(chain_order) = self.detect_linear_chain() {
                    let min_k = Self::min_chain_ancillas(chain_order.len());
                    let raw = Self::solve_bennett(chain_order.len(), min_k.max(1))?;
                    remap_chain_actions(&raw, &chain_order)
                } else {
                    self.solve_general_dag_min_space(&ancilla_nodes, &output_set)?
                }
            }
            UncomputeStrategy::Balanced(budget) => {
                if budget >= ancilla_nodes.len() {
                    self.solve_gate_optimal(&output_set)?
                } else if let Some(chain_order) = self.detect_linear_chain() {
                    let raw = Self::solve_bennett(chain_order.len(), budget)?;
                    remap_chain_actions(&raw, &chain_order)
                } else {
                    self.solve_general_dag_with_budget(&ancilla_nodes, &output_set, budget)?
                }
            }
        };

        let budget_limit = match strategy {
            UncomputeStrategy::Balanced(k) => Some(k),
            _ => None,
        };
        let peak_ancillas = verify_pebble_schedule(self, &actions, budget_limit)?;
        let total_compute_steps = actions
            .iter()
            .filter(|a| matches!(a, PebbleAction::Compute(_)))
            .count();
        let total_uncompute_steps = actions.len() - total_compute_steps;

        Ok(PebbleSchedule {
            actions,
            peak_ancillas,
            total_compute_steps,
            total_uncompute_steps,
            strategy,
        })
    }

    /// Computes a topological ordering of the DAG using Kahn's algorithm, rejecting cycles.
    ///
    /// @return Ordered `Vec<usize>` where every dependency precedes its dependents.
    fn topological_order(&self) -> Result<Vec<usize>, String> {
        let n = self.nodes.len();
        let mut in_degree = vec![0usize; n];
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (idx, node) in self.nodes.iter().enumerate() {
            let mut seen = HashSet::new();
            for &dep in &node.deps {
                if seen.insert(dep) {
                    in_degree[idx] += 1;
                    dependents[dep].push(idx);
                }
            }
        }
        let mut ready = BTreeSet::new();
        for (idx, &deg) in in_degree.iter().enumerate() {
            if deg == 0 {
                ready.insert(idx);
            }
        }
        let mut order = Vec::with_capacity(n);
        while let Some(&node) = ready.iter().next() {
            ready.remove(&node);
            order.push(node);
            for &child in &dependents[node] {
                in_degree[child] -= 1;
                if in_degree[child] == 0 {
                    ready.insert(child);
                }
            }
        }
        if order.len() != n {
            return Err("PebbleDag contains a dependency cycle".to_string());
        }
        Ok(order)
    }

    /// Detects if this DAG is a single linear chain and returns its node IDs from root to sink.
    ///
    /// @return `Some(Vec<usize>)` in chain order if linear, else `None`.
    fn detect_linear_chain(&self) -> Option<Vec<usize>> {
        if self.output_nodes.len() != 1 {
            return None;
        }
        let order = self.topological_order().ok()?;
        if *order.last()? != self.output_nodes[0] {
            return None;
        }
        if !self.nodes[order[0]].deps.is_empty() {
            return None;
        }
        for i in 1..order.len() {
            let deps = &self.nodes[order[i]].deps;
            if deps.len() != 1 || deps[0] != order[i - 1] {
                return None;
            }
        }
        Some(order)
    }

    /// Emits the `GateOptimal` schedule: topological forward pass + reverse-topological uncompute.
    ///
    /// @param output_set Set of designated output node IDs.
    /// @return Minimal-gate `Vec<PebbleAction>`.
    fn solve_gate_optimal(&self, output_set: &HashSet<usize>) -> Result<Vec<PebbleAction>, String> {
        let topo = self.topological_order()?;
        let mut actions = Vec::with_capacity(topo.len() * 2);
        for &node in &topo {
            actions.push(PebbleAction::Compute(node));
        }
        for &node in topo.iter().rev() {
            if !output_set.contains(&node) {
                actions.push(PebbleAction::Uncompute(node));
            }
        }
        Ok(actions)
    }

    /// Finds a minimum-ancilla schedule for an arbitrary non-chain DAG.
    ///
    /// Uses exact shortest-path state-space BFS for DAGs with $\le 14$ ancillas, falling back
    /// to recursive Sethi–Ullman reversible pebbling for larger DAGs.
    ///
    /// @param ancilla_nodes Slice of non-output node IDs.
    /// @param output_set Set of designated output node IDs.
    /// @return Optimal/minimal-space `Vec<PebbleAction>`.
    fn solve_general_dag_min_space(
        &self,
        ancilla_nodes: &[usize],
        output_set: &HashSet<usize>,
    ) -> Result<Vec<PebbleAction>, String> {
        if ancilla_nodes.is_empty() {
            return self.solve_gate_optimal(output_set);
        }
        if ancilla_nodes.len() <= 14 {
            for k in 1..=ancilla_nodes.len() {
                if let Some(actions) = self.bfs_dag_with_budget(ancilla_nodes, k) {
                    return Ok(actions);
                }
            }
        }
        self.recursive_dag_pebble(usize::MAX)
    }

    /// Solves an arbitrary non-chain DAG under an explicit ancilla `budget`.
    ///
    /// @param ancilla_nodes Slice of non-output node IDs.
    /// @param output_set Set of designated output node IDs.
    /// @param budget Maximum allowed simultaneous ancilla pebbles.
    /// @return Valid `Vec<PebbleAction>` or descriptive infeasibility error.
    fn solve_general_dag_with_budget(
        &self,
        ancilla_nodes: &[usize],
        output_set: &HashSet<usize>,
        budget: usize,
    ) -> Result<Vec<PebbleAction>, String> {
        if ancilla_nodes.len() <= 14 {
            if let Some(actions) = self.bfs_dag_with_budget(ancilla_nodes, budget) {
                return Ok(actions);
            }
            let mut min_needed = ancilla_nodes.len();
            for k in (budget + 1)..=ancilla_nodes.len() {
                if self.bfs_dag_with_budget(ancilla_nodes, k).is_some() {
                    min_needed = k;
                    break;
                }
            }
            return Err(format!(
                "Insufficient ancilla budget: budget {} is below theoretical minimum {} for this {}-node DAG",
                budget,
                min_needed,
                self.nodes.len()
            ));
        }

        if let Ok(actions) = self.recursive_dag_pebble(budget) {
            return Ok(actions);
        }
        let fallback = self.solve_gate_optimal(output_set)?;
        let fallback_peak = verify_pebble_schedule(self, &fallback, None)?;
        if fallback_peak <= budget {
            Ok(fallback)
        } else {
            Err(format!(
                "Insufficient ancilla budget: budget {} cannot pebble this {}-node DAG (minimum required > {})",
                budget,
                self.nodes.len(),
                budget
            ))
        }
    }

    /// Exact shortest-path BFS in the reversible pebble configuration space for $|A| \le 14$.
    ///
    /// For single-output DAGs, finds the shortest path from empty ancilla mask `0` to any state
    /// where all dependencies of the output node are pebbled, emits `Compute(out)`, and mirrors
    /// the path in reverse to uncompute all ancillas back to `0`.
    ///
    /// @param ancilla_nodes Ordered list of non-output node IDs (len <= 14).
    /// @param budget Maximum simultaneous ancilla pebbles.
    /// @return `Some(Vec<PebbleAction>)` if feasible within `budget`, else `None`.
    fn bfs_dag_with_budget(
        &self,
        ancilla_nodes: &[usize],
        budget: usize,
    ) -> Option<Vec<PebbleAction>> {
        let num_anc = ancilla_nodes.len();
        let mut anc_bit: HashMap<usize, usize> = HashMap::with_capacity(num_anc);
        for (bit, &node_id) in ancilla_nodes.iter().enumerate() {
            anc_bit.insert(node_id, bit);
        }
        let anc_dep_masks: Vec<u16> = ancilla_nodes
            .iter()
            .map(|&nid| {
                let mut m = 0u16;
                for &dep in &self.nodes[nid].deps {
                    if let Some(&b) = anc_bit.get(&dep) {
                        m |= 1u16 << b;
                    }
                }
                m
            })
            .collect();

        if self.output_nodes.len() == 1 {
            let out_id = self.output_nodes[0];
            let mut out_dep_mask = 0u16;
            for &dep in &self.nodes[out_id].deps {
                if let Some(&b) = anc_bit.get(&dep) {
                    out_dep_mask |= 1u16 << b;
                }
            }
            if out_dep_mask == 0 {
                return Some(vec![PebbleAction::Compute(out_id)]);
            }

            let mut parent: HashMap<u16, (u16, PebbleAction)> = HashMap::new();
            let mut visited: HashSet<u16> = HashSet::new();
            let mut queue: VecDeque<u16> = VecDeque::new();
            visited.insert(0u16);
            queue.push_back(0u16);

            let mut goal_mask: Option<u16> = None;
            while let Some(mask) = queue.pop_front() {
                if (mask & out_dep_mask) == out_dep_mask {
                    goal_mask = Some(mask);
                    break;
                }
                let pop = mask.count_ones() as usize;
                for bit in 0..num_anc {
                    let req = anc_dep_masks[bit];
                    if (mask & req) != req {
                        continue;
                    }
                    let bit_flag = 1u16 << bit;
                    let is_set = (mask & bit_flag) != 0;
                    if !is_set && pop + 1 > budget {
                        continue;
                    }
                    let next = mask ^ bit_flag;
                    if visited.insert(next) {
                        let act = if is_set {
                            PebbleAction::Uncompute(ancilla_nodes[bit])
                        } else {
                            PebbleAction::Compute(ancilla_nodes[bit])
                        };
                        parent.insert(next, (mask, act));
                        queue.push_back(next);
                    }
                }
            }

            let goal = goal_mask?;
            let mut forward = Vec::new();
            let mut cur = goal;
            while cur != 0 {
                let (prev, act) = parent[&cur];
                forward.push(act);
                cur = prev;
            }
            forward.reverse();

            let mut actions = Vec::with_capacity(forward.len() * 2 + 1);
            actions.extend(forward.iter().copied());
            actions.push(PebbleAction::Compute(out_id));
            actions.extend(invert_pebble_actions(&forward));
            return Some(actions);
        }

        // General multi-output DAG (|O| <= 16): state = (ancilla_mask, outputs_done_mask)
        let num_out = self.output_nodes.len();
        if num_out > 16 {
            return None;
        }
        let out_dep_masks: Vec<u16> = self
            .output_nodes
            .iter()
            .map(|&oid| {
                let mut m = 0u16;
                for &dep in &self.nodes[oid].deps {
                    if let Some(&b) = anc_bit.get(&dep) {
                        m |= 1u16 << b;
                    }
                }
                m
            })
            .collect();
        let all_outputs_mask = ((1u32 << num_out) - 1) as u16;
        let goal_state = (0u16, all_outputs_mask);

        let mut parent: HashMap<(u16, u16), ((u16, u16), PebbleAction)> = HashMap::new();
        let mut visited: HashSet<(u16, u16)> = HashSet::new();
        let mut queue: VecDeque<(u16, u16)> = VecDeque::new();
        visited.insert((0, 0));
        queue.push_back((0, 0));

        while let Some(state @ (amask, omask)) = queue.pop_front() {
            if state == goal_state {
                let mut actions = Vec::new();
                let mut cur = state;
                while cur != (0, 0) {
                    let (prev, act) = parent[&cur];
                    actions.push(act);
                    cur = prev;
                }
                actions.reverse();
                return Some(actions);
            }
            for oi in 0..num_out {
                let oflag = 1u16 << oi;
                if (omask & oflag) == 0 && (amask & out_dep_masks[oi]) == out_dep_masks[oi] {
                    let next = (amask, omask | oflag);
                    if visited.insert(next) {
                        parent.insert(next, (state, PebbleAction::Compute(self.output_nodes[oi])));
                        queue.push_back(next);
                    }
                }
            }
            let pop = amask.count_ones() as usize;
            for bit in 0..num_anc {
                let req = anc_dep_masks[bit];
                if (amask & req) != req {
                    continue;
                }
                let bit_flag = 1u16 << bit;
                let is_set = (amask & bit_flag) != 0;
                if !is_set && pop + 1 > budget {
                    continue;
                }
                let next = (amask ^ bit_flag, omask);
                if visited.insert(next) {
                    let act = if is_set {
                        PebbleAction::Uncompute(ancilla_nodes[bit])
                    } else {
                        PebbleAction::Compute(ancilla_nodes[bit])
                    };
                    parent.insert(next, (state, act));
                    queue.push_back(next);
                }
            }
        }
        None
    }

    /// Recursive Sethi–Ullman heaviest-first reversible DAG pebbler for large non-chain DAGs.
    ///
    /// @param budget Maximum allowed simultaneous ancilla pebbles.
    /// @return Valid `Vec<PebbleAction>` or `Err(String)` if budget is exceeded.
    fn recursive_dag_pebble(&self, budget: usize) -> Result<Vec<PebbleAction>, String> {
        let mut weights = vec![0usize; self.nodes.len()];
        let topo = self.topological_order()?;
        for &v in &topo {
            let mut dep_w: Vec<usize> = self.nodes[v].deps.iter().map(|&d| weights[d]).collect();
            dep_w.sort_unstable_by(|a, b| b.cmp(a));
            let mut needed = 1usize;
            for (idx, w) in dep_w.into_iter().enumerate() {
                needed = needed.max(idx + w);
            }
            weights[v] = needed;
        }

        let mut all_actions = Vec::new();
        for &out_id in &self.output_nodes {
            let mut pinned = HashSet::new();
            let mut dep_traces: Vec<(usize, Vec<PebbleAction>)> = Vec::new();
            let mut deps = self.nodes[out_id].deps.clone();
            deps.sort_unstable_by(|a, b| weights[*b].cmp(&weights[*a]));
            for d in deps {
                if !pinned.contains(&d) {
                    let trace = self.pebble_subtree_recursive(d, &pinned, &weights)?;
                    all_actions.extend(trace.iter().copied());
                    pinned.insert(d);
                    dep_traces.push((d, trace));
                }
            }
            all_actions.push(PebbleAction::Compute(out_id));
            for (_, trace) in dep_traces.into_iter().rev() {
                all_actions.extend(invert_pebble_actions(&trace));
            }
        }

        let limit = if budget == usize::MAX {
            None
        } else {
            Some(budget)
        };
        verify_pebble_schedule(self, &all_actions, limit)?;
        Ok(all_actions)
    }

    /// Recursively pebbles node `target` while preserving all `pinned` nodes, then uncomputes
    /// all newly introduced scratch dependencies so only `pinned ∪ {target}` remains pebbled.
    ///
    /// @param target Node to compute and leave pebbled.
    /// @param pinned Set of ancestor/sibling nodes currently pebbled.
    /// @param weights Sethi–Ullman space-weight heuristic per node.
    /// @return Action slice transitioning `pinned` to `pinned ∪ {target}`.
    fn pebble_subtree_recursive(
        &self,
        target: usize,
        pinned: &HashSet<usize>,
        weights: &[usize],
    ) -> Result<Vec<PebbleAction>, String> {
        if pinned.contains(&target) {
            return Ok(Vec::new());
        }
        let mut local_pinned = pinned.clone();
        let mut actions = Vec::new();
        let mut dep_traces: Vec<(usize, Vec<PebbleAction>)> = Vec::new();
        let mut deps: Vec<usize> = self.nodes[target]
            .deps
            .iter()
            .copied()
            .filter(|d| !local_pinned.contains(d))
            .collect();
        deps.sort_unstable_by(|a, b| weights[*b].cmp(&weights[*a]));

        for d in deps {
            if !local_pinned.contains(&d) {
                let trace = self.pebble_subtree_recursive(d, &local_pinned, weights)?;
                actions.extend(trace.iter().copied());
                local_pinned.insert(d);
                dep_traces.push((d, trace));
            }
        }
        actions.push(PebbleAction::Compute(target));
        for (_, trace) in dep_traces.into_iter().rev() {
            actions.extend(invert_pebble_actions(&trace));
        }
        Ok(actions)
    }
}

/// Validates every reversible pebbling invariant for `actions` against `dag` and returns
/// the peak simultaneous intermediate ancilla pebble count.
///
/// Checks:
/// 1. Every `Compute(v)` occurs only when `v` is unpebbled and all direct deps of `v` are pebbled.
/// 2. Every `Uncompute(v)` occurs only when `v` is pebbled and all direct deps of `v` are pebbled.
/// 3. Simultaneous intermediate ancilla pebbles never exceed `max_ancillas` (if `Some`).
/// 4. Final pebbled set equals `dag.get_output_nodes()` exactly (all intermediates unpebbled).
///
/// @param dag Target `PebbleDag`.
/// @param actions Candidate sequence of `PebbleAction`s.
/// @param max_ancillas Optional strict upper bound on simultaneous ancilla pebbles.
/// @return `Ok(peak_ancillas)` on full verification, or `Err(String)` describing the violation.
pub fn verify_pebble_schedule(
    dag: &PebbleDag,
    actions: &[PebbleAction],
    max_ancillas: Option<usize>,
) -> Result<usize, String> {
    let output_set: HashSet<usize> = dag.get_output_nodes().iter().copied().collect();
    let mut pebbled: HashSet<usize> = HashSet::new();
    let mut peak_ancillas = 0usize;

    for (step_idx, &action) in actions.iter().enumerate() {
        let node_id = action.get_node_id();
        let node = dag.get_node(node_id).ok_or_else(|| {
            format!(
                "Step {}: action {:?} references invalid node {}",
                step_idx, action, node_id
            )
        })?;

        for &dep in &node.deps {
            if !pebbled.contains(&dep) {
                return Err(format!(
                    "Step {}: cannot execute {:?} because dependency node {} is not pebbled",
                    step_idx, action, dep
                ));
            }
        }

        match action {
            PebbleAction::Compute(id) => {
                if !pebbled.insert(id) {
                    return Err(format!(
                        "Step {}: cannot Compute({}) because node {} is already pebbled",
                        step_idx, id, id
                    ));
                }
            }
            PebbleAction::Uncompute(id) => {
                if !pebbled.remove(&id) {
                    return Err(format!(
                        "Step {}: cannot Uncompute({}) because node {} is not pebbled",
                        step_idx, id, id
                    ));
                }
            }
        }

        let current_ancillas = pebbled.iter().filter(|id| !output_set.contains(id)).count();
        if current_ancillas > peak_ancillas {
            peak_ancillas = current_ancillas;
        }
        if let Some(limit) = max_ancillas {
            if current_ancillas > limit {
                return Err(format!(
                    "Step {}: simultaneous ancillas {} exceeded budget {}",
                    step_idx, current_ancillas, limit
                ));
            }
        }
    }

    if pebbled != output_set {
        return Err(format!(
            "Final pebbled state {:?} does not match expected output nodes {:?}",
            pebbled, output_set
        ));
    }

    Ok(peak_ancillas)
}

/// Exact dynamic programming tables for optimal Bennett reversible pebbling on a linear chain.
struct ChainDpTables {
    /// Optimal split `s` achieving minimal clean-pebble cost (`0` means base case `m == 1`).
    clean_split: Vec<Vec<usize>>,
    /// `reach_cost[m][k]`: min actions to reach a state containing node `start+m-1` using `<= k` pebbles.
    reach_cost: Vec<Vec<usize>>,
    /// Optimal split `s` achieving `reach_cost[m][k]` (`0` means direct straight-line `m <= k`).
    reach_split: Vec<Vec<usize>>,
}

impl ChainDpTables {
    /// Builds exact Bennett DP tables for `max_m` ancillas and up to `max_k` pebbles.
    ///
    /// @param max_m Number of intermediate ancillas ($N - 1$).
    /// @param max_k Maximum ancilla pebble budget $K$.
    /// @return Populated `ChainDpTables`.
    fn build(max_m: usize, max_k: usize) -> Self {
        let inf = usize::MAX / 4;
        let mut clean_cost = vec![vec![inf; max_k + 1]; max_m + 1];
        let mut clean_split = vec![vec![0usize; max_k + 1]; max_m + 1];
        let mut reach_cost = vec![vec![inf; max_k + 1]; max_m + 1];
        let mut reach_split = vec![vec![0usize; max_k + 1]; max_m + 1];

        for k in 1..=max_k {
            clean_cost[1][k] = 1;
            reach_cost[1][k] = 1;
        }
        for k in 0..=max_k {
            reach_cost[0][k] = 0;
        }

        for k in 2..=max_k {
            for m in 2..=max_m {
                let mut best = inf;
                let mut best_s = 0usize;
                for s in 1..m {
                    let c1 = clean_cost[s][k];
                    let c2 = clean_cost[m - s][k - 1];
                    let c3 = clean_cost[s][k - 1];
                    if c1 < inf && c2 < inf && c3 < inf {
                        let total = c1 + c2 + c3;
                        if total < best {
                            best = total;
                            best_s = s;
                        }
                    }
                }
                clean_cost[m][k] = best;
                clean_split[m][k] = best_s;
            }
        }

        for k in 1..=max_k {
            for m in 1..=max_m {
                if m <= k {
                    reach_cost[m][k] = m;
                    reach_split[m][k] = 0;
                    continue;
                }
                if k == 1 {
                    continue;
                }
                let mut best = inf;
                let mut best_s = 0usize;
                for s in 1..m {
                    let c1 = clean_cost[s][k];
                    let c2 = reach_cost[m - s][k - 1];
                    if c1 < inf && c2 < inf {
                        let total = c1 + c2;
                        if total < best {
                            best = total;
                            best_s = s;
                        }
                    }
                }
                reach_cost[m][k] = best;
                reach_split[m][k] = best_s;
            }
        }

        Self {
            clean_split,
            reach_cost,
            reach_split,
        }
    }

    /// Reconstructs the action sequence leaving a single pebble at `start + m - 1` using `<= k` pebbles.
    ///
    /// @param start Starting node index in the chain.
    /// @param m Sub-chain length ($m \ge 1$).
    /// @param k Available pebble budget.
    /// @param out Output action accumulator.
    fn emit_clean(&self, start: usize, m: usize, k: usize, out: &mut Vec<PebbleAction>) {
        if m == 1 {
            out.push(PebbleAction::Compute(start));
            return;
        }
        let s = self.clean_split[m][k];
        self.emit_clean(start, s, k, out);
        self.emit_clean(start + s, m - s, k - 1, out);
        let mut uncompute_prefix = Vec::new();
        self.emit_clean(start, s, k - 1, &mut uncompute_prefix);
        out.extend(invert_pebble_actions(&uncompute_prefix));
    }

    /// Reconstructs the shortest forward reach sequence to pebble `start + m - 1` using `<= k` pebbles.
    ///
    /// @param start Starting node index in the chain.
    /// @param m Sub-chain length ($m \ge 0$).
    /// @param k Available pebble budget.
    /// @param out Output action accumulator.
    fn emit_reach(&self, start: usize, m: usize, k: usize, out: &mut Vec<PebbleAction>) {
        if m == 0 {
            return;
        }
        let s = self.reach_split[m][k];
        if s == 0 {
            for idx in start..(start + m) {
                out.push(PebbleAction::Compute(idx));
            }
            return;
        }
        self.emit_clean(start, s, k, out);
        self.emit_reach(start + s, m - s, k - 1, out);
    }
}

/// Synthesizes the exact minimum-step Bennett pebble schedule for a linear chain of `num_steps`
/// steps (`num_steps >= 2`) with ancilla budget `k`.
///
/// @param num_steps Total chain length $N \ge 2$.
/// @param k Effective ancilla budget $1 \le k \le N - 1$.
/// @return Optimal `Vec<PebbleAction>` or `Err(String)` if infeasible.
fn solve_chain_optimal_dp(num_steps: usize, k: usize) -> Result<Vec<PebbleAction>, String> {
    let m = num_steps - 1;
    let tables = ChainDpTables::build(m, k);
    let inf = usize::MAX / 4;
    if tables.reach_cost[m][k] >= inf {
        return Err(format!(
            "Insufficient ancilla budget {} for {}-step reversible chain",
            k, num_steps
        ));
    }

    let mut forward = Vec::with_capacity(tables.reach_cost[m][k]);
    tables.emit_reach(0, m, k, &mut forward);

    let mut actions = Vec::with_capacity(forward.len() * 2 + 1);
    actions.extend(forward.iter().copied());
    actions.push(PebbleAction::Compute(num_steps - 1));
    actions.extend(invert_pebble_actions(&forward));
    Ok(actions)
}

/// Inverts a sequence of reversible `PebbleAction`s by reversing order and swapping `Compute`/`Uncompute`.
///
/// @param actions Forward action slice.
/// @return Exact reversible inverse action vector.
fn invert_pebble_actions(actions: &[PebbleAction]) -> Vec<PebbleAction> {
    actions
        .iter()
        .rev()
        .map(|&a| match a {
            PebbleAction::Compute(id) => PebbleAction::Uncompute(id),
            PebbleAction::Uncompute(id) => PebbleAction::Compute(id),
        })
        .collect()
}

/// Remaps canonical chain indices `0..n` onto the actual node IDs of a detected linear chain DAG.
///
/// @param actions Schedule over indices `0..n`.
/// @param chain_order Mapping from canonical position to DAG node ID.
/// @return Remapped `Vec<PebbleAction>`.
fn remap_chain_actions(actions: &[PebbleAction], chain_order: &[usize]) -> Vec<PebbleAction> {
    actions
        .iter()
        .map(|&act| match act {
            PebbleAction::Compute(i) => PebbleAction::Compute(chain_order[i]),
            PebbleAction::Uncompute(i) => PebbleAction::Uncompute(chain_order[i]),
        })
        .collect()
}

/// Remaps all `QubitId`s in `gate` according to `map`, leaving unmapped qubits unchanged.
///
/// @param gate Input IR `Gate`.
/// @param map Logical-to-physical `QubitId` substitution table.
/// @return Remapped `Gate`.
fn remap_gate(gate: &Gate, map: &HashMap<QubitId, QubitId>) -> Gate {
    let sub = |q: QubitId| map.get(&q).copied().unwrap_or(q);
    match gate {
        Gate::H(q) => Gate::H(sub(*q)),
        Gate::X(q) => Gate::X(sub(*q)),
        Gate::Y(q) => Gate::Y(sub(*q)),
        Gate::Z(q) => Gate::Z(sub(*q)),
        Gate::S(q) => Gate::S(sub(*q)),
        Gate::Sdg(q) => Gate::Sdg(sub(*q)),
        Gate::T(q) => Gate::T(sub(*q)),
        Gate::Tdg(q) => Gate::Tdg(sub(*q)),
        Gate::Rx(q, a) => Gate::Rx(sub(*q), *a),
        Gate::Ry(q, a) => Gate::Ry(sub(*q), *a),
        Gate::Rz(q, a) => Gate::Rz(sub(*q), *a),
        Gate::Phase(q, a) => Gate::Phase(sub(*q), *a),
        Gate::RxParam(q, a) => Gate::RxParam(sub(*q), a.clone()),
        Gate::RyParam(q, a) => Gate::RyParam(sub(*q), a.clone()),
        Gate::RzParam(q, a) => Gate::RzParam(sub(*q), a.clone()),
        Gate::PhaseParam(q, a) => Gate::PhaseParam(sub(*q), a.clone()),
        Gate::CPhaseParam {
            control,
            target,
            angle,
        } => Gate::CPhaseParam {
            control: sub(*control),
            target: sub(*target),
            angle: angle.clone(),
        },
        Gate::Cx { control, target } => Gate::Cx {
            control: sub(*control),
            target: sub(*target),
        },
        Gate::Cz { control, target } => Gate::Cz {
            control: sub(*control),
            target: sub(*target),
        },
        Gate::CPhase {
            control,
            target,
            angle,
        } => Gate::CPhase {
            control: sub(*control),
            target: sub(*target),
            angle: *angle,
        },
        Gate::Swap(a, b) => Gate::Swap(sub(*a), sub(*b)),
        Gate::Ccx {
            control_a,
            control_b,
            target,
        } => Gate::Ccx {
            control_a: sub(*control_a),
            control_b: sub(*control_b),
            target: sub(*target),
        },
        Gate::StatePrep {
            label,
            qubits,
            amplitudes,
        } => Gate::StatePrep {
            label: label.clone(),
            qubits: qubits.iter().copied().map(sub).collect(),
            amplitudes: amplitudes.clone(),
        },
        Gate::UnitaryMatrix {
            label,
            qubits,
            dimension,
            entries,
        } => Gate::UnitaryMatrix {
            label: label.clone(),
            qubits: qubits.iter().copied().map(sub).collect(),
            dimension: *dimension,
            entries: entries.clone(),
        },
        Gate::Channel {
            label,
            qubits,
            dimension,
            kraus_operators,
        } => Gate::Channel {
            label: label.clone(),
            qubits: qubits.iter().copied().map(sub).collect(),
            dimension: *dimension,
            kraus_operators: kraus_operators.clone(),
        },
        Gate::DensityPrep {
            label,
            qubits,
            dimension,
            entries,
        } => Gate::DensityPrep {
            label: label.clone(),
            qubits: qubits.iter().copied().map(sub).collect(),
            dimension: *dimension,
            entries: entries.clone(),
        },
    }
}
