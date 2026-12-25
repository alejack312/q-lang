//! CFG-aware SABRE routing, exact token-swapping layout reconciliation, and equivalence verification.
//!
//! Maps logical qubits onto a physical `HardwareTarget::coupling_map` using the
//! decay-weighted lookahead heuristic of Li, Ding, and Xie (ASPLOS 2019), extended with:
//! - Noise-weighted log-infidelity costs ($w(u, v) = -\ln(1 - p_{uv})$) when per-edge
//!   calibrations are configured, routing around degraded hardware links.
//! - Spanning-tree leaf-peeling exact token swapping (`route_permutation_on_graph`) guaranteed
//!   to transform any logical-to-physical layout into any target layout on any connected graph.
//! - Recursive CFG-aware dynamic routing over `Op::MeasureBit`, `Op::Reset`, `Op::IfBit`
//!   (SSA $\phi$-node layout reconciliation), and `Op::WhileBit` (loop-invariant layout reconciliation).
//! - Exact permutation-aware equivalence verification via `Statevector` (static) and
//!   quantum-instrument `DensityState` partial-trace/Uhlmann fidelity (dynamic).
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends codegen::qasm, ir::circuit, qit::matrix, qit::state, simulator::complex, simulator::density, simulator::statevector, transpile::resource, transpile::target

use crate::codegen::qasm::emit_openqasm3;
use crate::ir::circuit::{Circuit, Gate, Op, QubitId, Readout};
use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use crate::simulator::density::DensityState;
use crate::simulator::statevector::Statevector;
use crate::transpile::resource::ResourceEstimate;
use crate::transpile::target::HardwareTarget;
use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap, VecDeque};

/// Weight of the extended lookahead set $E$ relative to the front layer $F$ in SABRE scoring.
const EXTENDED_SET_WEIGHT: f64 = 0.5;

/// Maximum number of upcoming 2-qubit gates sampled into the extended lookahead set $E$.
const EXTENDED_SET_LIMIT: usize = 20;

/// Per-SWAP decay increment discouraging immediate back-and-forth SWAP oscillation.
const DECAY_DELTA: f64 = 0.001;

/// Number of SWAPs between periodic decay resets.
const DECAY_RESET_INTERVAL: usize = 5;

/// Number of bidirectional (reverse + forward) layout refinement rounds after the initial pass.
const BIDIRECTIONAL_ROUNDS: usize = 2;

/// Weight applied to candidate SWAP edge log-infidelity when heterogeneous link errors are present.
const SWAP_NOISE_PENALTY_WEIGHT: f64 = 0.5;

/// Tiny hop tie-breaker added to noise-weighted distances so equal-noise paths prefer fewer hops.
const NOISE_HOP_TIEBREAKER: f64 = 1e-9;

/// Complete output of hardware-aware synthesis, SABRE routing, basis translation, and resource analysis.
#[derive(Debug, Clone)]
pub struct TranspileOutcome {
    circuit: Circuit,
    initial_layout: Vec<usize>,
    final_layout: Vec<usize>,
    swaps_inserted: usize,
    reconciliation_swaps: usize,
    resources: ResourceEstimate,
}

impl TranspileOutcome {
    /// Constructs a `TranspileOutcome` from its validated components.
    ///
    /// @param circuit Routed, native-basis translated `Circuit` with `num_qubits = target.get_num_qubits()`.
    /// @param initial_layout Logical-to-physical mapping at circuit start.
    /// @param final_layout Logical-to-physical mapping at circuit end ($\pi$).
    /// @param swaps_inserted Total logical SWAPs inserted by routing before basis expansion.
    /// @param resources Honest `ResourceEstimate` computed on the final circuit.
    /// @return Immutable `TranspileOutcome`.
    pub fn new(
        circuit: Circuit,
        initial_layout: Vec<usize>,
        final_layout: Vec<usize>,
        swaps_inserted: usize,
        resources: ResourceEstimate,
    ) -> Self {
        Self {
            circuit,
            initial_layout,
            final_layout,
            swaps_inserted,
            reconciliation_swaps: 0,
            resources,
        }
    }

    /// Attaches the count of CFG layout-reconciliation SWAPs (`IfBit` $\phi$-nodes and `WhileBit` loops).
    ///
    /// @param reconciliation_swaps Number of reconciliation SWAPs included in `swaps_inserted`.
    /// @return Updated `TranspileOutcome`.
    pub fn with_reconciliation_swaps(mut self, reconciliation_swaps: usize) -> Self {
        self.reconciliation_swaps = reconciliation_swaps;
        self
    }

    /// Returns the routed, native-basis translated `Circuit`.
    ///
    /// @return Reference to transpiled `Circuit`.
    pub fn get_circuit(&self) -> &Circuit {
        &self.circuit
    }

    /// Returns the initial logical-to-physical qubit layout.
    ///
    /// @return Slice where `initial_layout[logical]` is the starting physical qubit index.
    pub fn get_initial_layout(&self) -> &[usize] {
        &self.initial_layout
    }

    /// Returns the final logical-to-physical qubit layout $\pi$ after all SWAPs.
    ///
    /// @return Slice where `final_layout[logical]` is the final physical qubit index.
    pub fn get_final_layout(&self) -> &[usize] {
        &self.final_layout
    }

    /// Returns the total number of routing SWAP gates inserted (including CFG reconciliation SWAPs).
    ///
    /// @return Total inserted SWAP count.
    pub fn get_swaps_inserted(&self) -> usize {
        self.swaps_inserted
    }

    /// Returns the number of SWAP gates inserted specifically for `IfBit`/`WhileBit` layout reconciliation.
    ///
    /// @return CFG layout reconciliation SWAP count.
    pub fn get_reconciliation_swaps(&self) -> usize {
        self.reconciliation_swaps
    }

    /// Returns the honest hardware `ResourceEstimate` for the transpiled circuit.
    ///
    /// @return Reference to `ResourceEstimate`.
    pub fn get_resources(&self) -> &ResourceEstimate {
        &self.resources
    }

    /// Serializes this transpilation outcome to JSON (optionally embedding OpenQASM 3.0).
    ///
    /// @param target_name Name of the targeted hardware topology.
    /// @param basis_name Name of the targeted native gate basis.
    /// @param include_qasm Whether to include the emitted OpenQASM 3.0 string.
    /// @return Valid UTF-8 JSON string.
    pub fn to_json(&self, target_name: &str, basis_name: &str, include_qasm: bool) -> String {
        let init_json: Vec<String> = self.initial_layout.iter().map(|i| i.to_string()).collect();
        let final_json: Vec<String> = self.final_layout.iter().map(|i| i.to_string()).collect();
        let qasm_json = if include_qasm {
            format!("\"{}\"", escape_json_str(&emit_openqasm3(&self.circuit)))
        } else {
            "null".to_string()
        };
        format!(
            "{{\"circuitName\":\"{}\",\"target\":\"{}\",\"basis\":\"{}\",\"physicalQubits\":{},\"initialLayout\":[{}],\"finalLayout\":[{}],\"swapsInserted\":{},\"reconciliationSwaps\":{},\"resources\":{},\"openQasm3\":{}}}",
            escape_json_str(self.circuit.get_name()),
            escape_json_str(target_name),
            escape_json_str(basis_name),
            self.circuit.get_num_qubits(),
            init_json.join(","),
            final_json.join(","),
            self.swaps_inserted,
            self.reconciliation_swaps,
            self.resources.to_json(),
            qasm_json
        )
    }
}

/// Internal result returned by a static or CFG-aware SABRE routing pass.
#[derive(Debug, Clone)]
pub(crate) struct RoutingPass {
    pub circuit: Circuit,
    pub initial_layout: Vec<usize>,
    pub final_layout: Vec<usize>,
    pub swaps_inserted: usize,
    pub reconciliation_swaps: usize,
}

/// Computes an exact sequence of adjacent physical SWAPs along `target.get_coupling_map()`
/// that transforms `current_l2p` into `target_l2p` for every logical qubit.
///
/// Uses spanning-tree leaf peeling (BFS or minimum-noise spanning tree per connected component):
/// vertices are fixed from deepest leaves inward so the remaining unfixed subgraph always stays
/// connected, guaranteeing finite termination without ever disturbing already-placed leaves.
///
/// @param current_l2p Current injective logical-to-physical mapping (`current_l2p[logical] = phys`).
/// @param target_l2p Desired injective logical-to-physical mapping (`target_l2p[logical] = phys`).
/// @param target Physical `HardwareTarget` supplying the coupling graph and link error weights.
/// @return `Ok(Vec<(usize, usize)>)` of valid coupling-map edges to SWAP in order, or `Err(String)`.
pub fn route_permutation_on_graph(
    current_l2p: &[usize],
    target_l2p: &[usize],
    target: &HardwareTarget,
) -> Result<Vec<(usize, usize)>, String> {
    let n_logical = current_l2p.len();
    if target_l2p.len() != n_logical {
        return Err(format!(
            "Layout length mismatch: current_l2p has {}, target_l2p has {}",
            n_logical,
            target_l2p.len()
        ));
    }
    let n_phys = target.get_num_qubits();
    let mut l2p = current_l2p.to_vec();
    let mut p2l: Vec<Option<usize>> = vec![None; n_phys];
    let mut target_p2l: Vec<Option<usize>> = vec![None; n_phys];

    for (logical, (&cur_p, &tgt_p)) in current_l2p.iter().zip(target_l2p.iter()).enumerate() {
        if cur_p >= n_phys || tgt_p >= n_phys {
            return Err(format!(
                "Physical qubit index out of bounds for {}-qubit target (logical {} maps {} -> {})",
                n_phys, logical, cur_p, tgt_p
            ));
        }
        if p2l[cur_p].is_some() {
            return Err(format!(
                "Duplicate physical qubit {} in current_l2p",
                cur_p
            ));
        }
        if target_p2l[tgt_p].is_some() {
            return Err(format!(
                "Duplicate physical qubit {} in target_l2p",
                tgt_p
            ));
        }
        p2l[cur_p] = Some(logical);
        target_p2l[tgt_p] = Some(logical);
    }

    if l2p == target_l2p {
        return Ok(Vec::new());
    }

    // Build spanning forest (minimum-noise spanning tree per component if heterogeneous, else BFS).
    let (comp_id, peel_orders) = build_component_peel_orders(target);
    for logical in 0..n_logical {
        if comp_id[current_l2p[logical]] != comp_id[target_l2p[logical]] {
            return Err(format!(
                "Cannot reconcile logical qubit {} from physical {} to {} across disconnected components",
                logical, current_l2p[logical], target_l2p[logical]
            ));
        }
    }

    let mut fixed = vec![false; n_phys];
    let mut swaps = Vec::new();
    let use_noise = target.has_heterogeneous_edge_errors();

    for component_peel in peel_orders {
        for v in component_peel {
            if l2p == target_l2p {
                break;
            }
            match target_p2l[v] {
                Some(logical) => {
                    let src = l2p[logical];
                    if src != v {
                        let path = shortest_path_in_unfixed(src, v, &fixed, target, use_noise)?;
                        for pair in path.windows(2) {
                            apply_physical_swap(pair[0], pair[1], &mut l2p, &mut p2l, &mut swaps);
                        }
                    }
                    fixed[v] = true;
                }
                None => {
                    if p2l[v].is_some() {
                        // Vacate the logical qubit currently at leaf `v` by pulling the nearest
                        // unoccupied unfixed vertex `hole` to `v` inside the unfixed subgraph.
                        let path = shortest_path_to_empty_in_unfixed(
                            v, &fixed, &p2l, target, use_noise,
                        )?;
                        for pair in path.windows(2).rev() {
                            apply_physical_swap(pair[0], pair[1], &mut l2p, &mut p2l, &mut swaps);
                        }
                    }
                    fixed[v] = true;
                }
            }
        }
    }

    if l2p != target_l2p {
        return Err(format!(
            "Token-swapping reconciliation failed to reach target layout: got {:?}, expected {:?}",
            l2p, target_l2p
        ));
    }

    Ok(swaps)
}

/// Routes an elementary (1- and 2-qubit) static or dynamic `circuit` onto `target` via SABRE.
///
/// For static circuits, runs an initial connected/clean-patch pass followed by bidirectional
/// reverse-forward refinement passes. For dynamic circuits containing `MeasureBit`, `Reset`,
/// `IfBit`, or `WhileBit`, runs recursive CFG-aware SABRE routing with exact SSA $\phi$-node
/// and loop-invariant token-swapping layout reconciliation.
///
/// @param circuit Lowered IR `Circuit` containing only 1-qubit and 2-qubit gates.
/// @param target Connected `HardwareTarget` with `target.get_num_qubits() >= circuit.get_num_qubits()`.
/// @return `Ok(RoutingPass)` with routed `Circuit` (including `Gate::Swap`), or `Err(String)`.
pub(crate) fn route_circuit_sabre(
    circuit: &Circuit,
    target: &HardwareTarget,
) -> Result<RoutingPass, String> {
    let n_logical = circuit.get_num_qubits();
    let n_physical = target.get_num_qubits();
    if n_logical > n_physical {
        return Err(format!(
            "Circuit requires {} logical qubits, exceeding '{}' capacity of {} physical qubits",
            n_logical,
            target.get_name(),
            n_physical
        ));
    }
    for gate in circuit.get_gates() {
        if gate.get_qubits().len() > 2 {
            return Err(
                "SABRE router requires circuits lowered to 1-qubit and 2-qubit gates first"
                    .to_string(),
            );
        }
    }

    let has_two_qubit = circuit.get_gates().iter().any(|g| g.get_qubits().len() == 2);
    if has_two_qubit && !target.is_connected() {
        return Err(format!(
            "Hardware target '{}' coupling map is disconnected and cannot route arbitrary 2-qubit circuits",
            target.get_name()
        ));
    }

    let seed_layout = build_connected_initial_layout(n_logical, target);

    if circuit.is_dynamic() {
        return route_dynamic_circuit_sabre(circuit, &seed_layout, target);
    }

    let gates = circuit.get_gates();
    let mut best = run_single_sabre_pass(gates, n_logical, &seed_layout, target)?;
    let mut best_cost = evaluate_gate_list_routing_cost(&best.routed_gates, target);

    let should_refine =
        has_two_qubit && (best.swaps_inserted > 0 || target.has_heterogeneous_edge_errors());
    if should_refine {
        let reversed_gates: Vec<Gate> = gates.iter().rev().cloned().collect();
        let mut current_final = best.final_layout.clone();

        for _ in 0..BIDIRECTIONAL_ROUNDS {
            let rev_pass =
                run_single_sabre_pass(&reversed_gates, n_logical, &current_final, target)?;
            let refined_initial = rev_pass.final_layout;
            let fwd_pass = run_single_sabre_pass(gates, n_logical, &refined_initial, target)?;
            let fwd_cost = evaluate_gate_list_routing_cost(&fwd_pass.routed_gates, target);
            current_final = fwd_pass.final_layout.clone();

            let is_better = if target.has_heterogeneous_edge_errors() {
                fwd_cost + 1e-12 < best_cost
                    || ((fwd_cost - best_cost).abs() <= 1e-12
                        && fwd_pass.swaps_inserted < best.swaps_inserted)
            } else {
                fwd_pass.swaps_inserted < best.swaps_inserted
            };
            if is_better {
                best = fwd_pass;
                best_cost = fwd_cost;
                if !target.has_heterogeneous_edge_errors() && best.swaps_inserted == 0 {
                    break;
                }
            }
        }
    }

    let remapped_readouts = remap_readouts(circuit.get_readouts(), &best.final_layout);
    let remapped_ancillas = remap_ancillas(circuit.get_uncomputed_ancillas(), &best.final_layout);
    let routed_circuit = Circuit::from_parts_with_ancillas(
        circuit.get_name().to_string(),
        n_physical,
        best.routed_gates,
        remapped_readouts,
        remapped_ancillas,
    )
    .with_params(circuit.get_params().to_vec());

    Ok(RoutingPass {
        circuit: routed_circuit,
        initial_layout: best.initial_layout,
        final_layout: best.final_layout,
        swaps_inserted: best.swaps_inserted,
        reconciliation_swaps: 0,
    })
}

/// Mutable routing state threaded through recursive CFG-aware dynamic SABRE passes.
#[derive(Debug, Clone)]
struct DynamicRouteState {
    l2p: Vec<usize>,
    p2l: Vec<Option<usize>>,
    swaps_inserted: usize,
    reconciliation_swaps: usize,
}

impl DynamicRouteState {
    /// Initializes a `DynamicRouteState` from an initial logical-to-physical layout.
    ///
    /// @param initial_layout Logical-to-physical mapping of length `n_logical`.
    /// @param n_phys Total physical qubit count.
    /// @return Initialized `DynamicRouteState`.
    fn from_layout(initial_layout: &[usize], n_phys: usize) -> Self {
        let mut p2l = vec![None; n_phys];
        for (logical, &phys) in initial_layout.iter().enumerate() {
            p2l[phys] = Some(logical);
        }
        Self {
            l2p: initial_layout.to_vec(),
            p2l,
            swaps_inserted: 0,
            reconciliation_swaps: 0,
        }
    }

    /// Replaces `self.l2p` with `new_l2p` and synchronizes the inverse `self.p2l` table.
    ///
    /// @param new_l2p Updated logical-to-physical mapping.
    fn set_layout(&mut self, new_l2p: Vec<usize>) {
        self.p2l.fill(None);
        for (logical, &phys) in new_l2p.iter().enumerate() {
            self.p2l[phys] = Some(logical);
        }
        self.l2p = new_l2p;
    }
}

/// Routes a dynamic `circuit` via CFG-aware SABRE, attempting an optional refined seed layout.
///
/// @param circuit Dynamic IR `Circuit` lowered to 1- and 2-qubit gates.
/// @param seed_layout Initial connected/clean-patch layout.
/// @param target Physical `HardwareTarget`.
/// @return `Ok(RoutingPass)` with exact branch/loop layout reconciliation, or `Err(String)`.
fn route_dynamic_circuit_sabre(
    circuit: &Circuit,
    seed_layout: &[usize],
    target: &HardwareTarget,
) -> Result<RoutingPass, String> {
    let n_logical = circuit.get_num_qubits();
    let n_phys = target.get_num_qubits();

    let (mut best_ops, mut best_state) =
        route_ops_sabre(circuit.get_ops(), n_logical, seed_layout, target)?;
    let mut best_initial = seed_layout.to_vec();

    // If SWAPs were needed, test one reverse-pass seed derived from the circuit's 2q interactions.
    let flat_gates = circuit.get_gates();
    if best_state.swaps_inserted > 0 && flat_gates.iter().any(|g| g.get_qubits().len() == 2) {
        let reversed: Vec<Gate> = flat_gates.iter().rev().cloned().collect();
        if let Ok(rev_pass) =
            run_single_sabre_pass(&reversed, n_logical, &best_state.l2p, target)
        {
            let candidate_initial = rev_pass.final_layout;
            if let Ok((cand_ops, cand_state)) =
                route_ops_sabre(circuit.get_ops(), n_logical, &candidate_initial, target)
            {
                let cand_better = if target.has_heterogeneous_edge_errors() {
                    let best_cost = evaluate_ops_routing_cost(&best_ops, target);
                    let cand_cost = evaluate_ops_routing_cost(&cand_ops, target);
                    cand_cost + 1e-12 < best_cost
                        || ((cand_cost - best_cost).abs() <= 1e-12
                            && cand_state.swaps_inserted < best_state.swaps_inserted)
                } else {
                    cand_state.swaps_inserted < best_state.swaps_inserted
                };
                if cand_better {
                    best_ops = cand_ops;
                    best_state = cand_state;
                    best_initial = candidate_initial;
                }
            }
        }
    }

    let remapped_readouts = remap_readouts(circuit.get_readouts(), &best_state.l2p);
    let remapped_ancillas = remap_ancillas(circuit.get_uncomputed_ancillas(), &best_state.l2p);
    let routed_circuit = Circuit::from_ops_with_ancillas(
        circuit.get_name().to_string(),
        n_phys,
        circuit.get_num_cbits(),
        best_ops,
        remapped_readouts,
        remapped_ancillas,
    )
    .with_params(circuit.get_params().to_vec());

    Ok(RoutingPass {
        circuit: routed_circuit,
        initial_layout: best_initial,
        final_layout: best_state.l2p,
        swaps_inserted: best_state.swaps_inserted,
        reconciliation_swaps: best_state.reconciliation_swaps,
    })
}

/// Recursively routes structured `Op` blocks using decay/noise-weighted SABRE plus CFG layout reconciliation.
///
/// - Maximal contiguous `Op::Gate` basic blocks are routed via `run_single_sabre_pass`.
/// - `Op::MeasureBit` and `Op::Reset` are remapped to the current physical qubit `l2p[q]`.
/// - `Op::IfBit` routes `then_ops` and `else_ops` from the identical entry snapshot `(l2p_in, p2l_in)`
///   and appends exact token-swapping reconciliation SWAPs to `routed_else` so both branches exit
///   in identical layout `(l2p_then, p2l_then)` (SSA $\phi$-node join).
/// - `Op::WhileBit` routes `body` from `(l2p_in, p2l_in)` and appends exact token-swapping
///   reconciliation SWAPs restoring `(l2p_in, p2l_in)` at loop back-edge (loop invariant).
///
/// @param ops Slice of structured IR `Op` instructions.
/// @param n_logical Number of logical qubits.
/// @param initial_layout Entry logical-to-physical mapping.
/// @param target Physical `HardwareTarget`.
/// @return `Ok((routed_ops, exit_state))` or `Err(String)`.
fn route_ops_sabre(
    ops: &[Op],
    n_logical: usize,
    initial_layout: &[usize],
    target: &HardwareTarget,
) -> Result<(Vec<Op>, DynamicRouteState), String> {
    let mut state = DynamicRouteState::from_layout(initial_layout, target.get_num_qubits());
    let mut out = Vec::with_capacity(ops.len());
    let mut gate_block: Vec<Gate> = Vec::new();

    for op in ops {
        match op {
            Op::Gate(gate) => gate_block.push(gate.clone()),
            Op::MeasureBit { qubit, target: cbit } => {
                flush_sabre_gate_block(&mut gate_block, n_logical, &mut state, target, &mut out)?;
                out.push(Op::MeasureBit {
                    qubit: QubitId::new(state.l2p[qubit.get_index()]),
                    target: *cbit,
                });
            }
            Op::Reset(qubit) => {
                flush_sabre_gate_block(&mut gate_block, n_logical, &mut state, target, &mut out)?;
                out.push(Op::Reset(QubitId::new(state.l2p[qubit.get_index()])));
            }
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => {
                flush_sabre_gate_block(&mut gate_block, n_logical, &mut state, target, &mut out)?;
                let l2p_in = state.l2p.clone();

                let (routed_then, then_state) =
                    route_ops_sabre(then_ops, n_logical, &l2p_in, target)?;
                let (mut routed_else, else_state) =
                    route_ops_sabre(else_ops, n_logical, &l2p_in, target)?;

                // SSA phi-node layout reconciliation: reconcile else-branch exit into then-branch exit.
                let reconcile_swaps =
                    route_permutation_on_graph(&else_state.l2p, &then_state.l2p, target)?;
                let num_reconcile = reconcile_swaps.len();
                for (p1, p2) in reconcile_swaps {
                    routed_else.push(Op::Gate(Gate::Swap(QubitId::new(p1), QubitId::new(p2))));
                }

                state.swaps_inserted +=
                    then_state.swaps_inserted + else_state.swaps_inserted + num_reconcile;
                state.reconciliation_swaps += then_state.reconciliation_swaps
                    + else_state.reconciliation_swaps
                    + num_reconcile;
                state.l2p = then_state.l2p;
                state.p2l = then_state.p2l;

                out.push(Op::IfBit {
                    condition: condition.clone(),
                    then_ops: routed_then,
                    else_ops: routed_else,
                });
            }
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => {
                flush_sabre_gate_block(&mut gate_block, n_logical, &mut state, target, &mut out)?;
                let l2p_in = state.l2p.clone();
                let p2l_in = state.p2l.clone();

                let (mut routed_body, body_state) =
                    route_ops_sabre(body, n_logical, &l2p_in, target)?;

                // Loop-invariant layout reconciliation: restore entry layout before next iteration.
                let reconcile_swaps =
                    route_permutation_on_graph(&body_state.l2p, &l2p_in, target)?;
                let num_reconcile = reconcile_swaps.len();
                for (p1, p2) in reconcile_swaps {
                    routed_body.push(Op::Gate(Gate::Swap(QubitId::new(p1), QubitId::new(p2))));
                }

                state.swaps_inserted += body_state.swaps_inserted + num_reconcile;
                state.reconciliation_swaps += body_state.reconciliation_swaps + num_reconcile;
                state.l2p = l2p_in;
                state.p2l = p2l_in;

                out.push(Op::WhileBit {
                    condition: condition.clone(),
                    max_iterations: *max_iterations,
                    body: routed_body,
                });
            }
        }
    }

    flush_sabre_gate_block(&mut gate_block, n_logical, &mut state, target, &mut out)?;
    Ok((out, state))
}

/// Flushes an accumulated basic block of contiguous `Gate`s through SABRE, updating `state`.
///
/// @param gate_block Mutable contiguous gate buffer (cleared on return).
/// @param n_logical Logical qubit count.
/// @param state Mutable `DynamicRouteState` updated with new layout and SWAP counts.
/// @param target Physical `HardwareTarget`.
/// @param out Destination `Vec<Op>`.
/// @return `Ok(())` or `Err(String)`.
fn flush_sabre_gate_block(
    gate_block: &mut Vec<Gate>,
    n_logical: usize,
    state: &mut DynamicRouteState,
    target: &HardwareTarget,
    out: &mut Vec<Op>,
) -> Result<(), String> {
    if gate_block.is_empty() {
        return Ok(());
    }
    let pass = run_single_sabre_pass(gate_block, n_logical, &state.l2p, target)?;
    out.extend(pass.routed_gates.into_iter().map(Op::Gate));
    state.swaps_inserted += pass.swaps_inserted;
    state.set_layout(pass.final_layout);
    gate_block.clear();
    Ok(())
}

/// Verifies that a transpiled physical circuit is semantically equivalent to its logical source.
///
/// - For purely static unitary circuits, runs exact `Statevector` simulation (compacting untouched
///   idle physical qubits for speed), permutes through `final_layout`, and checks overlap
///   $|\langle \psi_{\text{logical}} | \Pi^\dagger \psi_{\text{physical}} \rangle|^2 = 1$.
/// - For dynamic circuits containing mid-circuit measurement, reset, or runtime classical feedback,
///   runs exact quantum-instrument density-matrix simulation (`DensityState::simulate_ensemble`),
///   traces out unused physical ancilla qubits while permuting physical logical-qubit indices back
///   through `final_layout` into the logical qubit ordering, and verifies exact per-branch Frobenius
///   match plus marginal Uhlmann–Jozsa fidelity $F(\rho_{\text{logical}}, \rho_{\text{physical}}^{\text{red}}) \ge 1 - \text{tol}$.
///
/// @param logical Original logical IR `Circuit` (static or dynamic).
/// @param transpiled Routed/translated physical `Circuit`.
/// @param final_layout Logical-to-physical permutation $\pi$ (`final_layout[logical] = physical`).
/// @param tolerance Maximum allowed infidelity $|1 - F|$ (e.g., `1e-8`).
/// @return `Ok(fidelity)` if equivalent within `tolerance`, or `Err(String)` if states diverge.
pub fn verify_transpiled_equivalence(
    logical: &Circuit,
    transpiled: &Circuit,
    final_layout: &[usize],
    tolerance: f64,
) -> Result<f64, String> {
    let n_logical = logical.get_num_qubits();
    if final_layout.len() != n_logical {
        return Err(format!(
            "final_layout length {} does not match logical qubit count {}",
            final_layout.len(),
            n_logical
        ));
    }
    let n_phys = transpiled.get_num_qubits();
    let mut seen_phys = BTreeSet::new();
    for &p in final_layout {
        if p >= n_phys {
            return Err(format!(
                "final_layout physical qubit {} out of bounds for {}-qubit transpiled circuit",
                p, n_phys
            ));
        }
        if !seen_phys.insert(p) {
            return Err(format!(
                "Duplicate physical qubit {} in final_layout permutation",
                p
            ));
        }
    }

    // Collect every physical qubit either in final_layout or touched by any Op.
    // Untouched idle qubits remain strictly in |0>, so compacting preserves exact semantics.
    let mut active_set = seen_phys;
    collect_touched_qubits_in_ops(transpiled.get_ops(), &mut active_set);
    let active_phys: Vec<usize> = active_set.into_iter().collect();
    let mut phys_to_compact = vec![usize::MAX; n_phys];
    for (compact_idx, &p) in active_phys.iter().enumerate() {
        phys_to_compact[p] = compact_idx;
    }

    let compact_layout: Vec<usize> = final_layout.iter().map(|&p| phys_to_compact[p]).collect();

    if logical.is_dynamic() || transpiled.is_dynamic() {
        let compact_ops = remap_ops_with_slice(transpiled.get_ops(), &phys_to_compact);
        let compact_circuit = Circuit::from_ops(
            format!("{}_compact_verify", transpiled.get_name()),
            active_phys.len(),
            transpiled.get_num_cbits(),
            compact_ops,
            Vec::new(),
        );
        return verify_dynamic_transpiled_equivalence(
            logical,
            &compact_circuit,
            &compact_layout,
            tolerance,
        );
    }

    let compact_gates: Vec<Gate> = transpiled
        .get_gates()
        .iter()
        .map(|g| remap_gate_with_slice(g, &phys_to_compact))
        .collect();
    let compact_circuit = Circuit::from_parts(
        format!("{}_compact_verify", transpiled.get_name()),
        active_phys.len(),
        compact_gates,
        Vec::new(),
    );

    let psi_logical = Statevector::simulate(logical)?;
    let psi_physical = Statevector::simulate(&compact_circuit)?;

    let logical_amps = psi_logical.get_amplitudes();
    let physical_amps = psi_physical.get_amplitudes();

    let mut inner = Complex::ZERO;
    for (logical_idx, &amp_l) in logical_amps.iter().enumerate() {
        let mut phys_idx = 0usize;
        for (l_bit, &c_bit) in compact_layout.iter().enumerate() {
            if ((logical_idx >> l_bit) & 1) != 0 {
                phys_idx |= 1usize << c_bit;
            }
        }
        inner += amp_l.conj() * physical_amps[phys_idx];
    }

    let fidelity = inner.norm_sq();
    if (1.0 - fidelity).abs() <= tolerance {
        Ok(fidelity)
    } else {
        Err(format!(
            "Transpiled equivalence failed: permutation-adjusted fidelity = {:.12} (tolerance = {:e})",
            fidelity, tolerance
        ))
    }
}

/// Verifies dynamic quantum-instrument equivalence between `logical` and `compact_transpiled`.
///
/// Traces out any spectator physical ancilla qubits in `compact_transpiled`, permutes surviving
/// logical qubits back through `compact_layout` into logical little-endian order, checks every
/// reachable classical-outcome branch $\tilde{\rho}_c$, and returns the exact marginal fidelity.
///
/// @param logical Original logical dynamic `Circuit`.
/// @param compact_transpiled Compacted physical dynamic `Circuit`.
/// @param compact_layout Mapping `compact_layout[logical_q] = compact_phys_q`.
/// @param tolerance Maximum allowed infidelity $|1 - F|$.
/// @return `Ok(fidelity)` if equivalent, or `Err(String)` describing divergence.
fn verify_dynamic_transpiled_equivalence(
    logical: &Circuit,
    compact_transpiled: &Circuit,
    compact_layout: &[usize],
    tolerance: f64,
) -> Result<f64, String> {
    let ens_logical = DensityState::simulate_ensemble(logical)?;
    let ens_physical = DensityState::simulate_ensemble(compact_transpiled)?;

    let l_dim = 1usize << logical.get_num_qubits();
    let zero_mat = Matrix::zeros(l_dim, l_dim);
    let mut rho_logical_total = Matrix::zeros(l_dim, l_dim);
    let mut rho_physical_total = Matrix::zeros(l_dim, l_dim);

    let all_keys: BTreeSet<&Vec<u8>> = ens_logical.keys().chain(ens_physical.keys()).collect();
    let mut max_branch_frob = 0.0f64;

    for key in all_keys {
        let mat_l = match ens_logical.get(key) {
            Some(state) => density_state_to_matrix(state),
            None => zero_mat.clone(),
        };
        let mat_p = match ens_physical.get(key) {
            Some(state) => trace_and_permute_to_logical(state, compact_layout),
            None => zero_mat.clone(),
        };

        let branch_frob = matrix_frobenius_distance(&mat_l, &mat_p);
        if branch_frob > max_branch_frob {
            max_branch_frob = branch_frob;
        }
        rho_logical_total = rho_logical_total.add(&mat_l)?;
        rho_physical_total = rho_physical_total.add(&mat_p)?;
    }

    let marginal_frob = matrix_frobenius_distance(&rho_logical_total, &rho_physical_total);
    let frob_tol = tolerance.sqrt().max(tolerance);

    let fidelity = if l_dim <= 64 {
        let dm_l = DensityMatrix::new(rho_logical_total)?;
        let dm_p = DensityMatrix::new(rho_physical_total)?;
        dm_l.fidelity(&dm_p)?.clamp(0.0, 1.0)
    } else {
        (1.0 - marginal_frob).clamp(0.0, 1.0)
    };

    if max_branch_frob <= frob_tol && (1.0 - fidelity).abs() <= tolerance {
        Ok(fidelity)
    } else {
        Err(format!(
            "Dynamic transpiled equivalence failed: fidelity = {:.12}, max_branch_frob = {:.6e}, marginal_frob = {:.6e} (tolerance = {:e})",
            fidelity, max_branch_frob, marginal_frob, tolerance
        ))
    }
}

/// Converts a `DensityState` directly into a `Matrix` in native little-endian qubit basis order.
///
/// @param state Input `DensityState`.
/// @return Equivalent `dim x dim` `Matrix`.
fn density_state_to_matrix(state: &DensityState) -> Matrix {
    let dim = state.get_dim();
    let mut mat = Matrix::zeros(dim, dim);
    for r in 0..dim {
        for c in 0..dim {
            mat.set(r, c, state.get_entry(r, c));
        }
    }
    mat
}

/// Traces out all physical qubits not in `compact_layout` and permutes surviving qubits into
/// little-endian logical order (`logical_bit k <-> compact_layout[k]`).
///
/// @param rho_phys Compact physical `DensityState`.
/// @param compact_layout Mapping `compact_layout[logical_idx] = compact_phys_idx`.
/// @return Reduced $2^{|\text{compact\_layout}|} \times 2^{|\text{compact\_layout}|}$ `Matrix`.
fn trace_and_permute_to_logical(rho_phys: &DensityState, compact_layout: &[usize]) -> Matrix {
    let n_logical = compact_layout.len();
    let l_dim = 1usize << n_logical;
    let phys_dim = rho_phys.get_dim();
    let mut logical_mask = 0usize;
    for &p in compact_layout {
        logical_mask |= 1usize << p;
    }

    let mut reduced = Matrix::zeros(l_dim, l_dim);
    for base in 0..phys_dim {
        if (base & logical_mask) != 0 {
            continue;
        }
        for lr in 0..l_dim {
            let pr = scatter_little_endian_bits(base, compact_layout, lr);
            for lc in 0..l_dim {
                let pc = scatter_little_endian_bits(base, compact_layout, lc);
                let prev = reduced.get(lr, lc);
                reduced.set(lr, lc, prev + rho_phys.get_entry(pr, pc));
            }
        }
    }
    reduced
}

/// Scatters bit `k` of `logical_idx` onto bit position `layout[k]` over spectator pattern `base`.
///
/// @param base Spectator basis bits (zeros on all positions in `layout`).
/// @param layout Slice of physical bit positions indexed by logical bit `k`.
/// @param logical_idx Logical basis index.
/// @return Composite physical basis index.
#[inline]
fn scatter_little_endian_bits(base: usize, layout: &[usize], logical_idx: usize) -> usize {
    let mut full = base;
    for (l_bit, &p_bit) in layout.iter().enumerate() {
        if ((logical_idx >> l_bit) & 1) != 0 {
            full |= 1usize << p_bit;
        }
    }
    full
}

/// Computes Frobenius distance $\|A - B\|_F$ between two equal-dimension `Matrix` values.
///
/// @param lhs First `Matrix`.
/// @param rhs Second `Matrix`.
/// @return Non-negative Frobenius norm of `lhs - rhs`.
fn matrix_frobenius_distance(lhs: &Matrix, rhs: &Matrix) -> f64 {
    lhs.get_entries()
        .iter()
        .zip(rhs.get_entries().iter())
        .map(|(&a, &b)| (a - b).norm_sq())
        .sum::<f64>()
        .sqrt()
}

/// Raw result of one directional SABRE pass prior to wrapping in a `Circuit`.
struct SinglePassResult {
    routed_gates: Vec<Gate>,
    initial_layout: Vec<usize>,
    final_layout: Vec<usize>,
    swaps_inserted: usize,
}

/// Executes one directional SABRE routing pass starting from `initial_layout`.
///
/// Automatically uses noise-weighted log-infidelity costs when `target.has_heterogeneous_edge_errors()`
/// is active, avoiding severely degraded links whenever a lower-infidelity routing path exists.
///
/// @param gates Logical gate slice (1-qubit and 2-qubit gates only).
/// @param n_logical Number of logical qubits.
/// @param initial_layout Starting logical-to-physical permutation.
/// @param target Physical `HardwareTarget`.
/// @return `Ok(SinglePassResult)` or `Err(String)`.
fn run_single_sabre_pass(
    gates: &[Gate],
    n_logical: usize,
    initial_layout: &[usize],
    target: &HardwareTarget,
) -> Result<SinglePassResult, String> {
    let n_phys = target.get_num_qubits();
    let num_gates = gates.len();

    let mut l2p = initial_layout.to_vec();
    let mut p2l: Vec<Option<usize>> = vec![None; n_phys];
    for (logical, &phys) in l2p.iter().enumerate() {
        p2l[phys] = Some(logical);
    }

    // Build lightweight per-gate DAG dependencies over logical qubits.
    let mut last_on_qubit: Vec<Option<usize>> = vec![None; n_logical];
    let mut pred_remaining = vec![0usize; num_gates];
    let mut successors: Vec<Vec<usize>> = vec![Vec::new(); num_gates];
    for (idx, gate) in gates.iter().enumerate() {
        for q in gate.get_qubits() {
            let lq = q.get_index();
            if let Some(prev) = last_on_qubit[lq] {
                if !successors[prev].contains(&idx) {
                    successors[prev].push(idx);
                    pred_remaining[idx] += 1;
                }
            }
            last_on_qubit[lq] = Some(idx);
        }
    }

    let mut front_layer: Vec<usize> = (0..num_gates)
        .filter(|&idx| pred_remaining[idx] == 0)
        .collect();
    let mut executed = vec![false; num_gates];
    let mut decay = vec![1.0f64; n_phys];
    let mut routed_gates = Vec::with_capacity(num_gates);
    let mut swaps_inserted = 0usize;
    let mut stalled_swaps = 0usize;

    loop {
        // 1. Greedily execute every ready 1-qubit gate and every clean adjacent ready 2-qubit gate.
        let mut made_progress = true;
        while made_progress {
            made_progress = false;
            let mut next_front = Vec::with_capacity(front_layer.len());
            let mut newly_ready = Vec::new();

            for &gate_idx in &front_layer {
                let gate = &gates[gate_idx];
                let qubits = gate.get_qubits();
                let is_executable = match qubits.len() {
                    0 | 1 => true,
                    2 => edge_is_preferred_for_execution(
                        l2p[qubits[0].get_index()],
                        l2p[qubits[1].get_index()],
                        target,
                    ),
                    _ => false,
                };
                if is_executable {
                    routed_gates.push(remap_gate_with_slice(gate, &l2p));
                    executed[gate_idx] = true;
                    made_progress = true;
                    stalled_swaps = 0;
                    for &succ in &successors[gate_idx] {
                        pred_remaining[succ] -= 1;
                        if pred_remaining[succ] == 0 {
                            newly_ready.push(succ);
                        }
                    }
                } else {
                    next_front.push(gate_idx);
                }
            }

            next_front.extend(newly_ready);
            front_layer = next_front;
        }

        if front_layer.is_empty() {
            break;
        }

        // 2. Choose best SWAP edge along the coupling map.
        let swap_edge = if stalled_swaps >= 2 * n_phys {
            // Livelock escape: step the closest non-executable front-layer pair 1 hop nearer.
            choose_shortest_path_escape_swap(&front_layer, gates, &l2p, target)?
        } else {
            let extended = collect_extended_lookahead(&front_layer, &successors, gates, &executed);
            choose_sabre_swap(&front_layer, &extended, gates, &l2p, &p2l, &decay, target)?
        };

        let (p1, p2) = swap_edge;
        routed_gates.push(Gate::Swap(QubitId::new(p1), QubitId::new(p2)));
        swaps_inserted += 1;
        stalled_swaps += 1;

        // Update bidirectional permutation tables.
        let l1 = p2l[p1];
        let l2 = p2l[p2];
        p2l.swap(p1, p2);
        if let Some(logical) = l1 {
            l2p[logical] = p2;
        }
        if let Some(logical) = l2 {
            l2p[logical] = p1;
        }

        // Update decay weights (periodically reset to prevent stale bias).
        if swaps_inserted % DECAY_RESET_INTERVAL == 0 {
            decay.fill(1.0);
        } else {
            decay[p1] += DECAY_DELTA;
            decay[p2] += DECAY_DELTA;
        }
    }

    Ok(SinglePassResult {
        routed_gates,
        initial_layout: initial_layout.to_vec(),
        final_layout: l2p,
        swaps_inserted,
    })
}

/// Returns `true` when physical qubits `(p1, p2)` share a coupling edge that should be used directly.
///
/// Under uniform link errors, every coupling edge is acceptable. Under heterogeneous calibrations,
/// a direct edge whose log-infidelity exceeds $3 \times \text{noise\_distance}(p_1, p_2)$ is
/// intentionally bypassed so SABRE routes the interaction through cleaner multi-hop links instead.
///
/// @param p1 First physical qubit index.
/// @param p2 Second physical qubit index.
/// @param target Physical `HardwareTarget`.
/// @return `true` if a 2-qubit gate should execute directly across `(p1, p2)`.
fn edge_is_preferred_for_execution(p1: usize, p2: usize, target: &HardwareTarget) -> bool {
    if !target.has_edge(p1, p2) {
        return false;
    }
    if !target.has_heterogeneous_edge_errors() {
        return true;
    }
    let direct_w = target.get_edge_noise_weight(p1, p2);
    let min_noise_dist = target.noise_distance(p1, p2);
    direct_w <= 3.0 * min_noise_dist + 1e-12
}

/// Evaluates total additive 2-qubit log-infidelity for a routed gate sequence (SWAP counts as 3x).
///
/// @param gates Routed physical gate slice.
/// @param target Physical `HardwareTarget`.
/// @return Sum of additive log-infidelity weights across all 2-qubit gates.
fn evaluate_gate_list_routing_cost(gates: &[Gate], target: &HardwareTarget) -> f64 {
    let mut total = 0.0f64;
    for gate in gates {
        match gate {
            Gate::Swap(a, b) => {
                total += 3.0 * target.get_edge_noise_weight(a.get_index(), b.get_index());
            }
            Gate::Cx { control, target: t }
            | Gate::Cz { control, target: t }
            | Gate::CPhase {
                control, target: t, ..
            }
            | Gate::CPhaseParam {
                control, target: t, ..
            } => {
                total += target.get_edge_noise_weight(control.get_index(), t.get_index());
            }
            _ => {}
        }
    }
    total
}

/// Recursively evaluates total additive 2-qubit log-infidelity for routed structured `Op`s.
///
/// @param ops Routed physical `Op` slice.
/// @param target Physical `HardwareTarget`.
/// @return Worst-case additive log-infidelity weight.
fn evaluate_ops_routing_cost(ops: &[Op], target: &HardwareTarget) -> f64 {
    let mut total = 0.0f64;
    for op in ops {
        match op {
            Op::Gate(gate) => total += evaluate_gate_list_routing_cost(std::slice::from_ref(gate), target),
            Op::MeasureBit { .. } | Op::Reset(_) => {}
            Op::IfBit {
                then_ops, else_ops, ..
            } => {
                total += evaluate_ops_routing_cost(then_ops, target)
                    .max(evaluate_ops_routing_cost(else_ops, target));
            }
            Op::WhileBit { body, .. } => {
                total += evaluate_ops_routing_cost(body, target);
            }
        }
    }
    total
}

/// Builds a connected initial logical-to-physical mapping via BFS (or clean-edge Prim expansion).
///
/// When heterogeneous edge error calibrations are configured, seeds from the cleanest physical
/// vertex and expands along lowest-error coupling links to avoid degraded links from the start.
///
/// @param n_logical Number of logical qubits to place.
/// @param target Physical `HardwareTarget`.
/// @return Vector of length `n_logical` with distinct physical qubit indices.
fn build_connected_initial_layout(n_logical: usize, target: &HardwareTarget) -> Vec<usize> {
    let graph = target.get_coupling_map();
    let n_phys = graph.get_num_vertices();
    if n_logical == 0 || n_phys == 0 {
        return Vec::new();
    }

    if target.has_heterogeneous_edge_errors() {
        return build_noise_aware_initial_layout(n_logical, target);
    }

    // Start BFS from the highest-degree hub (tie-break by lowest index).
    let start_hub = (0..n_phys)
        .max_by(|&a, &b| graph.get_degree(a).cmp(&graph.get_degree(b)).then(b.cmp(&a)))
        .unwrap_or(0);

    let mut visited = vec![false; n_phys];
    let mut order = Vec::with_capacity(n_logical);
    let mut queue = VecDeque::new();

    for seed in std::iter::once(start_hub).chain(0..n_phys) {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        queue.push_back(seed);
        while let Some(u) = queue.pop_front() {
            order.push(u);
            if order.len() == n_logical {
                return order;
            }
            for &v in graph.get_neighbors(u) {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
    }
    order
}

/// Builds a connected initial layout prioritizing the lowest-noise physical subgraph via Prim expansion.
///
/// @param n_logical Number of logical qubits to place.
/// @param target Physical `HardwareTarget` with heterogeneous edge error calibrations.
/// @return Vector of length `n_logical` containing distinct physical qubit indices.
fn build_noise_aware_initial_layout(n_logical: usize, target: &HardwareTarget) -> Vec<usize> {
    let graph = target.get_coupling_map();
    let n_phys = graph.get_num_vertices();

    // Pick vertex with lowest mean incident edge log-infidelity (preferring non-isolated vertices).
    let start = (0..n_phys)
        .min_by(|&a, &b| {
            let avg_a = mean_incident_noise_weight(a, target);
            let avg_b = mean_incident_noise_weight(b, target);
            avg_a
                .total_cmp(&avg_b)
                .then_with(|| graph.get_degree(b).cmp(&graph.get_degree(a)))
                .then_with(|| a.cmp(&b))
        })
        .unwrap_or(0);

    let mut visited = vec![false; n_phys];
    let mut order = Vec::with_capacity(n_logical);
    let mut heap: BinaryHeap<MinWeightedItem> = BinaryHeap::new();

    for seed in std::iter::once(start).chain(0..n_phys) {
        if visited[seed] {
            continue;
        }
        heap.push(MinWeightedItem {
            cost: 0.0,
            vertex: seed,
        });
        while let Some(MinWeightedItem { vertex: u, .. }) = heap.pop() {
            if visited[u] {
                continue;
            }
            visited[u] = true;
            order.push(u);
            if order.len() == n_logical {
                return order;
            }
            for &v in graph.get_neighbors(u) {
                if !visited[v] {
                    heap.push(MinWeightedItem {
                        cost: target.get_edge_noise_weight(u, v),
                        vertex: v,
                    });
                }
            }
        }
    }
    order
}

/// Computes the mean log-infidelity weight over edges incident to `vertex`.
///
/// @param vertex Physical qubit vertex index.
/// @param target Physical `HardwareTarget`.
/// @return Mean incident weight (`f64::INFINITY` if isolated).
fn mean_incident_noise_weight(vertex: usize, target: &HardwareTarget) -> f64 {
    let neighbors = target.get_coupling_map().get_neighbors(vertex);
    if neighbors.is_empty() {
        return f64::INFINITY;
    }
    let sum: f64 = neighbors
        .iter()
        .map(|&nbr| target.get_edge_noise_weight(vertex, nbr))
        .sum();
    sum / (neighbors.len() as f64)
}

/// Collects up to `EXTENDED_SET_LIMIT` upcoming 2-qubit gates reachable from `front_layer`.
///
/// @param front_layer Indices of currently blocked 2-qubit gates.
/// @param successors DAG adjacency list.
/// @param gates Full gate slice.
/// @param executed Boolean slice marking completed gates.
/// @return Vector of extended-layer 2-qubit gate indices.
fn collect_extended_lookahead(
    front_layer: &[usize],
    successors: &[Vec<usize>],
    gates: &[Gate],
    executed: &[bool],
) -> Vec<usize> {
    let mut seen = BTreeSet::new();
    let mut queue = VecDeque::new();
    for &idx in front_layer {
        seen.insert(idx);
        for &succ in &successors[idx] {
            if !executed[succ] && seen.insert(succ) {
                queue.push_back(succ);
            }
        }
    }

    let mut extended = Vec::with_capacity(EXTENDED_SET_LIMIT);
    while let Some(idx) = queue.pop_front() {
        if gates[idx].get_qubits().len() == 2 {
            extended.push(idx);
            if extended.len() >= EXTENDED_SET_LIMIT {
                break;
            }
        }
        for &succ in &successors[idx] {
            if !executed[succ] && seen.insert(succ) {
                queue.push_back(succ);
            }
        }
    }
    extended
}

/// Evaluates all coupling edges incident to front-layer qubits and selects the lowest-cost SABRE SWAP.
///
/// Uses hop distance when edge errors are uniform, and additive log-infidelity `noise_distance`
/// plus candidate SWAP edge noise penalty when heterogeneous link calibrations are present.
///
/// @param front_layer Active non-executable 2-qubit gate indices.
/// @param extended Lookahead 2-qubit gate indices.
/// @param gates Full gate slice.
/// @param l2p Current logical-to-physical map.
/// @param p2l Current physical-to-logical map.
/// @param decay Per-physical-qubit decay weights.
/// @param target Physical `HardwareTarget`.
/// @return Best physical edge `(p1, p2)` to SWAP.
fn choose_sabre_swap(
    front_layer: &[usize],
    extended: &[usize],
    gates: &[Gate],
    l2p: &[usize],
    p2l: &[Option<usize>],
    decay: &[f64],
    target: &HardwareTarget,
) -> Result<(usize, usize), String> {
    let graph = target.get_coupling_map();
    let use_noise = target.has_heterogeneous_edge_errors();
    let mut candidates = BTreeSet::new();
    for &gate_idx in front_layer {
        for q in gates[gate_idx].get_qubits() {
            let p1 = l2p[q.get_index()];
            for &p2 in graph.get_neighbors(p1) {
                let edge = if p1 < p2 { (p1, p2) } else { (p2, p1) };
                candidates.insert(edge);
            }
        }
    }

    let mut best_edge = None;
    let mut best_score = f64::INFINITY;
    let mut scratch_l2p = l2p.to_vec();

    for (p1, p2) in candidates {
        // Temporarily swap p1 <-> p2 in scratch_l2p.
        let l1 = p2l[p1];
        let l2 = p2l[p2];
        if let Some(logical) = l1 {
            scratch_l2p[logical] = p2;
        }
        if let Some(logical) = l2 {
            scratch_l2p[logical] = p1;
        }

        let score = if use_noise {
            let front_sum: f64 = front_layer
                .iter()
                .map(|&idx| {
                    let qs = gates[idx].get_qubits();
                    let a = scratch_l2p[qs[0].get_index()];
                    let b = scratch_l2p[qs[1].get_index()];
                    pair_noise_heuristic(a, b, target)
                })
                .sum();
            let front_avg = front_sum / (front_layer.len() as f64);

            let ext_term = if extended.is_empty() {
                0.0
            } else {
                let ext_sum: f64 = extended
                    .iter()
                    .map(|&idx| {
                        let qs = gates[idx].get_qubits();
                        let a = scratch_l2p[qs[0].get_index()];
                        let b = scratch_l2p[qs[1].get_index()];
                        pair_noise_heuristic(a, b, target)
                    })
                    .sum();
                EXTENDED_SET_WEIGHT * ext_sum / (extended.len() as f64)
            };

            let swap_noise = SWAP_NOISE_PENALTY_WEIGHT * target.get_edge_noise_weight(p1, p2);
            decay[p1].max(decay[p2]) * (front_avg + ext_term + swap_noise)
        } else {
            let front_sum: usize = front_layer
                .iter()
                .map(|&idx| {
                    let qs = gates[idx].get_qubits();
                    target.distance(scratch_l2p[qs[0].get_index()], scratch_l2p[qs[1].get_index()])
                })
                .sum();
            let front_avg = (front_sum as f64) / (front_layer.len() as f64);

            let ext_term = if extended.is_empty() {
                0.0
            } else {
                let ext_sum: usize = extended
                    .iter()
                    .map(|&idx| {
                        let qs = gates[idx].get_qubits();
                        target.distance(
                            scratch_l2p[qs[0].get_index()],
                            scratch_l2p[qs[1].get_index()],
                        )
                    })
                    .sum();
                EXTENDED_SET_WEIGHT * (ext_sum as f64) / (extended.len() as f64)
            };

            decay[p1].max(decay[p2]) * (front_avg + ext_term)
        };

        if score < best_score - 1e-12 {
            best_score = score;
            best_edge = Some((p1, p2));
        }

        // Restore scratch_l2p in O(1).
        if let Some(logical) = l1 {
            scratch_l2p[logical] = p1;
        }
        if let Some(logical) = l2 {
            scratch_l2p[logical] = p2;
        }
    }

    best_edge.ok_or_else(|| {
        "SABRE routing failed: no candidate SWAP edges adjacent to front layer".to_string()
    })
}

/// Evaluates the noise-weighted routing distance between physical qubits `a` and `b`.
///
/// @param a First physical qubit index.
/// @param b Second physical qubit index.
/// @param target Physical `HardwareTarget`.
/// @return Non-negative heuristic cost (0 when immediately executable on a clean link).
fn pair_noise_heuristic(a: usize, b: usize, target: &HardwareTarget) -> f64 {
    if edge_is_preferred_for_execution(a, b, target) {
        return target.get_edge_noise_weight(a, b);
    }
    target.noise_distance(a, b) + NOISE_HOP_TIEBREAKER * (target.distance(a, b) as f64)
}

/// Deterministic livelock escape: advances the closest blocked front-layer pair 1 hop along a shortest path.
///
/// Respects noise-weighted shortest paths when heterogeneous edge calibrations are configured.
///
/// @param front_layer Active non-executable 2-qubit gate indices.
/// @param gates Full gate slice.
/// @param l2p Current logical-to-physical map.
/// @param target Physical `HardwareTarget`.
/// @return Physical coupling edge `(p1, p2)` strictly advancing toward execution.
fn choose_shortest_path_escape_swap(
    front_layer: &[usize],
    gates: &[Gate],
    l2p: &[usize],
    target: &HardwareTarget,
) -> Result<(usize, usize), String> {
    if target.has_heterogeneous_edge_errors() {
        let mut closest: Option<(f64, usize, usize)> = None;
        for &idx in front_layer {
            let qs = gates[idx].get_qubits();
            let pu = l2p[qs[0].get_index()];
            let pv = l2p[qs[1].get_index()];
            let d = target.noise_distance(pu, pv);
            if closest.is_none_or(|(best_d, _, _)| d < best_d) {
                closest = Some((d, pu, pv));
            }
        }
        let (_, pu, pv) =
            closest.ok_or_else(|| "Empty front layer in escape swap".to_string())?;
        let mut best_nbr: Option<(f64, usize)> = None;
        for &nbr in target.get_coupling_map().get_neighbors(pu) {
            if nbr == pv {
                continue;
            }
            let step_cost =
                target.get_edge_noise_weight(pu, nbr) + target.noise_distance(nbr, pv);
            if best_nbr.is_none_or(|(best_c, _)| step_cost + 1e-12 < best_c) {
                best_nbr = Some((step_cost, nbr));
            }
        }
        if let Some((_, nbr)) = best_nbr {
            return Ok(if pu < nbr { (pu, nbr) } else { (nbr, pu) });
        }
    }

    let mut closest: Option<(usize, usize, usize)> = None;
    for &idx in front_layer {
        let qs = gates[idx].get_qubits();
        let pu = l2p[qs[0].get_index()];
        let pv = l2p[qs[1].get_index()];
        let d = target.distance(pu, pv);
        if closest.is_none_or(|(best_d, _, _)| d < best_d) {
            closest = Some((d, pu, pv));
        }
    }
    let (dist, pu, pv) = closest.ok_or_else(|| "Empty front layer in escape swap".to_string())?;
    if dist == usize::MAX || dist <= 1 {
        return Err(format!(
            "Cannot route disconnected physical qubits {} and {}",
            pu, pv
        ));
    }
    for &nbr in target.get_coupling_map().get_neighbors(pu) {
        if target.distance(nbr, pv) == dist - 1 {
            return Ok(if pu < nbr { (pu, nbr) } else { (nbr, pu) });
        }
    }
    Err(format!(
        "No shortest-path step found between physical qubits {} and {}",
        pu, pv
    ))
}

/// Priority-queue entry for min-heap Dijkstra/Prim traversals inside `route.rs`.
#[derive(Debug, Clone, Copy)]
struct MinWeightedItem {
    cost: f64,
    vertex: usize,
}

impl PartialEq for MinWeightedItem {
    /// Equality by vertex index and bit-identical cost.
    ///
    /// @param other Right-hand item.
    /// @return `true` when identical.
    fn eq(&self, other: &Self) -> bool {
        self.vertex == other.vertex && self.cost.to_bits() == other.cost.to_bits()
    }
}

impl Eq for MinWeightedItem {}

impl Ord for MinWeightedItem {
    /// Reversed ordering so `BinaryHeap` acts as a min-heap.
    ///
    /// @param other Right-hand item.
    /// @return Reversed `Ordering`.
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .cost
            .total_cmp(&self.cost)
            .then_with(|| other.vertex.cmp(&self.vertex))
    }
}

impl PartialOrd for MinWeightedItem {
    /// Delegates to total `Ord::cmp`.
    ///
    /// @param other Right-hand item.
    /// @return `Some(Ordering)`.
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

/// Computes connected component IDs and leaf-to-root spanning-tree peeling orders for `target`.
///
/// Removing vertices strictly in the returned peel order is guaranteed to keep the remaining
/// unpeeled subgraph of each component connected at every step.
///
/// @param target Physical `HardwareTarget`.
/// @return `(component_id_per_vertex, Vec<peel_order_for_component>)`.
fn build_component_peel_orders(target: &HardwareTarget) -> (Vec<usize>, Vec<Vec<usize>>) {
    let graph = target.get_coupling_map();
    let n = graph.get_num_vertices();
    let mut comp_id = vec![usize::MAX; n];
    let mut peel_orders = Vec::new();
    let mut next_comp = 0usize;
    let use_noise = target.has_heterogeneous_edge_errors();

    for root in 0..n {
        if comp_id[root] != usize::MAX {
            continue;
        }
        let cid = next_comp;
        next_comp += 1;

        let mut tree_order = Vec::new();
        if use_noise {
            let mut heap = BinaryHeap::new();
            heap.push(MinWeightedItem {
                cost: 0.0,
                vertex: root,
            });
            while let Some(MinWeightedItem { vertex: u, .. }) = heap.pop() {
                if comp_id[u] != usize::MAX {
                    continue;
                }
                comp_id[u] = cid;
                tree_order.push(u);
                for &v in graph.get_neighbors(u) {
                    if comp_id[v] == usize::MAX {
                        heap.push(MinWeightedItem {
                            cost: target.get_edge_noise_weight(u, v),
                            vertex: v,
                        });
                    }
                }
            }
        } else {
            let mut queue = VecDeque::new();
            comp_id[root] = cid;
            queue.push_back(root);
            while let Some(u) = queue.pop_front() {
                tree_order.push(u);
                for &v in graph.get_neighbors(u) {
                    if comp_id[v] == usize::MAX {
                        comp_id[v] = cid;
                        queue.push_back(v);
                    }
                }
            }
        }

        // Reverse tree-discovery order so every popped vertex is a leaf of the remaining subtree.
        tree_order.reverse();
        peel_orders.push(tree_order);
    }

    (comp_id, peel_orders)
}

/// Finds a shortest path from `src` to `dst` inside the unfixed subgraph `G[V \ fixed]`.
///
/// @param src Starting unfixed physical vertex.
/// @param dst Target unfixed physical vertex.
/// @param fixed Boolean mask of already-peeled vertices (excluded from traversal).
/// @param target Physical `HardwareTarget`.
/// @param use_noise When `true`, minimizes additive edge log-infidelity via Dijkstra.
/// @return `Ok(path)` starting with `src` and ending with `dst`, or `Err(String)`.
fn shortest_path_in_unfixed(
    src: usize,
    dst: usize,
    fixed: &[bool],
    target: &HardwareTarget,
    use_noise: bool,
) -> Result<Vec<usize>, String> {
    let graph = target.get_coupling_map();
    let n = graph.get_num_vertices();
    let mut parent = vec![usize::MAX; n];

    if use_noise {
        let mut dist = vec![f64::INFINITY; n];
        let mut heap = BinaryHeap::new();
        dist[src] = 0.0;
        heap.push(MinWeightedItem {
            cost: 0.0,
            vertex: src,
        });
        while let Some(MinWeightedItem { cost, vertex: u }) = heap.pop() {
            if u == dst {
                break;
            }
            if cost > dist[u] + 1e-15 {
                continue;
            }
            for &v in graph.get_neighbors(u) {
                if fixed[v] {
                    continue;
                }
                let w = target.get_edge_noise_weight(u, v) + NOISE_HOP_TIEBREAKER;
                let next_c = cost + w;
                if next_c + 1e-15 < dist[v] {
                    dist[v] = next_c;
                    parent[v] = u;
                    heap.push(MinWeightedItem {
                        cost: next_c,
                        vertex: v,
                    });
                }
            }
        }
        if !dist[dst].is_finite() {
            return Err(format!(
                "No unfixed path found between physical qubits {} and {}",
                src, dst
            ));
        }
    } else {
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        visited[src] = true;
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            if u == dst {
                break;
            }
            for &v in graph.get_neighbors(u) {
                if !fixed[v] && !visited[v] {
                    visited[v] = true;
                    parent[v] = u;
                    queue.push_back(v);
                }
            }
        }
        if !visited[dst] {
            return Err(format!(
                "No unfixed path found between physical qubits {} and {}",
                src, dst
            ));
        }
    }

    Ok(reconstruct_path(src, dst, &parent))
}

/// Finds a shortest path from `src` to the nearest unoccupied (`p2l[w] == None`) unfixed vertex `w`.
///
/// @param src Occupied leaf vertex to vacate.
/// @param fixed Boolean mask of already-peeled vertices.
/// @param p2l Current physical-to-logical occupancy map.
/// @param target Physical `HardwareTarget`.
/// @param use_noise When `true`, minimizes additive edge log-infidelity via Dijkstra.
/// @return `Ok(path)` from `src` to an unoccupied unfixed vertex `w`, or `Err(String)`.
fn shortest_path_to_empty_in_unfixed(
    src: usize,
    fixed: &[bool],
    p2l: &[Option<usize>],
    target: &HardwareTarget,
    use_noise: bool,
) -> Result<Vec<usize>, String> {
    let graph = target.get_coupling_map();
    let n = graph.get_num_vertices();
    let mut parent = vec![usize::MAX; n];
    let mut found = None;

    if use_noise {
        let mut dist = vec![f64::INFINITY; n];
        let mut heap = BinaryHeap::new();
        dist[src] = 0.0;
        heap.push(MinWeightedItem {
            cost: 0.0,
            vertex: src,
        });
        while let Some(MinWeightedItem { cost, vertex: u }) = heap.pop() {
            if u != src && p2l[u].is_none() {
                found = Some(u);
                break;
            }
            if cost > dist[u] + 1e-15 {
                continue;
            }
            for &v in graph.get_neighbors(u) {
                if fixed[v] {
                    continue;
                }
                let w = target.get_edge_noise_weight(u, v) + NOISE_HOP_TIEBREAKER;
                let next_c = cost + w;
                if next_c + 1e-15 < dist[v] {
                    dist[v] = next_c;
                    parent[v] = u;
                    heap.push(MinWeightedItem {
                        cost: next_c,
                        vertex: v,
                    });
                }
            }
        }
    } else {
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        visited[src] = true;
        queue.push_back(src);
        while let Some(u) = queue.pop_front() {
            if u != src && p2l[u].is_none() {
                found = Some(u);
                break;
            }
            for &v in graph.get_neighbors(u) {
                if !fixed[v] && !visited[v] {
                    visited[v] = true;
                    parent[v] = u;
                    queue.push_back(v);
                }
            }
        }
    }

    let dst = found.ok_or_else(|| {
        format!(
            "Failed to find empty unfixed vertex to vacate physical leaf {}",
            src
        )
    })?;
    Ok(reconstruct_path(src, dst, &parent))
}

/// Reconstructs a path `[src, ..., dst]` from predecessor pointers `parent`.
///
/// @param src Starting vertex.
/// @param dst Destination vertex.
/// @param parent Predecessor table (`parent[v]` is previous vertex on path from `src`).
/// @return Ordered vertex path from `src` to `dst`.
fn reconstruct_path(src: usize, dst: usize, parent: &[usize]) -> Vec<usize> {
    let mut path = Vec::new();
    let mut cur = dst;
    path.push(cur);
    while cur != src {
        cur = parent[cur];
        path.push(cur);
    }
    path.reverse();
    path
}

/// Applies one physical SWAP `(p1, p2)` to `(l2p, p2l)` and appends the canonical edge to `swaps`.
///
/// @param p1 First physical qubit index.
/// @param p2 Second physical qubit index.
/// @param l2p Mutable logical-to-physical mapping.
/// @param p2l Mutable physical-to-logical mapping.
/// @param swaps Destination list of emitted SWAP edges.
fn apply_physical_swap(
    p1: usize,
    p2: usize,
    l2p: &mut [usize],
    p2l: &mut [Option<usize>],
    swaps: &mut Vec<(usize, usize)>,
) {
    let l1 = p2l[p1];
    let l2 = p2l[p2];
    p2l.swap(p1, p2);
    if let Some(logical) = l1 {
        l2p[logical] = p2;
    }
    if let Some(logical) = l2 {
        l2p[logical] = p1;
    }
    swaps.push((p1, p2));
}

/// Recursively collects every physical qubit index touched by `ops` into `out`.
///
/// @param ops Slice of structured `Op` instructions.
/// @param out Set receiving every touched qubit index.
fn collect_touched_qubits_in_ops(ops: &[Op], out: &mut BTreeSet<usize>) {
    for op in ops {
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
                collect_touched_qubits_in_ops(then_ops, out);
                collect_touched_qubits_in_ops(else_ops, out);
            }
            Op::WhileBit { body, .. } => {
                collect_touched_qubits_in_ops(body, out);
            }
        }
    }
}

/// Recursively remaps every qubit operand inside `ops` using index table `map`.
///
/// @param ops Input `Op` slice.
/// @param map Mapping table `old_index -> new_index`.
/// @return Remapped `Vec<Op>`.
fn remap_ops_with_slice(ops: &[Op], map: &[usize]) -> Vec<Op> {
    ops.iter()
        .map(|op| match op {
            Op::Gate(gate) => Op::Gate(remap_gate_with_slice(gate, map)),
            Op::MeasureBit { qubit, target } => Op::MeasureBit {
                qubit: QubitId::new(map[qubit.get_index()]),
                target: *target,
            },
            Op::Reset(qubit) => Op::Reset(QubitId::new(map[qubit.get_index()])),
            Op::IfBit {
                condition,
                then_ops,
                else_ops,
            } => Op::IfBit {
                condition: condition.clone(),
                then_ops: remap_ops_with_slice(then_ops, map),
                else_ops: remap_ops_with_slice(else_ops, map),
            },
            Op::WhileBit {
                condition,
                max_iterations,
                body,
            } => Op::WhileBit {
                condition: condition.clone(),
                max_iterations: *max_iterations,
                body: remap_ops_with_slice(body, map),
            },
        })
        .collect()
}

/// Remaps every qubit operand of `gate` using index table `map`.
///
/// @param gate Original `Gate`.
/// @param map Mapping table `old_index -> new_index`.
/// @return Remapped `Gate`.
fn remap_gate_with_slice(gate: &Gate, map: &[usize]) -> Gate {
    let r = |q: QubitId| QubitId::new(map[q.get_index()]);
    match gate {
        Gate::H(q) => Gate::H(r(*q)),
        Gate::X(q) => Gate::X(r(*q)),
        Gate::Y(q) => Gate::Y(r(*q)),
        Gate::Z(q) => Gate::Z(r(*q)),
        Gate::S(q) => Gate::S(r(*q)),
        Gate::Sdg(q) => Gate::Sdg(r(*q)),
        Gate::T(q) => Gate::T(r(*q)),
        Gate::Tdg(q) => Gate::Tdg(r(*q)),
        Gate::Rx(q, a) => Gate::Rx(r(*q), *a),
        Gate::Ry(q, a) => Gate::Ry(r(*q), *a),
        Gate::Rz(q, a) => Gate::Rz(r(*q), *a),
        Gate::Phase(q, a) => Gate::Phase(r(*q), *a),
        Gate::Cx { control, target } => Gate::Cx {
            control: r(*control),
            target: r(*target),
        },
        Gate::Cz { control, target } => Gate::Cz {
            control: r(*control),
            target: r(*target),
        },
        Gate::CPhase {
            control,
            target,
            angle,
        } => Gate::CPhase {
            control: r(*control),
            target: r(*target),
            angle: *angle,
        },
        Gate::RxParam(q, a) => Gate::RxParam(r(*q), a.clone()),
        Gate::RyParam(q, a) => Gate::RyParam(r(*q), a.clone()),
        Gate::RzParam(q, a) => Gate::RzParam(r(*q), a.clone()),
        Gate::PhaseParam(q, a) => Gate::PhaseParam(r(*q), a.clone()),
        Gate::CPhaseParam {
            control,
            target,
            angle,
        } => Gate::CPhaseParam {
            control: r(*control),
            target: r(*target),
            angle: angle.clone(),
        },
        Gate::Swap(a, b) => Gate::Swap(r(*a), r(*b)),
        Gate::Ccx {
            control_a,
            control_b,
            target,
        } => Gate::Ccx {
            control_a: r(*control_a),
            control_b: r(*control_b),
            target: r(*target),
        },
        Gate::StatePrep {
            label,
            qubits,
            amplitudes,
        } => Gate::StatePrep {
            label: label.clone(),
            qubits: qubits.iter().copied().map(r).collect(),
            amplitudes: amplitudes.clone(),
        },
        Gate::UnitaryMatrix {
            label,
            qubits,
            dimension,
            entries,
        } => Gate::UnitaryMatrix {
            label: label.clone(),
            qubits: qubits.iter().copied().map(r).collect(),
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
            qubits: qubits.iter().copied().map(r).collect(),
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
            qubits: qubits.iter().copied().map(r).collect(),
            dimension: *dimension,
            entries: entries.clone(),
        },
    }
}

/// Remaps every logical `Readout` qubit to its final physical qubit location.
///
/// @param readouts Original circuit readouts.
/// @param final_layout Logical-to-physical permutation $\pi$.
/// @return Remapped readout vector.
fn remap_readouts(readouts: &[Readout], final_layout: &[usize]) -> Vec<Readout> {
    readouts
        .iter()
        .map(|ro| {
            let mapped_qubits = ro
                .get_qubits()
                .iter()
                .map(|q| QubitId::new(final_layout[q.get_index()]))
                .collect();
            Readout::new(ro.get_name(), mapped_qubits, ro.get_kind().clone())
        })
        .collect()
}

/// Remaps uncomputed ancilla metadata to their final physical qubit locations.
///
/// @param ancillas Original uncomputed ancilla `QubitId` slice.
/// @param final_layout Logical-to-physical permutation $\pi$.
/// @return Remapped ancilla vector.
fn remap_ancillas(ancillas: &[QubitId], final_layout: &[usize]) -> Vec<QubitId> {
    ancillas
        .iter()
        .map(|q| QubitId::new(final_layout[q.get_index()]))
        .collect()
}

/// Escapes special characters for embedding inside a JSON string literal.
///
/// @param raw Unescaped string slice.
/// @return JSON-safe string.
fn escape_json_str(raw: &str) -> String {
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
