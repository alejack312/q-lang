//! SABRE bidirectional SWAP routing and permutation-aware equivalence verification.
//!
//! Maps logical qubits onto a physical `HardwareTarget::coupling_map` using the
//! decay-weighted lookahead heuristic of Li, Ding, and Xie (ASPLOS 2019), running
//! forward-reverse-forward bidirectional passes to discover low-overhead initial layouts.
//! Every emitted 2-qubit gate is guaranteed to act strictly on a coupling-map edge.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::complex, simulator::statevector, transpile::resource, transpile::target

use crate::codegen::qasm::emit_openqasm3;
use crate::ir::circuit::{Circuit, Gate, QubitId, Readout};
use crate::simulator::complex::Complex;
use crate::simulator::statevector::Statevector;
use crate::transpile::resource::ResourceEstimate;
use crate::transpile::target::HardwareTarget;
use std::collections::{BTreeSet, VecDeque};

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

/// Complete output of hardware-aware synthesis, SABRE routing, basis translation, and resource analysis.
#[derive(Debug, Clone)]
pub struct TranspileOutcome {
    circuit: Circuit,
    initial_layout: Vec<usize>,
    final_layout: Vec<usize>,
    swaps_inserted: usize,
    resources: ResourceEstimate,
}

impl TranspileOutcome {
    /// Constructs a `TranspileOutcome` from its validated components.
    ///
    /// @param circuit Routed, native-basis translated `Circuit` with `num_qubits = target.get_num_qubits()`.
    /// @param initial_layout Logical-to-physical mapping at circuit start.
    /// @param final_layout Logical-to-physical mapping at circuit end ($\pi$).
    /// @param swaps_inserted Total logical SWAPs inserted by SABRE before basis expansion.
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
            resources,
        }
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

    /// Returns the number of routing SWAP gates inserted by SABRE.
    ///
    /// @return Inserted SWAP count.
    pub fn get_swaps_inserted(&self) -> usize {
        self.swaps_inserted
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
            "{{\"circuitName\":\"{}\",\"target\":\"{}\",\"basis\":\"{}\",\"physicalQubits\":{},\"initialLayout\":[{}],\"finalLayout\":[{}],\"swapsInserted\":{},\"resources\":{},\"openQasm3\":{}}}",
            escape_json_str(self.circuit.get_name()),
            escape_json_str(target_name),
            escape_json_str(basis_name),
            self.circuit.get_num_qubits(),
            init_json.join(","),
            final_json.join(","),
            self.swaps_inserted,
            self.resources.to_json(),
            qasm_json
        )
    }
}

/// Internal result returned by a single forward SABRE routing pass.
#[derive(Debug, Clone)]
pub(crate) struct RoutingPass {
    pub circuit: Circuit,
    pub initial_layout: Vec<usize>,
    pub final_layout: Vec<usize>,
    pub swaps_inserted: usize,
}

/// Routes an elementary (1- and 2-qubit) `circuit` onto `target` via bidirectional SABRE.
///
/// Runs an initial BFS-seeded forward pass followed by bidirectional reverse-forward refinement
/// passes, returning the routing pass that inserts the fewest SWAP gates.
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

    let gates = circuit.get_gates();
    let has_two_qubit = gates.iter().any(|g| g.get_qubits().len() == 2);
    if has_two_qubit && !target.is_connected() {
        return Err(format!(
            "Hardware target '{}' coupling map is disconnected and cannot route arbitrary 2-qubit circuits",
            target.get_name()
        ));
    }

    let seed_layout = build_connected_initial_layout(n_logical, target);
    let mut best = run_single_sabre_pass(gates, n_logical, &seed_layout, target)?;

    if has_two_qubit && best.swaps_inserted > 0 {
        let reversed_gates: Vec<Gate> = gates.iter().rev().cloned().collect();
        let mut current_final = best.final_layout.clone();

        for _ in 0..BIDIRECTIONAL_ROUNDS {
            let rev_pass =
                run_single_sabre_pass(&reversed_gates, n_logical, &current_final, target)?;
            let refined_initial = rev_pass.final_layout;
            let fwd_pass = run_single_sabre_pass(gates, n_logical, &refined_initial, target)?;
            current_final = fwd_pass.final_layout.clone();
            if fwd_pass.swaps_inserted < best.swaps_inserted {
                best = fwd_pass;
                if best.swaps_inserted == 0 {
                    break;
                }
            }
        }
    }

    let remapped_readouts = remap_readouts(circuit.get_readouts(), &best.final_layout);
    let routed_circuit = Circuit::from_parts(
        circuit.get_name().to_string(),
        n_physical,
        best.routed_gates,
        remapped_readouts,
    )
    .with_params(circuit.get_params().to_vec());

    Ok(RoutingPass {
        circuit: routed_circuit,
        initial_layout: best.initial_layout,
        final_layout: best.final_layout,
        swaps_inserted: best.swaps_inserted,
    })
}

/// Verifies that a transpiled physical circuit is semantically equivalent to its logical source.
///
/// Simulates `logical` and `transpiled` (compacting untouched idle physical qubits for speed
/// without approximation), maps physical basis states back through `final_layout`, and checks
/// global-phase-invariant overlap $|\langle \psi_{\text{logical}} | \Pi^\dagger \psi_{\text{physical}} \rangle|^2 = 1$.
///
/// @param logical Original logical IR `Circuit`.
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

    // Collect every physical qubit either in final_layout or touched by any gate.
    // Untouched idle qubits remain strictly in |0>, so compacting preserves exact semantics.
    let mut active_set = seen_phys;
    for gate in transpiled.get_gates() {
        for q in gate.get_qubits() {
            active_set.insert(q.get_index());
        }
    }
    let active_phys: Vec<usize> = active_set.into_iter().collect();
    let mut phys_to_compact = vec![usize::MAX; n_phys];
    for (compact_idx, &p) in active_phys.iter().enumerate() {
        phys_to_compact[p] = compact_idx;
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

    let compact_layout: Vec<usize> = final_layout.iter().map(|&p| phys_to_compact[p]).collect();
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

/// Raw result of one directional SABRE pass prior to wrapping in a `Circuit`.
struct SinglePassResult {
    routed_gates: Vec<Gate>,
    initial_layout: Vec<usize>,
    final_layout: Vec<usize>,
    swaps_inserted: usize,
}

/// Executes one directional SABRE routing pass starting from `initial_layout`.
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
        // 1. Greedily execute every ready 1-qubit gate and every adjacent ready 2-qubit gate.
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
                    2 => target.has_edge(l2p[qubits[0].get_index()], l2p[qubits[1].get_index()]),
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
            // Livelock escape: step the closest non-adjacent front-layer pair 1 hop nearer.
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

/// Builds a connected initial logical-to-physical mapping via BFS from the highest-degree hub.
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
/// @param front_layer Active non-adjacent 2-qubit gate indices.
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
                    target.distance(scratch_l2p[qs[0].get_index()], scratch_l2p[qs[1].get_index()])
                })
                .sum();
            EXTENDED_SET_WEIGHT * (ext_sum as f64) / (extended.len() as f64)
        };

        let score = decay[p1].max(decay[p2]) * (front_avg + ext_term);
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

/// Deterministic livelock escape: picks the closest front-layer pair and advances one endpoint along a shortest path.
///
/// @param front_layer Active non-adjacent 2-qubit gate indices.
/// @param gates Full gate slice.
/// @param l2p Current logical-to-physical map.
/// @param target Physical `HardwareTarget`.
/// @return Physical coupling edge `(p1, p2)` strictly reducing front-layer distance.
fn choose_shortest_path_escape_swap(
    front_layer: &[usize],
    gates: &[Gate],
    l2p: &[usize],
    target: &HardwareTarget,
) -> Result<(usize, usize), String> {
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
