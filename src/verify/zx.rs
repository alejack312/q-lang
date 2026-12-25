//! ZX-calculus graph-like diagram engine and symbolic miter equivalence checker.
//!
//! Implements exact unitary circuit lowering to ZX-diagrams and the Duncan–Kissinger–
//! Perdrix–van de Wetering (2020) graph-like simplification pipeline:
//! 1. Color change ($X \to Z$ via Hadamard edges), spider fusion, Hopf parallel-edge
//!    cancellation, and identity-spider elimination (`to_graph_like`).
//! 2. Basis-state copy rule for degree-1 Pauli spiders (`apply_copy_rule`).
//! 3. Local complementation eliminating interior $\pm\pi/2$ Clifford spiders (`local_complementation`).
//! 4. Pauli pivoting eliminating interior Pauli spider pairs (`pivot`).
//! 5. Phase-gadget identification, normalization, and fusion (`phase_gadget_fusion`).
//! 6. Interior and boundary gadgetization (`pivot_gadget`, `pivot_boundary`).
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::stabilizer, transpile::synthesize, std::collections::BTreeMap

use crate::ir::circuit::{Circuit, Gate};
use crate::simulator::stabilizer::{is_clifford_circuit, verify_clifford_equivalence};
use crate::transpile::synthesize::lower_to_elementary;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI};

/// Unique monotonically allocated identifier for a node in a `ZxGraph`.
pub type NodeId = usize;

/// Numerical tolerance for phase comparisons and snapping to multiples of $\pi/4$.
const PHASE_EPSILON: f64 = 1e-10;

/// Safety bound on total rewrite steps to guard against pathological inputs.
const MAX_ZX_REWRITES: usize = 250_000;

/// Vertex kind inside a `ZxGraph`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ZxNode {
    /// Open circuit input or output wire boundary for logical/physical `qubit`.
    Boundary { is_input: bool, qubit: usize },
    /// Green Z-basis spider carrying phase $\alpha \in [0, 2\pi)$.
    ZSpider { phase: f64 },
    /// Red X-basis spider carrying phase $\alpha \in [0, 2\pi)$.
    XSpider { phase: f64 },
}

/// Edge wire kind connecting two nodes in a `ZxGraph`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum EdgeKind {
    /// Direct identity wire.
    Simple,
    /// Wire carrying a Hadamard gate $H$.
    Hadamard,
}

impl EdgeKind {
    /// Flips `Simple <-> Hadamard` (used during color change $X \leftrightarrow Z$).
    ///
    /// @return Toggled `EdgeKind`.
    #[inline]
    pub fn toggle(self) -> Self {
        match self {
            EdgeKind::Simple => EdgeKind::Hadamard,
            EdgeKind::Hadamard => EdgeKind::Simple,
        }
    }

    /// Composes two series edges (`Simple+Simple=Simple`, `H+H=Simple`, `Simple+H=H`).
    ///
    /// @param other Second edge kind in series.
    /// @return Composed `EdgeKind`.
    #[inline]
    pub fn compose(self, other: Self) -> Self {
        if self == other {
            EdgeKind::Simple
        } else {
            EdgeKind::Hadamard
        }
    }
}

/// Outcome classification produced by symbolic circuit equivalence verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SymbolicEquivalence {
    /// Formally proven equivalent up to global phase (sound for all circuits, complete for Clifford).
    ProvenEquivalent,
    /// Formally proven non-equivalent (e.g., via complete CHP RREF or decoupled non-identity wire).
    ProvenNotEquivalent,
    /// ZX simplification did not reduce the non-Clifford miter completely to identity.
    Inconclusive,
}

impl SymbolicEquivalence {
    /// Returns a stable snake_case status label suitable for JSON serialization.
    ///
    /// @return Status string slice.
    pub fn as_str(self) -> &'static str {
        match self {
            SymbolicEquivalence::ProvenEquivalent => "proven_equivalent",
            SymbolicEquivalence::ProvenNotEquivalent => "proven_not_equivalent",
            SymbolicEquivalence::Inconclusive => "inconclusive",
        }
    }
}

/// Detailed report produced by symbolic CHP or ZX-calculus equivalence verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SymbolicVerificationReport {
    status: SymbolicEquivalence,
    method: String,
    num_qubits: usize,
    initial_spiders: usize,
    final_spiders: usize,
    rewrites_applied: usize,
}

impl SymbolicVerificationReport {
    /// Returns the formal equivalence classification.
    ///
    /// @return `SymbolicEquivalence` status.
    pub fn get_status(&self) -> SymbolicEquivalence {
        self.status
    }

    /// Returns the verification backend method (`"chp_stabilizer"` or `"zx_calculus"`).
    ///
    /// @return Method identifier slice.
    pub fn get_method(&self) -> &str {
        &self.method
    }

    /// Returns the number of qubits verified.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the spider count before ZX simplification (`0` for pure CHP verification).
    ///
    /// @return Initial interior spider count.
    pub fn get_initial_spiders(&self) -> usize {
        self.initial_spiders
    }

    /// Returns the spider count after ZX simplification (`0` for pure CHP verification).
    ///
    /// @return Final interior spider count.
    pub fn get_final_spiders(&self) -> usize {
        self.final_spiders
    }

    /// Returns the total number of ZX rewrite steps applied (`0` for pure CHP verification).
    ///
    /// @return Rewrite count.
    pub fn get_rewrites_applied(&self) -> usize {
        self.rewrites_applied
    }

    /// Returns `true` iff equivalence was formally proven.
    ///
    /// @return Whether `status == SymbolicEquivalence::ProvenEquivalent`.
    pub fn is_proven_equivalent(&self) -> bool {
        self.status == SymbolicEquivalence::ProvenEquivalent
    }

    /// Serializes this verification report to compact JSON.
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        format!(
            "{{\"status\":\"{}\",\"verified\":{},\"method\":\"{}\",\"numQubits\":{},\"initialSpiders\":{},\"finalSpiders\":{},\"rewritesApplied\":{}}}",
            self.status.as_str(),
            self.is_proven_equivalent(),
            self.method,
            self.num_qubits,
            self.initial_spiders,
            self.final_spiders,
            self.rewrites_applied
        )
    }
}

/// Graph-based ZX-diagram supporting exact circuit lowering and confluent simplification.
#[derive(Debug, Clone)]
pub struct ZxGraph {
    nodes: BTreeMap<NodeId, ZxNode>,
    adj: BTreeMap<NodeId, Vec<(NodeId, EdgeKind)>>,
    inputs: Vec<NodeId>,
    outputs: Vec<NodeId>,
    next_id: NodeId,
    is_state_miter: bool,
}

impl ZxGraph {
    /// Creates an empty `ZxGraph`.
    ///
    /// @return Empty `ZxGraph`.
    pub fn new() -> Self {
        Self {
            nodes: BTreeMap::new(),
            adj: BTreeMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
            next_id: 0,
            is_state_miter: false,
        }
    }

    /// Lowers a static unitary `Circuit` into its exact `ZxGraph` representation.
    ///
    /// Supports `H`, `X`, `Y`, `Z`, `S`, `Sdg`, `T`, `Tdg`, `Rx`, `Ry`, `Rz`, `Phase`,
    /// `Cx`, `Cz`, `Swap`, `CPhase`, `Ccx` (6-CNOT Clifford+T decomposition), and lowers
    /// `UnitaryMatrix` blocks via `lower_to_elementary` if encountered.
    ///
    /// @param circuit Static unitary Core Quantum IR `Circuit`.
    /// @return `Ok(ZxGraph)` or `Err(String)` if dynamic or non-unitary.
    pub fn from_circuit(circuit: &Circuit) -> Result<Self, String> {
        let prepared = prepare_unitary_for_zx(circuit)?;
        let n = prepared.get_num_qubits();
        let mut graph = Self::new();
        let mut wires: Vec<(NodeId, EdgeKind)> = Vec::with_capacity(n);

        for q in 0..n {
            let inp = graph.add_node(ZxNode::Boundary {
                is_input: true,
                qubit: q,
            });
            graph.inputs.push(inp);
            wires.push((inp, EdgeKind::Simple));
        }

        let identity_map: Vec<usize> = (0..n).collect();
        for gate in prepared.get_gates() {
            graph.append_gate(gate, &mut wires, &identity_map)?;
        }

        for (q, &(tail_node, tail_kind)) in wires.iter().enumerate() {
            let out = graph.add_node(ZxNode::Boundary {
                is_input: false,
                qubit: q,
            });
            graph.outputs.push(out);
            graph.add_edge(tail_node, out, tail_kind);
        }

        Ok(graph)
    }

    /// Constructs the symbolic miter diagram comparing `c1` and `c2`.
    ///
    /// - When `final_layout` is `None`: builds the open unitary miter $M = C_1 \cdot C_2^\dagger$
    ///   with $n$ inputs and $n$ outputs (equivalent iff $M$ reduces to $n$ direct Simple wires).
    /// - When `final_layout` is `Some(layout)`: builds the state-preparation miter
    ///   $C_2^\dagger (\Pi_{\text{layout}} C_1 |0\rangle^{\otimes n_L} \otimes |0\rangle^{\otimes (n_P - n_L)})$
    ///   with $0$ inputs and $n_P$ outputs (equivalent iff every output reduces to $|0\rangle$).
    ///
    /// @param c1 Reference logical `Circuit`.
    /// @param c2 Candidate (optimized or SABRE-routed) `Circuit`.
    /// @param final_layout Optional logical-to-physical qubit permutation $\pi$.
    /// @return `Ok(ZxGraph)` or `Err(String)` on invalid layout or non-unitary circuit.
    pub fn from_miter(
        c1: &Circuit,
        c2: &Circuit,
        final_layout: Option<&[usize]>,
    ) -> Result<Self, String> {
        let prep1 = prepare_unitary_for_zx(c1)?;
        let prep2 = prepare_unitary_for_zx(c2)?;

        match final_layout {
            None => {
                let n = prep1.get_num_qubits();
                if n != prep2.get_num_qubits() {
                    return Err(format!(
                        "Qubit count mismatch in miter: {} vs {}",
                        n,
                        prep2.get_num_qubits()
                    ));
                }
                let mut graph = Self::new();
                let mut wires: Vec<(NodeId, EdgeKind)> = Vec::with_capacity(n);
                for q in 0..n {
                    let inp = graph.add_node(ZxNode::Boundary {
                        is_input: true,
                        qubit: q,
                    });
                    graph.inputs.push(inp);
                    wires.push((inp, EdgeKind::Simple));
                }

                let id_map: Vec<usize> = (0..n).collect();
                for gate in prep1.get_gates() {
                    graph.append_gate(gate, &mut wires, &id_map)?;
                }
                for gate in prep2.get_gates().iter().rev() {
                    let dag = gate.adjoint().ok_or_else(|| {
                        format!("Gate {:?} has no unitary adjoint for ZX miter", gate)
                    })?;
                    graph.append_gate(&dag, &mut wires, &id_map)?;
                }

                for (q, &(tail_node, tail_kind)) in wires.iter().enumerate() {
                    let out = graph.add_node(ZxNode::Boundary {
                        is_input: false,
                        qubit: q,
                    });
                    graph.outputs.push(out);
                    graph.add_edge(tail_node, out, tail_kind);
                }

                Ok(graph)
            }
            Some(layout) => {
                let n_logical = prep1.get_num_qubits();
                let n_phys = prep2.get_num_qubits();
                if layout.len() != n_logical {
                    return Err(format!(
                        "final_layout length {} does not match logical qubit count {}",
                        layout.len(),
                        n_logical
                    ));
                }
                let mut seen = BTreeSet::new();
                for &p in layout {
                    if p >= n_phys {
                        return Err(format!(
                            "final_layout physical qubit {} out of bounds for {}-qubit circuit",
                            p, n_phys
                        ));
                    }
                    if !seen.insert(p) {
                        return Err(format!("Duplicate physical qubit {} in final_layout", p));
                    }
                }

                let mut graph = Self::new();
                graph.is_state_miter = true;

                // Initialize all physical wires to |0> = H |+> (degree-1 Z(0) with Hadamard edge).
                let mut wires: Vec<(NodeId, EdgeKind)> = Vec::with_capacity(n_phys);
                for _ in 0..n_phys {
                    let zero_ket = graph.add_node(ZxNode::ZSpider { phase: 0.0 });
                    wires.push((zero_ket, EdgeKind::Hadamard));
                }

                // Apply C1 mapped onto layout[logical] wires (idle physical wires remain |0>).
                for gate in prep1.get_gates() {
                    graph.append_gate(gate, &mut wires, layout)?;
                }

                // Apply C2^\dagger directly onto physical wires 0..n_phys.
                let phys_map: Vec<usize> = (0..n_phys).collect();
                for gate in prep2.get_gates().iter().rev() {
                    let dag = gate.adjoint().ok_or_else(|| {
                        format!("Gate {:?} has no unitary adjoint for ZX miter", gate)
                    })?;
                    graph.append_gate(&dag, &mut wires, &phys_map)?;
                }

                for (p, &(tail_node, tail_kind)) in wires.iter().enumerate() {
                    let out = graph.add_node(ZxNode::Boundary {
                        is_input: false,
                        qubit: p,
                    });
                    graph.outputs.push(out);
                    graph.add_edge(tail_node, out, tail_kind);
                }

                Ok(graph)
            }
        }
    }

    /// Returns the current number of non-boundary spiders in the diagram.
    ///
    /// @return Count of `ZSpider` and `XSpider` nodes.
    pub fn get_num_spiders(&self) -> usize {
        self.nodes
            .values()
            .filter(|n| !matches!(n, ZxNode::Boundary { .. }))
            .count()
    }

    /// Returns the number of output wires (qubits) in the diagram.
    ///
    /// @return Qubit wire count.
    pub fn get_num_qubits(&self) -> usize {
        self.outputs.len()
    }

    /// Runs the full confluent ZX-calculus simplification pipeline to a fixed point.
    ///
    /// Applies `to_graph_like`, basis copy elimination, local complementation, Pauli pivoting,
    /// phase-gadget fusion, and gadgetization (`pivot_gadget` and `pivot_boundary`), followed by
    /// boundary cleanup.
    ///
    /// @return Total number of rewrite steps applied.
    pub fn simplify(&mut self) -> usize {
        let mut total_rewrites = 0usize;
        total_rewrites += self.to_graph_like();

        while total_rewrites < MAX_ZX_REWRITES {
            let mut progress = false;

            // Phase 1: Clifford & copy reductions + graph-like cleanup to fixed point.
            loop {
                let mut inner_progress = false;
                let c = self.apply_copy_rule();
                if c > 0 {
                    total_rewrites += c;
                    inner_progress = true;
                    total_rewrites += self.to_graph_like();
                }

                let lc = self.apply_local_complementation();
                if lc > 0 {
                    total_rewrites += lc;
                    inner_progress = true;
                    total_rewrites += self.to_graph_like();
                }

                let pv = self.apply_pivot();
                if pv > 0 {
                    total_rewrites += pv;
                    inner_progress = true;
                    total_rewrites += self.to_graph_like();
                }

                let fg = self.apply_phase_gadget_fusion();
                if fg > 0 {
                    total_rewrites += fg;
                    inner_progress = true;
                    total_rewrites += self.to_graph_like();
                }

                if inner_progress {
                    progress = true;
                } else {
                    break;
                }
                if total_rewrites >= MAX_ZX_REWRITES {
                    break;
                }
            }

            if total_rewrites >= MAX_ZX_REWRITES {
                break;
            }

            // Phase 2: Interior gadgetization (pivot a Pauli spider with a non-Clifford spider).
            let pg = self.apply_pivot_gadget();
            if pg > 0 {
                total_rewrites += pg;
                total_rewrites += self.to_graph_like();
                continue;
            }

            // Phase 3: Boundary gadgetization (extract boundary non-Pauli phase into a gadget).
            let pb = self.apply_pivot_boundary();
            if pb > 0 {
                total_rewrites += pb;
                total_rewrites += self.to_graph_like();
                continue;
            }

            if !progress {
                break;
            }
        }

        total_rewrites += self.finalize_cleanup();
        total_rewrites
    }

    /// Checks whether this simplified diagram equals the exact identity (or $|0\dots 0\rangle$ for state miters).
    ///
    /// @return `true` iff the diagram has reduced completely to exact identity wires / $|0\dots 0\rangle$.
    pub fn is_identity(&self) -> bool {
        if self.is_state_miter {
            self.is_zero_state()
        } else {
            self.is_identity_unitary()
        }
    }

    /// Checks whether an open unitary miter reduced to direct `in_q --Simple-- out_q` wires with 0 spiders.
    ///
    /// @return `true` iff every input connects directly via a single `Simple` edge to its matching output.
    pub fn is_identity_unitary(&self) -> bool {
        if self.inputs.len() != self.outputs.len() || self.get_num_spiders() != 0 {
            return false;
        }
        for (&inp, &out) in self.inputs.iter().zip(self.outputs.iter()) {
            let Some(nbrs) = self.adj.get(&inp) else {
                return false;
            };
            if nbrs.len() != 1 || nbrs[0] != (out, EdgeKind::Simple) {
                return false;
            }
        }
        true
    }

    /// Checks whether a state-preparation miter reduced to $|0\rangle^{\otimes n}$
    /// (every output `out_p` connected via `Hadamard` to a unique degree-1 `ZSpider(0)`).
    ///
    /// @return `true` iff the state is provably $e^{i\phi} |0\dots 0\rangle$.
    pub fn is_zero_state(&self) -> bool {
        if self.get_num_spiders() != self.outputs.len() {
            return false;
        }
        let mut seen_spiders = BTreeSet::new();
        for &out in &self.outputs {
            let Some(nbrs) = self.adj.get(&out) else {
                return false;
            };
            if nbrs.len() != 1 || nbrs[0].1 != EdgeKind::Hadamard {
                return false;
            }
            let spider = nbrs[0].0;
            if !seen_spiders.insert(spider) {
                return false;
            }
            match self.nodes.get(&spider) {
                Some(ZxNode::ZSpider { phase }) if is_zero_phase(*phase) => {}
                _ => return false,
            }
            if self.adj.get(&spider).map_or(0, Vec::len) != 1 {
                return false;
            }
        }
        true
    }

    /// Detects simple decoupled non-identity certificates (e.g., an isolated single-qubit non-zero phase or $H$).
    ///
    /// @return `true` if the simplified diagram is provably NOT equal to identity.
    pub fn has_decoupled_non_identity_witness(&self) -> bool {
        if self.is_state_miter {
            for &out in &self.outputs {
                if let Some(nbrs) = self.adj.get(&out) {
                    if nbrs.len() == 1 {
                        let (s, kind) = nbrs[0];
                        if let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&s) {
                            if self.adj.get(&s).map_or(0, Vec::len) == 1 {
                                // Decoupled single-qubit pure state: only |0> has Hadamard + phase 0.
                                if kind != EdgeKind::Hadamard || !is_zero_phase(*phase) {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
            return false;
        }

        // Unitary miter: check for a direct non-identity wire or isolated single-spider non-zero phase.
        for (q, &inp) in self.inputs.iter().enumerate() {
            let expected_out = self.outputs[q];
            if let Some(nbrs) = self.adj.get(&inp) {
                if nbrs.len() == 1 {
                    let (n1, k1) = nbrs[0];
                    if matches!(self.nodes.get(&n1), Some(ZxNode::Boundary { .. })) {
                        if n1 != expected_out || k1 != EdgeKind::Simple {
                            return true;
                        }
                    } else if let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&n1) {
                        if let Some(s_nbrs) = self.adj.get(&n1) {
                            if s_nbrs.len() == 2 {
                                let other = if s_nbrs[0].0 == inp {
                                    s_nbrs[1]
                                } else {
                                    s_nbrs[0]
                                };
                                if other.0 == expected_out
                                    && (!is_zero_phase(*phase)
                                        || k1.compose(other.1) != EdgeKind::Simple)
                                {
                                    return true;
                                }
                            }
                        }
                    }
                }
            }
        }
        false
    }

    /// Converts the diagram into graph-like normal form (all Z-spiders, Hadamard edges between
    /// Z-spiders, no self-loops or parallel edges, no interior degree-2 phase-0 spiders).
    ///
    /// @return Number of graph-like rewrite steps performed.
    pub fn to_graph_like(&mut self) -> usize {
        let mut rewrites = 0usize;

        // 1. Color change: convert all XSpiders to ZSpiders by toggling incident edges.
        let x_ids: Vec<NodeId> = self
            .nodes
            .iter()
            .filter_map(|(&id, node)| match node {
                ZxNode::XSpider { .. } => Some(id),
                _ => None,
            })
            .collect();

        for id in x_ids {
            if let Some(ZxNode::XSpider { phase }) = self.nodes.get(&id).cloned() {
                self.nodes.insert(
                    id,
                    ZxNode::ZSpider {
                        phase: normalize_phase(phase),
                    },
                );
                let old_edges = self.adj.remove(&id).unwrap_or_default();
                self.adj.insert(id, Vec::new());
                for (nbr, _) in &old_edges {
                    if *nbr != id {
                        if let Some(list) = self.adj.get_mut(nbr) {
                            if let Some(pos) = list.iter().position(|&(x, _)| x == id) {
                                list.remove(pos);
                            }
                        }
                    }
                }
                for (nbr, kind) in old_edges {
                    self.add_edge(id, nbr, kind.toggle());
                }
                rewrites += 1;
            }
        }

        // 2. Fixed-point loop: fuse Simple Z-Z edges, drop degree-0 scalars, eliminate identity
        //    spiders, and buffer Boundary --H-- ZSpider (deg >= 2) edges.
        loop {
            let mut changed = false;

            // 2a. Remove isolated degree-0 spiders (global scalars).
            let isolated: Vec<NodeId> = self
                .nodes
                .iter()
                .filter_map(|(&id, node)| {
                    if !matches!(node, ZxNode::Boundary { .. })
                        && self.adj.get(&id).map_or(0, Vec::len) == 0
                    {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            for id in isolated {
                self.remove_node(id);
                rewrites += 1;
                changed = true;
            }

            // 2b. Fuse any two ZSpiders connected by a Simple edge.
            if self.fuse_all_simple_z_edges(&mut rewrites) {
                changed = true;
            }

            // 2c. Remove degree-2 phase-0 ZSpiders (preserving intentional boundary buffers).
            if self.remove_identity_spiders(false, &mut rewrites) {
                changed = true;
            }

            // 2d. Ensure every Boundary --H-- ZSpider (deg >= 2) is buffered by a Simple boundary spider.
            if self.buffer_hadamard_boundaries(&mut rewrites) {
                changed = true;
            }

            if !changed {
                break;
            }
        }

        rewrites
    }

    /// Applies the computational-basis copy rule to any degree-1 Pauli spider connected via `H` to a Z-spider.
    ///
    /// @return Number of copy-rule rewrites applied.
    fn apply_copy_rule(&mut self) -> usize {
        let mut count = 0usize;
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();

        for u in ids {
            let Some(ZxNode::ZSpider { phase: u_phase }) = self.nodes.get(&u).copied() else {
                continue;
            };
            if !is_pauli_phase(u_phase) {
                continue;
            }
            let Some(u_nbrs) = self.adj.get(&u) else {
                continue;
            };
            if u_nbrs.len() != 1 {
                continue;
            }
            let (v, uv_kind) = u_nbrs[0];
            if uv_kind != EdgeKind::Hadamard {
                continue;
            }
            if !matches!(self.nodes.get(&v), Some(ZxNode::ZSpider { .. })) {
                continue;
            }

            // Copy rule: u(a*pi) --H-- v(any) disconnects v and pushes |a> to each other neighbor of v.
            let v_nbrs: Vec<(NodeId, EdgeKind)> = self
                .adj
                .get(&v)
                .cloned()
                .unwrap_or_default()
                .into_iter()
                .filter(|&(w, _)| w != u)
                .collect();

            self.remove_node(u);
            self.remove_node(v);

            for (w, kind) in v_nbrs {
                if !self.nodes.contains_key(&w) {
                    continue;
                }
                match self.nodes.get_mut(&w) {
                    Some(ZxNode::ZSpider { phase }) => {
                        if kind == EdgeKind::Hadamard {
                            *phase = normalize_phase(*phase + u_phase);
                        } else {
                            let fresh = self.add_node(ZxNode::ZSpider { phase: u_phase });
                            self.add_edge(fresh, w, EdgeKind::Hadamard);
                        }
                    }
                    Some(ZxNode::Boundary { .. }) => {
                        let fresh = self.add_node(ZxNode::ZSpider { phase: u_phase });
                        self.add_edge(fresh, w, kind.toggle());
                    }
                    _ => {}
                }
            }

            count += 1;
        }
        count
    }

    /// Eliminates interior proper Clifford Z-spiders ($\pm \pi/2$) via local complementation.
    ///
    /// @return Number of local complementations performed.
    fn apply_local_complementation(&mut self) -> usize {
        let mut count = 0usize;
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();

        for v in ids {
            let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&v).copied() else {
                continue;
            };
            let Some(signed_half_pi) = proper_clifford_phase(phase) else {
                continue;
            };
            if !self.is_strictly_interior_graph_spider(v) {
                continue;
            }

            let nbrs: Vec<NodeId> = self
                .adj
                .get(&v)
                .map(|list| list.iter().map(|&(w, _)| w).collect())
                .unwrap_or_default();

            self.remove_node(v);

            // Toggle Hadamard edges among all unordered neighbor pairs and shift neighbor phases.
            for i in 0..nbrs.len() {
                let u = nbrs[i];
                if let Some(ZxNode::ZSpider { phase: p }) = self.nodes.get_mut(&u) {
                    *p = normalize_phase(*p - signed_half_pi);
                }
                for &w in &nbrs[(i + 1)..] {
                    self.add_edge(u, w, EdgeKind::Hadamard);
                }
            }

            count += 1;
        }
        count
    }

    /// Eliminates adjacent pairs of interior Pauli Z-spiders (phase $0$ or $\pi$) via pivoting.
    ///
    /// Skips phase-gadget legs (vertices connected to a degree-1 spider) to preserve gadget structure.
    ///
    /// @return Number of pivots performed.
    fn apply_pivot(&mut self) -> usize {
        let mut count = 0usize;
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();

        for u in ids {
            if !self.is_eligible_interior_pauli(u) {
                continue;
            }
            let partner = self.adj.get(&u).and_then(|nbrs| {
                nbrs.iter()
                    .find(|&&(v, kind)| {
                        kind == EdgeKind::Hadamard
                            && v > u
                            && self.is_eligible_interior_pauli(v)
                    })
                    .map(|&(v, _)| v)
            });

            if let Some(v) = partner {
                self.execute_pivot(u, v);
                count += 1;
            }
        }
        count
    }

    /// Identifies all phase gadgets, normalizes leg phases to $0$, and fuses gadgets with identical target sets.
    ///
    /// @return Number of gadget normalization/fusion rewrites performed.
    fn apply_phase_gadget_fusion(&mut self) -> usize {
        let mut count = 0usize;

        // Find all phase gadgets: degree-1 ZSpider `tip` connected via H to interior Pauli ZSpider `leg`.
        let mut gadgets: Vec<(NodeId, NodeId)> = Vec::new();
        for (&tip, node) in &self.nodes {
            if !matches!(node, ZxNode::ZSpider { .. }) {
                continue;
            }
            let Some(t_nbrs) = self.adj.get(&tip) else {
                continue;
            };
            if t_nbrs.len() != 1 || t_nbrs[0].1 != EdgeKind::Hadamard {
                continue;
            }
            let leg = t_nbrs[0].0;
            if let Some(ZxNode::ZSpider { phase: leg_phase }) = self.nodes.get(&leg).copied() {
                if is_pauli_phase(leg_phase) && self.is_strictly_interior_graph_spider(leg) {
                    gadgets.push((leg, tip));
                }
            }
        }

        // Group gadgets by sorted target set T = N(leg) \ {tip}.
        let mut by_targets: BTreeMap<Vec<NodeId>, Vec<(NodeId, NodeId)>> = BTreeMap::new();
        for (leg, tip) in gadgets {
            if !self.nodes.contains_key(&leg) || !self.nodes.contains_key(&tip) {
                continue;
            }
            // Normalize leg phase pi -> 0 by negating tip phase.
            if let Some(ZxNode::ZSpider { phase: leg_phase }) = self.nodes.get(&leg).copied() {
                if is_pi_phase(leg_phase) {
                    if let Some(ZxNode::ZSpider { phase: lp }) = self.nodes.get_mut(&leg) {
                        *lp = 0.0;
                    }
                    if let Some(ZxNode::ZSpider { phase: tp }) = self.nodes.get_mut(&tip) {
                        *tp = normalize_phase(-*tp);
                    }
                    count += 1;
                }
            }

            let mut targets: Vec<NodeId> = self
                .adj
                .get(&leg)
                .map(|nbrs| {
                    nbrs.iter()
                        .filter_map(|&(w, _)| if w != tip { Some(w) } else { None })
                        .collect()
                })
                .unwrap_or_default();
            targets.sort_unstable();

            if targets.is_empty() {
                self.remove_node(tip);
                self.remove_node(leg);
                count += 1;
                continue;
            }
            if targets.len() == 1 {
                // Single-target phase gadget tip(alpha) --H-- leg(0) --H-- w fuses directly into w.
                let w = targets[0];
                let alpha = self.get_z_phase(tip).unwrap_or(0.0);
                self.remove_node(tip);
                self.remove_node(leg);
                if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&w) {
                    *phase = normalize_phase(*phase + alpha);
                }
                count += 1;
                continue;
            }

            by_targets.entry(targets).or_default().push((leg, tip));
        }

        // Fuse every group containing 2 or more gadgets sharing the exact same target set.
        for (_, group) in by_targets {
            if group.len() < 2 {
                continue;
            }
            let (keep_leg, keep_tip) = group[0];
            if !self.nodes.contains_key(&keep_leg) || !self.nodes.contains_key(&keep_tip) {
                continue;
            }
            let mut sum_phase = self.get_z_phase(keep_tip).unwrap_or(0.0);
            for &(drop_leg, drop_tip) in &group[1..] {
                if !self.nodes.contains_key(&drop_leg) || !self.nodes.contains_key(&drop_tip) {
                    continue;
                }
                sum_phase += self.get_z_phase(drop_tip).unwrap_or(0.0);
                self.remove_node(drop_tip);
                self.remove_node(drop_leg);
                count += 1;
            }
            sum_phase = normalize_phase(sum_phase);
            if is_zero_phase(sum_phase) {
                self.remove_node(keep_tip);
                self.remove_node(keep_leg);
                count += 1;
            } else if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&keep_tip) {
                *phase = sum_phase;
            }
        }

        count
    }

    /// Converts an interior Pauli spider `u` adjacent to an interior non-Clifford spider `v`
    /// into a canonical phase gadget by unfusing `v`'s phase and pivoting `(u, v)`.
    ///
    /// Strictly reduces the number of non-gadget non-Clifford spiders, guaranteeing termination.
    ///
    /// @return Number of gadgetization pivots performed (`0` or `1`).
    fn apply_pivot_gadget(&mut self) -> usize {
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for u in ids {
            if !self.is_eligible_interior_pauli(u) {
                continue;
            }
            let target = self.adj.get(&u).and_then(|nbrs| {
                nbrs.iter()
                    .find(|&&(v, kind)| {
                        kind == EdgeKind::Hadamard
                            && self.is_interior_non_gadget_non_clifford(v)
                    })
                    .map(|&(v, _)| v)
            });

            if let Some(v) = target {
                let alpha = self.get_z_phase(v).unwrap_or(0.0);
                if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&v) {
                    *phase = 0.0;
                }
                let g_leg = self.add_node(ZxNode::ZSpider { phase: 0.0 });
                let g_tip = self.add_node(ZxNode::ZSpider { phase: alpha });
                self.add_edge(v, g_leg, EdgeKind::Hadamard);
                self.add_edge(g_leg, g_tip, EdgeKind::Hadamard);
                self.execute_pivot(u, v);
                return 1;
            }
        }
        0
    }

    /// Unfuses a boundary-adjacent non-Pauli spider `v` connected to an interior Pauli spider `u`
    /// into a boundary buffer plus a phase gadget, then pivots `(u, v)`.
    ///
    /// Strictly reduces the number of non-gadget non-Pauli spiders, guaranteeing termination.
    ///
    /// @return Number of boundary pivots performed (`0` or `1`).
    fn apply_pivot_boundary(&mut self) -> usize {
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();
        for u in ids {
            if !self.is_eligible_interior_pauli(u) {
                continue;
            }
            let target = self.adj.get(&u).and_then(|nbrs| {
                nbrs.iter()
                    .find(|&&(v, kind)| {
                        kind == EdgeKind::Hadamard && self.is_boundary_non_pauli_spider(v)
                    })
                    .map(|&(v, _)| v)
            });

            if let Some(v) = target {
                let alpha = self.get_z_phase(v).unwrap_or(0.0);
                if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&v) {
                    *phase = 0.0;
                }

                // Unfuse every boundary edge (b, Simple) off v into b --S-- vb(0) --H-- vm(0) --H-- v.
                let boundary_edges: Vec<(NodeId, EdgeKind)> = self
                    .adj
                    .get(&v)
                    .map(|list| {
                        list.iter()
                            .copied()
                            .filter(|&(w, _)| matches!(self.nodes.get(&w), Some(ZxNode::Boundary { .. })))
                            .collect()
                    })
                    .unwrap_or_default();

                for (b, b_kind) in boundary_edges {
                    self.remove_single_edge(v, b, b_kind);
                    let vb = self.add_node(ZxNode::ZSpider { phase: 0.0 });
                    let vm = self.add_node(ZxNode::ZSpider { phase: 0.0 });
                    self.add_edge(b, vb, b_kind);
                    self.add_edge(vb, vm, EdgeKind::Hadamard);
                    self.add_edge(vm, v, EdgeKind::Hadamard);
                }

                // Unfuse non-Pauli phase alpha into a gadget attached to v.
                let g_leg = self.add_node(ZxNode::ZSpider { phase: 0.0 });
                let g_tip = self.add_node(ZxNode::ZSpider { phase: alpha });
                self.add_edge(v, g_leg, EdgeKind::Hadamard);
                self.add_edge(g_leg, g_tip, EdgeKind::Hadamard);

                self.execute_pivot(u, v);
                return 1;
            }
        }
        0
    }

    /// Performs final boundary-identity cleanup after the main rewrite fixed-point loop terminates.
    ///
    /// Removes all remaining degree-2 phase-0 spiders (including boundary buffers) so that
    /// identity wires collapse to `in --Simple-- out` and $|0\rangle$ outputs to `out --H-- z(0)`.
    ///
    /// @return Number of final cleanup rewrites performed.
    fn finalize_cleanup(&mut self) -> usize {
        let mut rewrites = 0usize;
        loop {
            let mut changed = false;
            if self.fuse_all_simple_z_edges(&mut rewrites) {
                changed = true;
            }
            if self.remove_identity_spiders(true, &mut rewrites) {
                changed = true;
            }
            let isolated: Vec<NodeId> = self
                .nodes
                .iter()
                .filter_map(|(&id, node)| {
                    if !matches!(node, ZxNode::Boundary { .. })
                        && self.adj.get(&id).map_or(0, Vec::len) == 0
                    {
                        Some(id)
                    } else {
                        None
                    }
                })
                .collect();
            for id in isolated {
                self.remove_node(id);
                rewrites += 1;
                changed = true;
            }
            if !changed {
                break;
            }
        }
        rewrites
    }

    /// Executes the exact Pauli pivot on two connected interior Pauli Z-spiders `u` and `v`.
    ///
    /// @param u First interior Pauli Z-spider ($a\pi$).
    /// @param v Second interior Pauli Z-spider ($b\pi$).
    fn execute_pivot(&mut self, u: NodeId, v: NodeId) {
        let phase_u = self.get_z_phase(u).unwrap_or(0.0);
        let phase_v = self.get_z_phase(v).unwrap_or(0.0);

        let nu: BTreeSet<NodeId> = self
            .adj
            .get(&u)
            .map(|list| list.iter().map(|&(w, _)| w).filter(|&w| w != v).collect())
            .unwrap_or_default();
        let nv: BTreeSet<NodeId> = self
            .adj
            .get(&v)
            .map(|list| list.iter().map(|&(w, _)| w).filter(|&w| w != u).collect())
            .unwrap_or_default();

        let set_a: Vec<NodeId> = nu.difference(&nv).copied().collect();
        let set_b: Vec<NodeId> = nv.difference(&nu).copied().collect();
        let set_c: Vec<NodeId> = nu.intersection(&nv).copied().collect();

        self.remove_node(u);
        self.remove_node(v);

        // Toggle Hadamard edges across (A x B), (A x C), and (B x C).
        for &a in &set_a {
            for &b in &set_b {
                self.add_edge(a, b, EdgeKind::Hadamard);
            }
            for &c in &set_c {
                self.add_edge(a, c, EdgeKind::Hadamard);
            }
        }
        for &b in &set_b {
            for &c in &set_c {
                self.add_edge(b, c, EdgeKind::Hadamard);
            }
        }

        // Update neighbor phases per Duncan et al. (2020) Eq. (17).
        for &a in &set_a {
            if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&a) {
                *phase = normalize_phase(*phase + phase_v);
            }
        }
        for &b in &set_b {
            if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&b) {
                *phase = normalize_phase(*phase + phase_u);
            }
        }
        let c_shift = normalize_phase(phase_u + phase_v + PI);
        for &c in &set_c {
            if let Some(ZxNode::ZSpider { phase }) = self.nodes.get_mut(&c) {
                *phase = normalize_phase(*phase + c_shift);
            }
        }
    }

    /// Fuses every pair of `ZSpider`s joined by a `Simple` edge in a single pass.
    ///
    /// @param rewrites Mutable rewrite counter incremented per fusion.
    /// @return `true` if at least one fusion occurred.
    fn fuse_all_simple_z_edges(&mut self, rewrites: &mut usize) -> bool {
        let mut fused_any = false;
        loop {
            let pair = self.find_simple_z_pair();
            let Some((u, v)) = pair else {
                break;
            };
            self.fuse_z_spiders(u, v);
            *rewrites += 1;
            fused_any = true;
        }
        fused_any
    }

    /// Locates any pair `(u, v)` of distinct `ZSpider`s connected by a `Simple` edge.
    ///
    /// @return `Some((u, v))` if found, else `None`.
    fn find_simple_z_pair(&self) -> Option<(NodeId, NodeId)> {
        for (&u, nbrs) in &self.adj {
            if !matches!(self.nodes.get(&u), Some(ZxNode::ZSpider { .. })) {
                continue;
            }
            for &(v, kind) in nbrs {
                if kind == EdgeKind::Simple
                    && v != u
                    && matches!(self.nodes.get(&v), Some(ZxNode::ZSpider { .. }))
                {
                    return Some((u, v));
                }
            }
        }
        None
    }

    /// Fuses `ZSpider` `v` into `ZSpider` `u`, adding phases mod $2\pi$ and resolving parallel edges/self-loops.
    ///
    /// @param u Surviving `ZSpider` node ID.
    /// @param v Absorbed `ZSpider` node ID.
    fn fuse_z_spiders(&mut self, u: NodeId, v: NodeId) {
        let phase_v = self.get_z_phase(v).unwrap_or(0.0);
        if let Some(ZxNode::ZSpider { phase: pu }) = self.nodes.get_mut(&u) {
            *pu = normalize_phase(*pu + phase_v);
        }

        let v_edges = self.adj.remove(&v).unwrap_or_default();
        self.nodes.remove(&v);

        // Detach v from every neighbor's adjacency list.
        for &(w, _) in &v_edges {
            if w != v {
                if let Some(list) = self.adj.get_mut(&w) {
                    list.retain(|&(x, _)| x != v);
                }
            }
        }

        // Transfer v's edges onto u (Simple edges to u vanish; Hadamard edges to u become self-loops adding pi).
        for (w, kind) in v_edges {
            if w == u {
                if kind == EdgeKind::Hadamard {
                    if let Some(ZxNode::ZSpider { phase: pu }) = self.nodes.get_mut(&u) {
                        *pu = normalize_phase(*pu + PI);
                    }
                }
            } else if w == v {
                if kind == EdgeKind::Hadamard {
                    if let Some(ZxNode::ZSpider { phase: pu }) = self.nodes.get_mut(&u) {
                        *pu = normalize_phase(*pu + PI);
                    }
                }
            } else if self.nodes.contains_key(&w) {
                self.add_edge(u, w, kind);
            }
        }
    }

    /// Eliminates degree-2 phase-0 `ZSpider`s by composing their two incident edges.
    ///
    /// @param allow_boundary_buffers If `false`, preserves `Boundary --Simple-- z(0) --H-- ZSpider (deg>=2)`.
    /// @param rewrites Mutable rewrite counter.
    /// @return `true` if at least one identity spider was removed.
    fn remove_identity_spiders(&mut self, allow_boundary_buffers: bool, rewrites: &mut usize) -> bool {
        let mut changed = false;
        let ids: Vec<NodeId> = self.nodes.keys().copied().collect();

        for z in ids {
            let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&z).copied() else {
                continue;
            };
            if !is_zero_phase(phase) {
                continue;
            }
            let Some(nbrs) = self.adj.get(&z) else {
                continue;
            };
            if nbrs.len() != 2 {
                continue;
            }
            let (a, k1) = nbrs[0];
            let (b, k2) = nbrs[1];

            if !allow_boundary_buffers {
                let a_is_b = matches!(self.nodes.get(&a), Some(ZxNode::Boundary { .. }));
                let b_is_b = matches!(self.nodes.get(&b), Some(ZxNode::Boundary { .. }));
                if a_is_b && !b_is_b && k1 == EdgeKind::Simple && k2 == EdgeKind::Hadamard {
                    if self.adj.get(&b).map_or(0, Vec::len) >= 2 {
                        continue;
                    }
                }
                if b_is_b && !a_is_b && k2 == EdgeKind::Simple && k1 == EdgeKind::Hadamard {
                    if self.adj.get(&a).map_or(0, Vec::len) >= 2 {
                        continue;
                    }
                }
            }

            let composed = k1.compose(k2);
            self.remove_node(z);
            self.add_edge(a, b, composed);
            *rewrites += 1;
            changed = true;
        }
        changed
    }

    /// Inserts a phase-0 boundary buffer spider on any `Boundary --H-- ZSpider (deg >= 2)` edge
    /// so the neighboring Z-spider becomes strictly interior and eligible for LC/pivoting.
    ///
    /// @param rewrites Mutable rewrite counter.
    /// @return `true` if any boundary was buffered.
    fn buffer_hadamard_boundaries(&mut self, rewrites: &mut usize) -> bool {
        let mut changed = false;
        let boundaries: Vec<NodeId> = self
            .inputs
            .iter()
            .chain(self.outputs.iter())
            .copied()
            .collect();

        for b in boundaries {
            let Some(nbrs) = self.adj.get(&b) else {
                continue;
            };
            if nbrs.len() != 1 {
                continue;
            }
            let (s, kind) = nbrs[0];
            if kind != EdgeKind::Hadamard {
                continue;
            }
            if !matches!(self.nodes.get(&s), Some(ZxNode::ZSpider { .. })) {
                continue;
            }
            if self.adj.get(&s).map_or(0, Vec::len) < 2 {
                continue;
            }

            self.remove_single_edge(b, s, EdgeKind::Hadamard);
            let buf = self.add_node(ZxNode::ZSpider { phase: 0.0 });
            self.add_edge(b, buf, EdgeKind::Simple);
            self.add_edge(buf, s, EdgeKind::Hadamard);
            *rewrites += 1;
            changed = true;
        }
        changed
    }

    /// Returns `true` iff `v` is a `ZSpider` whose neighbors are all `ZSpider`s via `Hadamard` edges.
    ///
    /// @param v Candidate node ID.
    /// @return Whether `v` is a strictly interior graph-like Z-spider.
    fn is_strictly_interior_graph_spider(&self, v: NodeId) -> bool {
        if !matches!(self.nodes.get(&v), Some(ZxNode::ZSpider { .. })) {
            return false;
        }
        let Some(nbrs) = self.adj.get(&v) else {
            return false;
        };
        nbrs.iter().all(|&(w, kind)| {
            kind == EdgeKind::Hadamard && matches!(self.nodes.get(&w), Some(ZxNode::ZSpider { .. }))
        })
    }

    /// Returns `true` iff `u` is a degree-$\ge 2$ strictly interior Pauli Z-spider that is NOT a gadget leg.
    ///
    /// @param u Candidate node ID.
    /// @return Eligibility for `pivot`, `pivot_gadget`, and `pivot_boundary`.
    fn is_eligible_interior_pauli(&self, u: NodeId) -> bool {
        let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&u).copied() else {
            return false;
        };
        if !is_pauli_phase(phase) || !self.is_strictly_interior_graph_spider(u) {
            return false;
        }
        let Some(nbrs) = self.adj.get(&u) else {
            return false;
        };
        if nbrs.len() < 2 {
            return false;
        }
        // Do not pivot on a phase-gadget leg (a Pauli spider connected to a degree-1 tip).
        !nbrs
            .iter()
            .any(|&(w, _)| self.adj.get(&w).map_or(0, Vec::len) == 1)
    }

    /// Returns `true` iff `v` is a degree-$\ge 2$ strictly interior non-Clifford Z-spider.
    ///
    /// @param v Candidate node ID.
    /// @return Eligibility as the non-Clifford target of `pivot_gadget`.
    fn is_interior_non_gadget_non_clifford(&self, v: NodeId) -> bool {
        let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&v).copied() else {
            return false;
        };
        if is_pauli_phase(phase) || proper_clifford_phase(phase).is_some() {
            return false;
        }
        if !self.is_strictly_interior_graph_spider(v) {
            return false;
        }
        let Some(nbrs) = self.adj.get(&v) else {
            return false;
        };
        nbrs.len() >= 2
    }

    /// Returns `true` iff `v` is a boundary-adjacent non-Pauli `ZSpider` connected to boundaries via `Simple` edges.
    ///
    /// @param v Candidate node ID.
    /// @return Eligibility as the boundary target of `pivot_boundary`.
    fn is_boundary_non_pauli_spider(&self, v: NodeId) -> bool {
        let Some(ZxNode::ZSpider { phase }) = self.nodes.get(&v).copied() else {
            return false;
        };
        if is_pauli_phase(phase) {
            return false;
        }
        let Some(nbrs) = self.adj.get(&v) else {
            return false;
        };
        let mut has_boundary = false;
        for &(w, kind) in nbrs {
            match self.nodes.get(&w) {
                Some(ZxNode::Boundary { .. }) => {
                    if kind != EdgeKind::Simple {
                        return false;
                    }
                    has_boundary = true;
                }
                Some(ZxNode::ZSpider { .. }) => {
                    if kind != EdgeKind::Hadamard {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        has_boundary
    }

    /// Reads the phase of a `ZSpider` node `id`, or `None` if not a `ZSpider`.
    ///
    /// @param id Node identifier.
    /// @return `Some(phase)` or `None`.
    fn get_z_phase(&self, id: NodeId) -> Option<f64> {
        match self.nodes.get(&id) {
            Some(ZxNode::ZSpider { phase }) => Some(*phase),
            _ => None,
        }
    }

    /// Allocates and inserts a new node into the graph.
    ///
    /// @param node `ZxNode` payload.
    /// @return Fresh `NodeId`.
    fn add_node(&mut self, node: ZxNode) -> NodeId {
        let id = self.next_id;
        self.next_id += 1;
        self.nodes.insert(id, node);
        self.adj.insert(id, Vec::new());
        id
    }

    /// Adds an undirected edge `(u, v, kind)`, applying exact ZX self-loop and Hopf cancellation rules.
    ///
    /// @param u First endpoint node ID.
    /// @param v Second endpoint node ID.
    /// @param kind `EdgeKind::Simple` or `EdgeKind::Hadamard`.
    fn add_edge(&mut self, u: NodeId, v: NodeId, kind: EdgeKind) {
        if u == v {
            if kind == EdgeKind::Hadamard {
                match self.nodes.get_mut(&u) {
                    Some(ZxNode::ZSpider { phase }) | Some(ZxNode::XSpider { phase }) => {
                        *phase = normalize_phase(*phase + PI);
                    }
                    _ => {}
                }
            }
            return;
        }

        let same_color_spiders = matches!(
            (self.nodes.get(&u), self.nodes.get(&v)),
            (Some(ZxNode::ZSpider { .. }), Some(ZxNode::ZSpider { .. }))
                | (Some(ZxNode::XSpider { .. }), Some(ZxNode::XSpider { .. }))
        );

        if same_color_spiders {
            if kind == EdgeKind::Hadamard {
                if let Some(pos) = self
                    .adj
                    .get(&u)
                    .and_then(|list| list.iter().position(|&e| e == (v, EdgeKind::Hadamard)))
                {
                    self.adj.get_mut(&u).unwrap().remove(pos);
                    if let Some(v_list) = self.adj.get_mut(&v) {
                        if let Some(v_pos) =
                            v_list.iter().position(|&e| e == (u, EdgeKind::Hadamard))
                        {
                            v_list.remove(v_pos);
                        }
                    }
                    return;
                }
            } else if self
                .adj
                .get(&u)
                .is_some_and(|list| list.contains(&(v, EdgeKind::Simple)))
            {
                return;
            }
        }

        self.adj.entry(u).or_default().push((v, kind));
        self.adj.entry(v).or_default().push((u, kind));
    }

    /// Removes one undirected edge `(u, v, kind)` if present.
    ///
    /// @param u First endpoint.
    /// @param v Second endpoint.
    /// @param kind Edge kind to remove.
    fn remove_single_edge(&mut self, u: NodeId, v: NodeId, kind: EdgeKind) {
        if let Some(list) = self.adj.get_mut(&u) {
            if let Some(pos) = list.iter().position(|&e| e == (v, kind)) {
                list.remove(pos);
            }
        }
        if let Some(list) = self.adj.get_mut(&v) {
            if let Some(pos) = list.iter().position(|&e| e == (u, kind)) {
                list.remove(pos);
            }
        }
    }

    /// Removes node `id` and all incident edges from the graph.
    ///
    /// @param id Node ID to delete.
    fn remove_node(&mut self, id: NodeId) {
        self.nodes.remove(&id);
        if let Some(nbrs) = self.adj.remove(&id) {
            for (w, _) in nbrs {
                if w != id {
                    if let Some(list) = self.adj.get_mut(&w) {
                        list.retain(|&(x, _)| x != id);
                    }
                }
            }
        }
    }

    /// Appends a Z-spider of phase `theta` onto wire `w` (skipping zero-phase identities).
    ///
    /// @param wires Mutable open-wire frontier.
    /// @param w Wire index.
    /// @param theta Phase in radians.
    fn push_z(&mut self, wires: &mut [(NodeId, EdgeKind)], w: usize, theta: f64) {
        let p = normalize_phase(theta);
        if is_zero_phase(p) {
            return;
        }
        let z = self.add_node(ZxNode::ZSpider { phase: p });
        let (prev, kind) = wires[w];
        self.add_edge(prev, z, kind);
        wires[w] = (z, EdgeKind::Simple);
    }

    /// Appends an X-spider of phase `theta` onto wire `w` (skipping zero-phase identities).
    ///
    /// @param wires Mutable open-wire frontier.
    /// @param w Wire index.
    /// @param theta Phase in radians.
    fn push_x(&mut self, wires: &mut [(NodeId, EdgeKind)], w: usize, theta: f64) {
        let p = normalize_phase(theta);
        if is_zero_phase(p) {
            return;
        }
        let x = self.add_node(ZxNode::XSpider { phase: p });
        let (prev, kind) = wires[w];
        self.add_edge(prev, x, kind);
        wires[w] = (x, EdgeKind::Simple);
    }

    /// Appends a Hadamard edge onto wire `w` by toggling its frontier edge kind.
    ///
    /// @param wires Mutable open-wire frontier.
    /// @param w Wire index.
    fn push_h(&mut self, wires: &mut [(NodeId, EdgeKind)], w: usize) {
        wires[w].1 = wires[w].1.toggle();
    }

    /// Appends a CNOT (`CX`) gate between `ctrl` and `tgt` onto `wires`.
    ///
    /// @param wires Mutable open-wire frontier.
    /// @param ctrl Control wire index.
    /// @param tgt Target wire index.
    fn push_cx(&mut self, wires: &mut [(NodeId, EdgeKind)], ctrl: usize, tgt: usize) {
        let z = self.add_node(ZxNode::ZSpider { phase: 0.0 });
        let x = self.add_node(ZxNode::XSpider { phase: 0.0 });
        let (pc, kc) = wires[ctrl];
        let (pt, kt) = wires[tgt];
        self.add_edge(pc, z, kc);
        self.add_edge(pt, x, kt);
        self.add_edge(z, x, EdgeKind::Simple);
        wires[ctrl] = (z, EdgeKind::Simple);
        wires[tgt] = (x, EdgeKind::Simple);
    }

    /// Appends a Controlled-$Z$ (`CZ`) gate between `a` and `b` onto `wires`.
    ///
    /// @param wires Mutable open-wire frontier.
    /// @param a First wire index.
    /// @param b Second wire index.
    fn push_cz(&mut self, wires: &mut [(NodeId, EdgeKind)], a: usize, b: usize) {
        let za = self.add_node(ZxNode::ZSpider { phase: 0.0 });
        let zb = self.add_node(ZxNode::ZSpider { phase: 0.0 });
        let (pa, ka) = wires[a];
        let (pb, kb) = wires[b];
        self.add_edge(pa, za, ka);
        self.add_edge(pb, zb, kb);
        self.add_edge(za, zb, EdgeKind::Hadamard);
        wires[a] = (za, EdgeKind::Simple);
        wires[b] = (zb, EdgeKind::Simple);
    }

    /// Appends an exact Controlled-Phase $CP(\theta)$ gate onto `wires` using a direct phase gadget.
    ///
    /// Uses $CP(\theta) = \text{diag}(1, 1, 1, e^{i\theta}) = P_a(\theta/2) P_b(\theta/2) e^{-i\frac{\theta}{2}(a\oplus b)}$.
    ///
    /// @param wires Mutable open-wire frontier.
    /// @param a Control wire index.
    /// @param b Target wire index.
    /// @param angle Phase angle $\theta$ in radians.
    fn push_cphase(&mut self, wires: &mut [(NodeId, EdgeKind)], a: usize, b: usize, angle: f64) {
        let theta = normalize_phase(angle);
        if is_zero_phase(theta) {
            return;
        }
        if is_pi_phase(theta) {
            self.push_cz(wires, a, b);
            return;
        }
        let half = normalize_phase(theta * 0.5);
        let neg_half = normalize_phase(-theta * 0.5);
        let za = self.add_node(ZxNode::ZSpider { phase: half });
        let zb = self.add_node(ZxNode::ZSpider { phase: half });
        let g_leg = self.add_node(ZxNode::ZSpider { phase: 0.0 });
        let g_tip = self.add_node(ZxNode::ZSpider { phase: neg_half });

        let (pa, ka) = wires[a];
        let (pb, kb) = wires[b];
        self.add_edge(pa, za, ka);
        self.add_edge(pb, zb, kb);
        self.add_edge(za, g_leg, EdgeKind::Hadamard);
        self.add_edge(zb, g_leg, EdgeKind::Hadamard);
        self.add_edge(g_leg, g_tip, EdgeKind::Hadamard);

        wires[a] = (za, EdgeKind::Simple);
        wires[b] = (zb, EdgeKind::Simple);
    }

    /// Lowers a single IR `Gate` onto `wires` using qubit-index mapping `wire_map`.
    ///
    /// @param gate IR `Gate` instruction.
    /// @param wires Mutable open-wire frontier.
    /// @param wire_map Mapping from gate's `QubitId` index to wire index.
    /// @return `Ok(())` or `Err(String)` for unsupported/non-unitary gates.
    fn append_gate(
        &mut self,
        gate: &Gate,
        wires: &mut [(NodeId, EdgeKind)],
        wire_map: &[usize],
    ) -> Result<(), String> {
        let w = |q: usize| wire_map[q];
        match gate {
            Gate::H(q) => self.push_h(wires, w(q.get_index())),
            Gate::X(q) => self.push_x(wires, w(q.get_index()), PI),
            Gate::Z(q) => self.push_z(wires, w(q.get_index()), PI),
            Gate::Y(q) => {
                // Y = i X Z -> Z(pi) followed by X(pi) up to global phase.
                let qidx = w(q.get_index());
                self.push_z(wires, qidx, PI);
                self.push_x(wires, qidx, PI);
            }
            Gate::S(q) => self.push_z(wires, w(q.get_index()), FRAC_PI_2),
            Gate::Sdg(q) => self.push_z(wires, w(q.get_index()), -FRAC_PI_2),
            Gate::T(q) => self.push_z(wires, w(q.get_index()), FRAC_PI_4),
            Gate::Tdg(q) => self.push_z(wires, w(q.get_index()), -FRAC_PI_4),
            Gate::Rz(q, theta) | Gate::Phase(q, theta) => {
                self.push_z(wires, w(q.get_index()), *theta)
            }
            Gate::Rx(q, theta) => self.push_x(wires, w(q.get_index()), *theta),
            Gate::Ry(q, theta) => {
                // Exact decomposition: Ry(theta) = S · Rx(theta) · Sdg (circuit order: Sdg, Rx(theta), S).
                let qidx = w(q.get_index());
                let p = normalize_phase(*theta);
                if !is_zero_phase(p) {
                    self.push_z(wires, qidx, -FRAC_PI_2);
                    self.push_x(wires, qidx, p);
                    self.push_z(wires, qidx, FRAC_PI_2);
                }
            }
            Gate::Cx { control, target } => {
                self.push_cx(wires, w(control.get_index()), w(target.get_index()));
            }
            Gate::Cz { control, target } => {
                self.push_cz(wires, w(control.get_index()), w(target.get_index()));
            }
            Gate::Swap(a, b) => {
                wires.swap(w(a.get_index()), w(b.get_index()));
            }
            Gate::CPhase {
                control,
                target,
                angle,
            } => {
                self.push_cphase(wires, w(control.get_index()), w(target.get_index()), *angle);
            }
            Gate::Ccx {
                control_a,
                control_b,
                target,
            } => {
                // Exact 6-CNOT Clifford+T Toffoli decomposition.
                let a = w(control_a.get_index());
                let b = w(control_b.get_index());
                let t = w(target.get_index());
                self.push_h(wires, t);
                self.push_cx(wires, b, t);
                self.push_z(wires, t, -FRAC_PI_4);
                self.push_cx(wires, a, t);
                self.push_z(wires, t, FRAC_PI_4);
                self.push_cx(wires, b, t);
                self.push_z(wires, t, -FRAC_PI_4);
                self.push_cx(wires, a, t);
                self.push_z(wires, b, FRAC_PI_4);
                self.push_z(wires, t, FRAC_PI_4);
                self.push_h(wires, t);
                self.push_cx(wires, a, b);
                self.push_z(wires, a, FRAC_PI_4);
                self.push_z(wires, b, -FRAC_PI_4);
                self.push_cx(wires, a, b);
            }
            other => {
                return Err(format!(
                    "Gate {:?} cannot be lowered directly to a ZX-diagram",
                    other
                ));
            }
        }
        Ok(())
    }
}

impl Default for ZxGraph {
    /// Creates an empty default `ZxGraph`.
    ///
    /// @return Empty `ZxGraph`.
    fn default() -> Self {
        Self::new()
    }
}

/// Verifies equivalence of `c1` and `c2` purely via ZX-calculus miter simplification.
///
/// Works for arbitrary unitary Clifford and non-Clifford circuits well beyond the 22-qubit
/// statevector limit (including 64+ qubit IQP and SABRE-routed hardware circuits).
///
/// @param c1 Reference logical `Circuit`.
/// @param c2 Candidate (optimized or SABRE-routed) `Circuit`.
/// @param final_layout Optional logical-to-physical qubit permutation $\pi$.
/// @return `Ok(SymbolicVerificationReport)` or `Err(String)` if dynamic/non-unitary.
pub fn verify_zx_equivalence(
    c1: &Circuit,
    c2: &Circuit,
    final_layout: Option<&[usize]>,
) -> Result<SymbolicVerificationReport, String> {
    if final_layout.is_none() && c1.get_num_qubits() != c2.get_num_qubits() {
        return Ok(SymbolicVerificationReport {
            status: SymbolicEquivalence::ProvenNotEquivalent,
            method: "zx_calculus".to_string(),
            num_qubits: c1.get_num_qubits().max(c2.get_num_qubits()),
            initial_spiders: 0,
            final_spiders: 0,
            rewrites_applied: 0,
        });
    }

    let mut miter = ZxGraph::from_miter(c1, c2, final_layout)?;
    let num_qubits = miter.get_num_qubits();
    let initial_spiders = miter.get_num_spiders();
    let rewrites_applied = miter.simplify();
    let final_spiders = miter.get_num_spiders();

    let status = if miter.is_identity() {
        SymbolicEquivalence::ProvenEquivalent
    } else if miter.has_decoupled_non_identity_witness() {
        SymbolicEquivalence::ProvenNotEquivalent
    } else {
        SymbolicEquivalence::Inconclusive
    };

    Ok(SymbolicVerificationReport {
        status,
        method: "zx_calculus".to_string(),
        num_qubits,
        initial_spiders,
        final_spiders,
        rewrites_applied,
    })
}

/// Unified symbolic equivalence verifier selecting complete CHP RREF for Clifford circuits
/// and confluent ZX-calculus rewriting for non-Clifford circuits.
///
/// @param c1 Reference logical `Circuit`.
/// @param c2 Candidate (optimized or SABRE-routed) `Circuit`.
/// @param final_layout Optional logical-to-physical qubit permutation $\pi$.
/// @return `Ok(SymbolicVerificationReport)` or `Err(String)` if dynamic/non-unitary.
pub fn verify_symbolic_equivalence(
    c1: &Circuit,
    c2: &Circuit,
    final_layout: Option<&[usize]>,
) -> Result<SymbolicVerificationReport, String> {
    if c1.is_dynamic() || c2.is_dynamic() {
        return Err(
            "Symbolic equivalence verification requires static unitary circuits".to_string(),
        );
    }
    if c1.is_noisy() || c2.is_noisy() {
        return Err(
            "Symbolic equivalence verification requires unitary (noise-free) circuits".to_string(),
        );
    }

    if is_clifford_circuit(c1) && is_clifford_circuit(c2) {
        let eq = verify_clifford_equivalence(c1, c2, final_layout)?;
        let status = if eq {
            SymbolicEquivalence::ProvenEquivalent
        } else {
            SymbolicEquivalence::ProvenNotEquivalent
        };
        return Ok(SymbolicVerificationReport {
            status,
            method: "chp_stabilizer".to_string(),
            num_qubits: c1.get_num_qubits().max(c2.get_num_qubits()),
            initial_spiders: 0,
            final_spiders: 0,
            rewrites_applied: 0,
        });
    }

    verify_zx_equivalence(c1, c2, final_layout)
}

/// Validates that `circuit` is static and unitary, lowering opaque `UnitaryMatrix` / `StatePrep`
/// blocks to elementary gates only when present.
///
/// @param circuit Input IR `Circuit`.
/// @return Ready-to-lower `Circuit` or `Err(String)`.
fn prepare_unitary_for_zx(circuit: &Circuit) -> Result<Circuit, String> {
    if circuit.is_dynamic() {
        return Err("ZX-calculus requires static unitary circuits without mid-circuit control flow".to_string());
    }
    if circuit.is_noisy() {
        return Err("ZX-calculus requires unitary circuits without Kraus channels or DensityPrep".to_string());
    }
    let has_opaque = circuit
        .get_gates()
        .iter()
        .any(|g| matches!(g, Gate::UnitaryMatrix { .. } | Gate::StatePrep { .. }));
    if has_opaque {
        lower_to_elementary(circuit)
    } else {
        Ok(circuit.clone())
    }
}

/// Normalizes a spider phase modulo $2\pi$ into $[0, 2\pi)$, snapping multiples of $\pi/4$ cleanly.
///
/// @param theta Raw phase angle in radians.
/// @return Normalized phase in `[0.0, 2*PI)`.
pub fn normalize_phase(theta: f64) -> f64 {
    let mut p = theta.rem_euclid(2.0 * PI);
    if (2.0 * PI - p).abs() <= PHASE_EPSILON || p.abs() <= PHASE_EPSILON {
        return 0.0;
    }
    let eighth = p / FRAC_PI_4;
    let nearest = eighth.round();
    if (eighth - nearest).abs() * FRAC_PI_4 <= PHASE_EPSILON {
        let k = (nearest as i64).rem_euclid(8) as usize;
        p = (k as f64) * FRAC_PI_4;
    }
    if (2.0 * PI - p).abs() <= PHASE_EPSILON {
        0.0
    } else {
        p
    }
}

/// Tests whether a normalized phase equals $0 \pmod{2\pi}$.
///
/// @param phase Normalized phase in $[0, 2\pi)$.
/// @return `true` iff `phase` is zero within tolerance.
#[inline]
fn is_zero_phase(phase: f64) -> bool {
    phase.abs() <= PHASE_EPSILON || (2.0 * PI - phase).abs() <= PHASE_EPSILON
}

/// Tests whether a normalized phase equals $\pi \pmod{2\pi}$.
///
/// @param phase Normalized phase in $[0, 2\pi)$.
/// @return `true` iff `phase` is $\pi$ within tolerance.
#[inline]
fn is_pi_phase(phase: f64) -> bool {
    (phase - PI).abs() <= PHASE_EPSILON
}

/// Tests whether a normalized phase is Pauli ($0$ or $\pi \pmod{2\pi}$).
///
/// @param phase Normalized phase in $[0, 2\pi)$.
/// @return `true` iff `phase` is $0$ or $\pi$.
#[inline]
fn is_pauli_phase(phase: f64) -> bool {
    is_zero_phase(phase) || is_pi_phase(phase)
}

/// Tests whether a normalized phase is proper Clifford ($\pm \pi/2 \pmod{2\pi}$).
///
/// @param phase Normalized phase in $[0, 2\pi)$.
/// @return `Some(+FRAC_PI_2)` for $\pi/2$, `Some(-FRAC_PI_2)` for $3\pi/2$, else `None`.
#[inline]
fn proper_clifford_phase(phase: f64) -> Option<f64> {
    if (phase - FRAC_PI_2).abs() <= PHASE_EPSILON {
        Some(FRAC_PI_2)
    } else if (phase - 3.0 * FRAC_PI_2).abs() <= PHASE_EPSILON {
        Some(-FRAC_PI_2)
    } else {
        None
    }
}
