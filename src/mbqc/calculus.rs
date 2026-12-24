//! Danos–Kashefi–Panangaden Measurement Calculus, NEMC standardization, and causal flow.
//!
//! Implements the four Measurement Calculus commands (`N`, `E`, `M`, `X`/`Z`),
//! definiteness checks (`D0`–`D3`), full rewrite-based standardization into
//! $N \to E \to M \to C$ normal form, universal $\{J(\alpha), \text{CNOT}\}$
//! gadgets with sequential pattern composition, and causal flow verification/synthesis
//! on open graphs $(G, I, O)$.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::graph, std::collections::{BTreeMap, BTreeSet, VecDeque}

use crate::ir::graph::Graph;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::f64::consts::PI;

/// Maximum rewrite iterations permitted during NEMC standardization.
const MAX_STANDARDIZATION_STEPS: usize = 10_000;

/// Atomic command in the Measurement Calculus.
///
/// Patterns store commands in execution order (index 0 runs first), while
/// algebraic notation reads right-to-left ($A_n \dots A_2 A_1$).
#[derive(Debug, Clone, PartialEq)]
pub enum Command {
    /// $N_i$: Prepare auxiliary qubit `qubit` in $|+\rangle$.
    Prep(usize),
    /// $E_{ij}$: Apply $CZ$ between `a` and `b` (canonicalized with `a < b`).
    Entangle(usize, usize),
    /// $t[M_i^\alpha]^s$: Measure `qubit` in $\{|+_{\alpha'}\rangle, |-_{\alpha'}\rangle\}$
    /// where $\alpha' = (-1)^s \alpha + t\pi$, $s = \bigoplus_{k \in s\_domain} s_k$,
    /// and $t = \bigoplus_{k \in t\_domain} s_k$.
    Measure {
        qubit: usize,
        angle: f64,
        s_domain: BTreeSet<usize>,
        t_domain: BTreeSet<usize>,
    },
    /// $X_i^s$: Dependent Pauli-X correction controlled by parity of `domain`.
    XCorrection {
        qubit: usize,
        domain: BTreeSet<usize>,
    },
    /// $Z_i^t$: Dependent Pauli-Z correction controlled by parity of `domain`.
    ZCorrection {
        qubit: usize,
        domain: BTreeSet<usize>,
    },
}

impl Command {
    /// Constructs a canonicalized `Command::Entangle(min, max)`.
    ///
    /// @param a First qubit index.
    /// @param b Second qubit index.
    /// @return `Command::Entangle` with smaller index first.
    pub fn entangle(a: usize, b: usize) -> Self {
        if a <= b {
            Command::Entangle(a, b)
        } else {
            Command::Entangle(b, a)
        }
    }

    /// Formats the command in standard Measurement Calculus notation.
    ///
    /// @return Concise string such as `"N_1"`, `"E_{0,1}"`, `"{0}[M_1^0.7854]^{0}"`, or `"X_2^{1}"`.
    pub fn format_calculus(&self) -> String {
        match self {
            Command::Prep(q) => format!("N_{}", q),
            Command::Entangle(a, b) => format!("E_{{{},{}}}", a, b),
            Command::Measure {
                qubit,
                angle,
                s_domain,
                t_domain,
            } => {
                let t_str = format_signal_set(t_domain);
                let s_str = format_signal_set(s_domain);
                match (t_domain.is_empty(), s_domain.is_empty()) {
                    (true, true) => format!("M_{}^{{{:.4}}}", qubit, angle),
                    (false, true) => format!("{{{}}}[M_{}^{{{:.4}}}]", t_str, qubit, angle),
                    (true, false) => format!("[M_{}^{{{:.4}}}]^{{{}}}", qubit, angle, s_str),
                    (false, false) => {
                        format!("{{{}}}[M_{}^{{{:.4}}}]^{{{}}}", t_str, qubit, angle, s_str)
                    }
                }
            }
            Command::XCorrection { qubit, domain } => {
                format!("X_{}^{{{}}}", qubit, format_signal_set(domain))
            }
            Command::ZCorrection { qubit, domain } => {
                format!("Z_{}^{{{}}}", qubit, format_signal_set(domain))
            }
        }
    }
}

/// Complete Measurement Calculus pattern over qubits `0..num_qubits` with inputs `I` and outputs `O`.
#[derive(Debug, Clone, PartialEq)]
pub struct Pattern {
    num_qubits: usize,
    inputs: Vec<usize>,
    outputs: Vec<usize>,
    commands: Vec<Command>,
}

impl Pattern {
    /// Constructs a new `Pattern` with ordered input and output qubit lists.
    ///
    /// @param num_qubits Total qubits in the pattern (`0..num_qubits`).
    /// @param inputs Ordered logical input qubit indices.
    /// @param outputs Ordered logical output qubit indices.
    /// @param commands Sequence of `Command`s in execution order (first command runs first).
    /// @return Immutable `Pattern`.
    pub fn new(
        num_qubits: usize,
        inputs: Vec<usize>,
        outputs: Vec<usize>,
        commands: Vec<Command>,
    ) -> Self {
        Self {
            num_qubits,
            inputs,
            outputs,
            commands,
        }
    }

    /// Constructs the 2-qubit MBQC pattern for the universal one-qubit gate $J(\alpha)$:
    /// $J(\alpha) = X_1^{s_0} M_0^{-\alpha} E_{01} N_1$.
    ///
    /// @param alpha Rotation angle $\alpha$ in radians ($J(0) = H$).
    /// @return Well-formed NEMC `Pattern` mapping qubit `0` to qubit `1`.
    pub fn j_gate(alpha: f64) -> Self {
        let mut s_dom = BTreeSet::new();
        s_dom.insert(0);
        Self::new(
            2,
            vec![0],
            vec![1],
            vec![
                Command::Prep(1),
                Command::entangle(0, 1),
                Command::Measure {
                    qubit: 0,
                    angle: -alpha,
                    s_domain: BTreeSet::new(),
                    t_domain: BTreeSet::new(),
                },
                Command::XCorrection {
                    qubit: 1,
                    domain: s_dom,
                },
            ],
        )
    }

    /// Constructs the 2-qubit MBQC Hadamard pattern $H = J(0) = X_1^{s_0} M_0^0 E_{01} N_1$.
    ///
    /// @return Well-formed NEMC Hadamard `Pattern`.
    pub fn hadamard() -> Self {
        Self::j_gate(0.0)
    }

    /// Constructs the 3-qubit MBQC phase gate pattern $P(\alpha) = J(0) \circ J(\alpha)$ in NEMC form.
    ///
    /// @param alpha Phase angle in radians.
    /// @return Standardized NEMC `Pattern` implementing $\operatorname{diag}(1, e^{i\alpha})$ up to global phase.
    pub fn phase_gate(alpha: f64) -> Result<Self, String> {
        let composed = Self::compose_serial(&Self::j_gate(alpha), &Self::hadamard())?;
        composed.standardize()
    }

    /// Constructs the 4-qubit MBQC CNOT pattern (control `0 -> 0`, target `1 -> 3`) in NEMC form.
    ///
    /// Built algebraically by wiring $H_t \cdot CZ_{0,2} \cdot H_t$ and standardizing into
    /// $Z_0^{s_1} Z_3^{s_1} X_3^{s_2} M_2^0 M_1^0 E_{23} E_{02} E_{12} N_3 N_2$.
    ///
    /// @return Standardized NEMC CNOT `Pattern`.
    pub fn cnot() -> Result<Self, String> {
        let mut s1 = BTreeSet::new();
        s1.insert(1);
        let mut s2 = BTreeSet::new();
        s2.insert(2);

        // Pre-standardization sequence: H(1->2), then CZ(0,2), then H(2->3).
        let raw = Self::new(
            4,
            vec![0, 1],
            vec![0, 3],
            vec![
                Command::Prep(2),
                Command::entangle(1, 2),
                Command::Measure {
                    qubit: 1,
                    angle: 0.0,
                    s_domain: BTreeSet::new(),
                    t_domain: BTreeSet::new(),
                },
                Command::XCorrection {
                    qubit: 2,
                    domain: s1,
                },
                Command::entangle(0, 2),
                Command::Prep(3),
                Command::entangle(2, 3),
                Command::Measure {
                    qubit: 2,
                    angle: 0.0,
                    s_domain: BTreeSet::new(),
                    t_domain: BTreeSet::new(),
                },
                Command::XCorrection {
                    qubit: 3,
                    domain: s2,
                },
            ],
        );
        raw.standardize()
    }

    /// Sequentially composes `first` followed by `second`, identifying `first.outputs[k]` with `second.inputs[k]`.
    ///
    /// Relabels all non-input qubits of `second` to fresh indices and appends `second`'s commands
    /// after `first`'s commands. Call `.standardize()` afterward to normalize into NEMC form.
    ///
    /// @param first Earlier pattern executed first.
    /// @param second Subsequent pattern whose input count matches `first`'s output count.
    /// @return Composed `Pattern` or `Err(String)` if interface arities differ.
    pub fn compose_serial(first: &Self, second: &Self) -> Result<Self, String> {
        if first.outputs.len() != second.inputs.len() {
            return Err(format!(
                "Cannot compose patterns: first has {} outputs, second expects {} inputs",
                first.outputs.len(),
                second.inputs.len()
            ));
        }

        let mut mapping: BTreeMap<usize, usize> = BTreeMap::new();
        for (&out_q, &in_q) in first.outputs.iter().zip(second.inputs.iter()) {
            mapping.insert(in_q, out_q);
        }
        let mut next_id = first.num_qubits;
        for q in 0..second.num_qubits {
            mapping.entry(q).or_insert_with(|| {
                let allocated = next_id;
                next_id += 1;
                allocated
            });
        }

        let mut commands = first.commands.clone();
        for cmd in &second.commands {
            commands.push(remap_command(cmd, &mapping));
        }
        let new_outputs = second.outputs.iter().map(|q| mapping[q]).collect();

        Ok(Self::new(next_id, first.inputs.clone(), new_outputs, commands))
    }

    /// Returns total qubit count.
    ///
    /// @return Number of qubits in the pattern.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the ordered logical input qubits.
    ///
    /// @return Input qubit slice.
    pub fn get_inputs(&self) -> &[usize] {
        &self.inputs
    }

    /// Returns the ordered logical output qubits.
    ///
    /// @return Output qubit slice.
    pub fn get_outputs(&self) -> &[usize] {
        &self.outputs
    }

    /// Returns the command sequence in execution order.
    ///
    /// @return Slice of `Command`.
    pub fn get_commands(&self) -> &[Command] {
        &self.commands
    }

    /// Checks whether the pattern is already in strict NEMC normal form ($N \to E \to M \to C$).
    ///
    /// @return `true` if command phases are monotonically non-decreasing.
    pub fn is_standardized(&self) -> bool {
        let mut max_phase = 0u8;
        for cmd in &self.commands {
            let phase = command_phase(cmd);
            if phase < max_phase {
                return false;
            }
            max_phase = phase;
        }
        true
    }

    /// Verifies all four Measurement Calculus definiteness conditions (`D0`, `D1`, `D2`, `D3`).
    ///
    /// - D0: No command depends on a qubit outcome before that qubit is measured.
    /// - D1: No command acts on a qubit after that qubit has been measured.
    /// - D2: No command acts on an unprepared qubit unless it is an input qubit.
    /// - D3: Exactly the non-output qubits ($V \setminus O$) are measured.
    ///
    /// @return `Ok(())` if well-formed, or `Err(String)` naming the violated condition.
    pub fn check_well_formed(&self) -> Result<(), String> {
        let mut prepared: BTreeSet<usize> = self.inputs.iter().copied().collect();
        let mut measured: BTreeSet<usize> = BTreeSet::new();

        for (step, cmd) in self.commands.iter().enumerate() {
            match cmd {
                Command::Prep(q) => {
                    if *q >= self.num_qubits {
                        return Err(format!("Step {}: Prep qubit {} out of bounds", step, q));
                    }
                    if prepared.contains(q) {
                        return Err(format!("D2 violation at step {}: qubit {} prepared twice", step, q));
                    }
                    prepared.insert(*q);
                }
                Command::Entangle(a, b) => {
                    if a == b {
                        return Err(format!("Step {}: Cannot entangle qubit {} with itself", step, a));
                    }
                    for &q in &[a, b] {
                        if !prepared.contains(q) {
                            return Err(format!("D2 violation at step {}: Entangle uses unprepared qubit {}", step, q));
                        }
                        if measured.contains(q) {
                            return Err(format!("D1 violation at step {}: Entangle acts on already-measured qubit {}", step, q));
                        }
                    }
                }
                Command::Measure {
                    qubit,
                    s_domain,
                    t_domain,
                    ..
                } => {
                    if !prepared.contains(qubit) {
                        return Err(format!("D2 violation at step {}: Measure on unprepared qubit {}", step, qubit));
                    }
                    if measured.contains(qubit) {
                        return Err(format!("D1 violation at step {}: qubit {} measured twice", step, qubit));
                    }
                    for &dep in s_domain.iter().chain(t_domain.iter()) {
                        if !measured.contains(&dep) {
                            return Err(format!(
                                "D0 violation at step {}: Measure on qubit {} depends on unmeasured qubit {}",
                                step, qubit, dep
                            ));
                        }
                    }
                    measured.insert(*qubit);
                }
                Command::XCorrection { qubit, domain } | Command::ZCorrection { qubit, domain } => {
                    if !prepared.contains(qubit) {
                        return Err(format!("D2 violation at step {}: Correction on unprepared qubit {}", step, qubit));
                    }
                    if measured.contains(qubit) {
                        return Err(format!("D1 violation at step {}: Correction acts on already-measured qubit {}", step, qubit));
                    }
                    for &dep in domain {
                        if !measured.contains(&dep) {
                            return Err(format!(
                                "D0 violation at step {}: Correction on qubit {} depends on unmeasured qubit {}",
                                step, qubit, dep
                            ));
                        }
                    }
                }
            }
        }

        // D3: measured set must equal V \ O exactly.
        let outputs_set: BTreeSet<usize> = self.outputs.iter().copied().collect();
        for q in 0..self.num_qubits {
            let is_output = outputs_set.contains(&q);
            let is_measured = measured.contains(&q);
            if is_output && is_measured {
                return Err(format!("D3 violation: output qubit {} was measured", q));
            }
            if !is_output && !is_measured {
                return Err(format!("D3 violation: non-output qubit {} was never measured", q));
            }
        }
        Ok(())
    }

    /// Rewrites any well-formed pattern into canonical NEMC normal form ($N \to E \to M \to C$).
    ///
    /// Applies the Danos–Kashefi–Panangaden rewrite rules until convergence:
    /// - $E_{ij} X_i^s \Rightarrow X_i^s Z_j^s E_{ij}$ and $E_{ij} Z_i^s \Rightarrow Z_i^s E_{ij}$
    /// - $t[M_i^\alpha]^s X_i^r \Rightarrow t[M_i^\alpha]^{s \oplus r}$ and $t[M_i^\alpha]^s Z_i^r \Rightarrow (t \oplus r)[M_i^\alpha]^s$
    /// - Cancels duplicate $E_{ij} E_{ij}$ and merges same-qubit Pauli corrections modulo 2.
    ///
    /// @return Standardized NEMC `Pattern`, or `Err(String)` if pattern is not well-formed.
    pub fn standardize(&self) -> Result<Self, String> {
        self.check_well_formed()?;
        let mut cmds = self.commands.clone();

        for _ in 0..MAX_STANDARDIZATION_STEPS {
            let mut changed = false;

            // Remove empty-domain no-op corrections.
            let prev_len = cmds.len();
            cmds.retain(|c| !matches!(
                c,
                Command::XCorrection { domain, .. } | Command::ZCorrection { domain, .. } if domain.is_empty()
            ));
            if cmds.len() != prev_len {
                changed = true;
            }

            let mut i = 0usize;
            while i + 1 < cmds.len() {
                let left = cmds[i].clone();
                let right = cmds[i + 1].clone();
                // Execution order: `left` runs first, `right` runs immediately after (`right · left`).
                if let Some(replacement) = rewrite_adjacent_pair(&left, &right) {
                    cmds.splice(i..=(i + 1), replacement);
                    changed = true;
                    break;
                }
                i += 1;
            }

            if !changed {
                break;
            }
        }

        let normalized = Self::new(
            self.num_qubits,
            self.inputs.clone(),
            self.outputs.clone(),
            cmds,
        );
        normalized.check_well_formed()?;
        Ok(normalized)
    }

    /// Extracts the underlying resource `Graph` formed by all `Entangle` commands in the pattern.
    ///
    /// @return Undirected resource `Graph`.
    pub fn extract_resource_graph(&self) -> Result<Graph, String> {
        let edges: Vec<(usize, usize)> = self
            .commands
            .iter()
            .filter_map(|cmd| match cmd {
                Command::Entangle(a, b) => Some((*a, *b)),
                _ => None,
            })
            .collect();
        Graph::from_edges(self.num_qubits, &edges)
    }

    /// Renders the pattern in right-to-left Measurement Calculus notation (`C ... M ... E ... N`).
    ///
    /// @return Human-readable calculus expression string.
    pub fn format_calculus(&self) -> String {
        self.commands
            .iter()
            .rev()
            .map(Command::format_calculus)
            .collect::<Vec<String>>()
            .join(" ")
    }
}

/// Causal flow $(f, \prec)$ on an open graph $(G, I, O)$ guaranteeing strong determinism.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CausalFlow {
    flow_map: BTreeMap<usize, usize>,
    order: Vec<usize>,
}

impl CausalFlow {
    /// Constructs a `CausalFlow` from an explicit flow map $f : O^c \to I^c$ and topological order.
    ///
    /// @param flow_map Mapping from each non-output vertex $x$ to its successor $f(x)$.
    /// @param order Total ordering of vertices refining the flow partial order $\prec$.
    /// @return Immutable `CausalFlow`.
    pub fn new(flow_map: BTreeMap<usize, usize>, order: Vec<usize>) -> Self {
        Self { flow_map, order }
    }

    /// Returns a reference to the flow map $f : O^c \to I^c$.
    ///
    /// @return Reference to `BTreeMap<usize, usize>`.
    pub fn get_flow_map(&self) -> &BTreeMap<usize, usize> {
        &self.flow_map
    }

    /// Returns the measurement/execution vertex order slice.
    ///
    /// @return Ordered vertex indices.
    pub fn get_order(&self) -> &[usize] {
        &self.order
    }
}

/// Open graph $(G, I, O)$ coupling a resource graph with designated input and output vertices.
#[derive(Debug, Clone)]
pub struct OpenGraph {
    graph: Graph,
    inputs: BTreeSet<usize>,
    outputs: BTreeSet<usize>,
}

impl OpenGraph {
    /// Constructs a validated `OpenGraph`.
    ///
    /// @param graph Underlying undirected `Graph`.
    /// @param inputs Input vertex set $I \subseteq V$.
    /// @param outputs Output vertex set $O \subseteq V$.
    /// @return `Ok(OpenGraph)` or `Err(String)` if any index is out of bounds.
    pub fn new(
        graph: Graph,
        inputs: BTreeSet<usize>,
        outputs: BTreeSet<usize>,
    ) -> Result<Self, String> {
        let n = graph.get_num_vertices();
        for &v in inputs.iter().chain(outputs.iter()) {
            if v >= n {
                return Err(format!("Vertex {} out of bounds for graph with {} vertices", v, n));
            }
        }
        Ok(Self {
            graph,
            inputs,
            outputs,
        })
    }

    /// Returns a reference to the underlying `Graph`.
    ///
    /// @return Reference to `Graph`.
    pub fn get_graph(&self) -> &Graph {
        &self.graph
    }

    /// Verifies that `flow` satisfies all Danos–Kashefi causal flow conditions on $(G, I, O)$:
    /// 1. Domain of $f$ is $O^c$ and codomain is $I^c$.
    /// 2. For every $x \in O^c$, $(x, f(x)) \in E$.
    /// 3. For every $x \in O^c$, $x \prec f(x)$ in `flow.order`.
    /// 4. For every $x \in O^c$ and every $y \in N(f(x)) \setminus \{x\}$, $x \prec y$.
    ///
    /// @param flow Candidate `CausalFlow` to verify.
    /// @return `Ok(())` if valid, or `Err(String)` describing the violated flow axiom.
    pub fn verify_flow(&self, flow: &CausalFlow) -> Result<(), String> {
        let n = self.graph.get_num_vertices();
        let mut position = vec![None; n];
        for (pos, &v) in flow.order.iter().enumerate() {
            if v >= n {
                return Err(format!("Flow order contains invalid vertex {}", v));
            }
            position[v] = Some(pos);
        }
        for v in 0..n {
            if position[v].is_none() {
                return Err(format!("Flow order is missing vertex {}", v));
            }
        }

        for x in 0..n {
            if self.outputs.contains(&x) {
                continue;
            }
            let Some(&fx) = flow.flow_map.get(&x) else {
                return Err(format!("Flow map missing non-output vertex {}", x));
            };
            if self.inputs.contains(&fx) {
                return Err(format!("Flow target f({}) = {} cannot lie in input set I", x, fx));
            }
            if !self.graph.get_neighbors(x).contains(&fx) {
                return Err(format!("Flow edge ({}, {}) does not exist in graph", x, fx));
            }
            let pos_x = position[x].unwrap();
            let pos_fx = position[fx].unwrap();
            if pos_x >= pos_fx {
                return Err(format!("Flow order violation: {} must precede f({}) = {}", x, x, fx));
            }
            for &y in self.graph.get_neighbors(fx) {
                if y != x && pos_x >= position[y].unwrap() {
                    return Err(format!(
                        "Flow causality violation: {} must precede neighbor {} of f({}) = {}",
                        x, y, x, fx
                    ));
                }
            }
        }
        Ok(())
    }

    /// Synthesizes a valid causal flow on $(G, I, O)$ via Mhalla–Perdrix backward layer peeling.
    ///
    /// Works in polynomial time on any open graph admitting causal flow (linear chains,
    /// 2D cluster grids, BFK brickwork states, etc.).
    ///
    /// @return `Ok(CausalFlow)` if a causal flow exists, or `Err(String)` if no causal flow exists.
    pub fn find_flow(&self) -> Result<CausalFlow, String> {
        let n = self.graph.get_num_vertices();
        let mut corrected: BTreeSet<usize> = self.outputs.clone();
        let mut flow_map: BTreeMap<usize, usize> = BTreeMap::new();
        let mut reverse_layers: Vec<usize> = self.outputs.iter().copied().collect();

        loop {
            let mut newly_resolved = Vec::new();
            for v in 0..n {
                if corrected.contains(&v) {
                    continue;
                }
                // Find a candidate successor w in corrected \ I whose ONLY uncorrected neighbor is v.
                let mut chosen_w = None;
                for &w in self.graph.get_neighbors(v) {
                    if !corrected.contains(&w) || self.inputs.contains(&w) {
                        continue;
                    }
                    let uncorrected_neighbors: Vec<usize> = self
                        .graph
                        .get_neighbors(w)
                        .iter()
                        .copied()
                        .filter(|nbr| !corrected.contains(nbr))
                        .collect();
                    if uncorrected_neighbors.len() == 1 && uncorrected_neighbors[0] == v {
                        chosen_w = Some(w);
                        break;
                    }
                }
                if let Some(w) = chosen_w {
                    newly_resolved.push((v, w));
                }
            }

            if newly_resolved.is_empty() {
                break;
            }
            for (v, w) in newly_resolved {
                flow_map.insert(v, w);
                corrected.insert(v);
                reverse_layers.push(v);
            }
        }

        if corrected.len() != n {
            return Err(format!(
                "Open graph does not admit a causal flow (resolved {}/{} vertices)",
                corrected.len(),
                n
            ));
        }

        // Build exact topological order from flow precedence edges x -> f(x) and x -> y in N(f(x))\{x}.
        let order = compute_flow_topological_order(&self.graph, &flow_map, n)?;
        let flow = CausalFlow::new(flow_map, order);
        self.verify_flow(&flow)?;
        Ok(flow)
    }

    /// Compiles an open graph with causal flow and per-vertex measurement angles into a strongly deterministic NEMC `Pattern`.
    ///
    /// Implements the Danos–Kashefi Flow Theorem construction:
    /// prepares $V \setminus I$, entangles all edges of $G$, measures each $x \in O^c$ in flow order
    /// with $X$-correction on $f(x)$ and $Z$-corrections on $N(f(x)) \setminus \{x\}$, then standardizes
    /// into canonical NEMC form.
    ///
    /// @param flow Verified `CausalFlow` on this open graph.
    /// @param angles Map from each measured vertex $x \in O^c$ to its base XY-plane angle $\alpha_x$ (defaults to `0.0`).
    /// @return Strongly deterministic NEMC `Pattern`.
    pub fn compile_pattern(
        &self,
        flow: &CausalFlow,
        angles: &BTreeMap<usize, f64>,
    ) -> Result<Pattern, String> {
        self.verify_flow(flow)?;
        let n = self.graph.get_num_vertices();
        let mut commands = Vec::new();

        // 1. Prepare all non-input qubits.
        for q in 0..n {
            if !self.inputs.contains(&q) {
                commands.push(Command::Prep(q));
            }
        }
        // 2. Entangle all graph edges.
        for (u, v) in self.graph.get_edges() {
            commands.push(Command::entangle(u, v));
        }
        // 3. Measure non-output vertices in causal flow order with immediate X_{f(x)} and Z_{N(f(x))\{x}} corrections.
        for &x in flow.get_order() {
            if self.outputs.contains(&x) {
                continue;
            }
            let angle = angles.get(&x).copied().unwrap_or(0.0);
            commands.push(Command::Measure {
                qubit: x,
                angle,
                s_domain: BTreeSet::new(),
                t_domain: BTreeSet::new(),
            });
            let fx = flow.get_flow_map()[&x];
            let mut dom = BTreeSet::new();
            dom.insert(x);
            commands.push(Command::XCorrection {
                qubit: fx,
                domain: dom.clone(),
            });
            for &y in self.graph.get_neighbors(fx) {
                if y != x {
                    commands.push(Command::ZCorrection {
                        qubit: y,
                        domain: dom.clone(),
                    });
                }
            }
        }

        let raw = Pattern::new(
            n,
            self.inputs.iter().copied().collect(),
            self.outputs.iter().copied().collect(),
            commands,
        );
        raw.standardize()
    }
}

/// Computes a Kahn topological ordering satisfying all causal flow precedence constraints.
///
/// @param graph Underlying graph $G$.
/// @param flow_map Flow successor function $f$.
/// @param num_vertices Total vertex count $|V|$.
/// @return Topological vertex order or `Err(String)` if cyclic.
fn compute_flow_topological_order(
    graph: &Graph,
    flow_map: &BTreeMap<usize, usize>,
    num_vertices: usize,
) -> Result<Vec<usize>, String> {
    let mut adj: Vec<BTreeSet<usize>> = vec![BTreeSet::new(); num_vertices];
    let mut in_degree = vec![0usize; num_vertices];

    for (&x, &fx) in flow_map {
        if adj[x].insert(fx) {
            in_degree[fx] += 1;
        }
        for &y in graph.get_neighbors(fx) {
            if y != x && adj[x].insert(y) {
                in_degree[y] += 1;
            }
        }
    }

    let mut queue = VecDeque::new();
    for (v, &deg) in in_degree.iter().enumerate() {
        if deg == 0 {
            queue.push_back(v);
        }
    }
    let mut order = Vec::with_capacity(num_vertices);
    while let Some(u) = queue.pop_front() {
        order.push(u);
        for &v in &adj[u] {
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                queue.push_back(v);
            }
        }
    }
    if order.len() != num_vertices {
        return Err("Flow dependencies contain a cycle".to_string());
    }
    Ok(order)
}

/// Returns the NEMC normal-form phase index (`0=N, 1=E, 2=M, 3=C`).
///
/// @param cmd Measurement calculus command.
/// @return Phase index in `0..=3`.
fn command_phase(cmd: &Command) -> u8 {
    match cmd {
        Command::Prep(_) => 0,
        Command::Entangle(_, _) => 1,
        Command::Measure { .. } => 2,
        Command::XCorrection { .. } | Command::ZCorrection { .. } => 3,
    }
}

/// Attempts one Danos–Kashefi–Panangaden rewrite step on adjacent commands (`left` runs before `right`).
///
/// @param left Earlier command in execution order.
/// @param right Later command in execution order.
/// @return `Some(replacement)` if a rewrite applies, else `None`.
fn rewrite_adjacent_pair(left: &Command, right: &Command) -> Option<Vec<Command>> {
    // 1. Move Prep (N) earlier than any non-Prep command (well-formedness guarantees disjointness).
    if !matches!(left, Command::Prep(_)) && matches!(right, Command::Prep(_)) {
        return Some(vec![right.clone(), left.clone()]);
    }

    // 2. Cancel duplicate E_{ij} E_{ij} = I.
    if let (Command::Entangle(a1, b1), Command::Entangle(a2, b2)) = (left, right) {
        if a1 == a2 && b1 == b2 {
            return Some(Vec::new());
        }
        return None;
    }

    // 3. Push Entangle earlier than Measure (D1 guarantees E does not act on measured qubit).
    if matches!(left, Command::Measure { .. }) && matches!(right, Command::Entangle(_, _)) {
        return Some(vec![right.clone(), left.clone()]);
    }

    // 4. Push Entangle earlier than Pauli corrections:
    //    E_{ij} X_i^s => X_i^s Z_j^s E_{ij},  E_{ij} Z_i^s => Z_i^s E_{ij}.
    if let Command::Entangle(a, b) = right {
        match left {
            Command::XCorrection { qubit, domain } => {
                if qubit == a {
                    return Some(vec![
                        Command::entangle(*a, *b),
                        Command::XCorrection {
                            qubit: *a,
                            domain: domain.clone(),
                        },
                        Command::ZCorrection {
                            qubit: *b,
                            domain: domain.clone(),
                        },
                    ]);
                } else if qubit == b {
                    return Some(vec![
                        Command::entangle(*a, *b),
                        Command::XCorrection {
                            qubit: *b,
                            domain: domain.clone(),
                        },
                        Command::ZCorrection {
                            qubit: *a,
                            domain: domain.clone(),
                        },
                    ]);
                } else {
                    return Some(vec![right.clone(), left.clone()]);
                }
            }
            Command::ZCorrection { .. } => {
                return Some(vec![right.clone(), left.clone()]);
            }
            _ => {}
        }
    }

    // 5. Push Measure earlier than Pauli corrections (absorbing same-qubit corrections into angles).
    if let Command::Measure {
        qubit: mq,
        angle,
        s_domain,
        t_domain,
    } = right
    {
        match left {
            Command::XCorrection { qubit: cq, domain } => {
                if cq == mq {
                    return Some(vec![Command::Measure {
                        qubit: *mq,
                        angle: *angle,
                        s_domain: sym_diff(s_domain, domain),
                        t_domain: t_domain.clone(),
                    }]);
                }
                return Some(vec![right.clone(), left.clone()]);
            }
            Command::ZCorrection { qubit: cq, domain } => {
                if cq == mq {
                    return Some(vec![Command::Measure {
                        qubit: *mq,
                        angle: *angle,
                        s_domain: s_domain.clone(),
                        t_domain: sym_diff(t_domain, domain),
                    }]);
                }
                return Some(vec![right.clone(), left.clone()]);
            }
            _ => {}
        }
    }

    // 6. Merge same-qubit Pauli corrections (modulo 2 signal addition) and order X before Z on same qubit.
    match (left, right) {
        (
            Command::XCorrection {
                qubit: q1,
                domain: d1,
            },
            Command::XCorrection {
                qubit: q2,
                domain: d2,
            },
        ) if q1 == q2 => {
            let merged = sym_diff(d1, d2);
            if merged.is_empty() {
                return Some(Vec::new());
            }
            return Some(vec![Command::XCorrection {
                qubit: *q1,
                domain: merged,
            }]);
        }
        (
            Command::ZCorrection {
                qubit: q1,
                domain: d1,
            },
            Command::ZCorrection {
                qubit: q2,
                domain: d2,
            },
        ) if q1 == q2 => {
            let merged = sym_diff(d1, d2);
            if merged.is_empty() {
                return Some(Vec::new());
            }
            return Some(vec![Command::ZCorrection {
                qubit: *q1,
                domain: merged,
            }]);
        }
        _ => {}
    }

    None
}

/// Computes the symmetric difference $A \triangle B$ (addition modulo 2 of measurement signal domains).
///
/// @param lhs First signal set.
/// @param rhs Second signal set.
/// @return Symmetric difference set.
fn sym_diff(lhs: &BTreeSet<usize>, rhs: &BTreeSet<usize>) -> BTreeSet<usize> {
    lhs.symmetric_difference(rhs).copied().collect()
}

/// Relabels every qubit index and signal dependency inside `cmd` using `mapping`.
///
/// @param cmd Original command.
/// @param mapping Total map from old qubit indices to new qubit indices.
/// @return Remapped `Command`.
fn remap_command(cmd: &Command, mapping: &BTreeMap<usize, usize>) -> Command {
    match cmd {
        Command::Prep(q) => Command::Prep(mapping[q]),
        Command::Entangle(a, b) => Command::entangle(mapping[a], mapping[b]),
        Command::Measure {
            qubit,
            angle,
            s_domain,
            t_domain,
        } => Command::Measure {
            qubit: mapping[qubit],
            angle: *angle,
            s_domain: s_domain.iter().map(|d| mapping[d]).collect(),
            t_domain: t_domain.iter().map(|d| mapping[d]).collect(),
        },
        Command::XCorrection { qubit, domain } => Command::XCorrection {
            qubit: mapping[qubit],
            domain: domain.iter().map(|d| mapping[d]).collect(),
        },
        Command::ZCorrection { qubit, domain } => Command::ZCorrection {
            qubit: mapping[qubit],
            domain: domain.iter().map(|d| mapping[d]).collect(),
        },
    }
}

/// Formats a signal dependency set as `"0+1"` (or `""` if empty).
///
/// @param set Signal qubit indices.
/// @return Plus-joined index string.
fn format_signal_set(set: &BTreeSet<usize>) -> String {
    set.iter()
        .map(|q| q.to_string())
        .collect::<Vec<String>>()
        .join("+")
}

/// Normalizes an XY-plane measurement angle modulo $2\pi$ into $[0, 2\pi)$.
///
/// @param angle Angle in radians.
/// @return Wrapped angle in `[0, 2*PI)`.
pub fn wrap_angle(angle: f64) -> f64 {
    angle.rem_euclid(2.0 * PI)
}
