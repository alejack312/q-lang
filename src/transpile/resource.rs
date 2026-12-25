//! Honest quantum resource estimator and Abstraction Cliff hazard detector.
//!
//! Computes exact gate counts, T-count, Toffoli count, full circuit depth,
//! two-qubit entangling depth, opaque unitary block counts, NISQ success
//! probability estimates, and explicit diagnostic warnings whenever a program
//! hides exponential synthesis cost or exceeds NISQ coherence budgets.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, transpile::target

use crate::ir::circuit::{Circuit, Gate};
use crate::transpile::target::HardwareTarget;

/// Minimum opaque unitary arity triggering an exponential Abstraction Cliff warning.
const ABSTRACTION_CLIFF_QUBIT_THRESHOLD: usize = 3;

/// NISQ success probability threshold below which a fidelity hazard warning is emitted.
const NISQ_FIDELITY_WARNING_THRESHOLD: f64 = 0.5;

/// Routing overhead multiplier above which a SWAP inflation warning is emitted.
const SWAP_OVERHEAD_WARNING_RATIO: f64 = 2.0;

/// Exact hardware resource metrics and Abstraction Cliff warnings for a `Circuit`.
#[derive(Debug, Clone, PartialEq)]
pub struct ResourceEstimate {
    logical_qubits: usize,
    total_gates: usize,
    single_qubit_gates: usize,
    two_qubit_gates: usize,
    t_count: usize,
    toffoli_count: usize,
    circuit_depth: usize,
    two_qubit_depth: usize,
    opaque_unitary_count: usize,
    max_opaque_unitary_qubits: usize,
    estimated_success_probability: f64,
    warnings: Vec<String>,
}

impl ResourceEstimate {
    /// Returns the number of qubits allocated in the analyzed circuit.
    ///
    /// @return Qubit count.
    pub fn get_logical_qubits(&self) -> usize {
        self.logical_qubits
    }

    /// Returns total gate count across all instructions.
    ///
    /// @return Total gates.
    pub fn get_total_gates(&self) -> usize {
        self.total_gates
    }

    /// Returns count of single-qubit unitary instructions.
    ///
    /// @return Single-qubit gate count.
    pub fn get_single_qubit_gates(&self) -> usize {
        self.single_qubit_gates
    }

    /// Returns count of two-qubit entangling instructions (`Cx`, `Cz`, `Swap`, `CPhase`).
    ///
    /// @return Two-qubit gate count.
    pub fn get_two_qubit_gates(&self) -> usize {
        self.two_qubit_gates
    }

    /// Returns the non-Clifford $T$-gate count (`T` + `Tdg`).
    ///
    /// @return Explicit $T$-count.
    pub fn get_t_count(&self) -> usize {
        self.t_count
    }

    /// Returns the count of explicit `Ccx` (Toffoli) gates.
    ///
    /// @return Toffoli gate count.
    pub fn get_toffoli_count(&self) -> usize {
        self.toffoli_count
    }

    /// Returns full circuit depth in gate layers.
    ///
    /// @return Total circuit depth.
    pub fn get_circuit_depth(&self) -> usize {
        self.circuit_depth
    }

    /// Returns circuit depth counting only two-qubit and multi-qubit entangling layers.
    ///
    /// @return Entangling circuit depth.
    pub fn get_two_qubit_depth(&self) -> usize {
        self.two_qubit_depth
    }

    /// Returns the count of unsynthesized opaque blocks (`UnitaryMatrix` and `StatePrep`).
    ///
    /// @return Opaque block count.
    pub fn get_opaque_unitary_count(&self) -> usize {
        self.opaque_unitary_count
    }

    /// Returns the largest qubit arity among all opaque blocks (0 if none exist).
    ///
    /// @return Maximum opaque block qubit count.
    pub fn get_max_opaque_unitary_qubits(&self) -> usize {
        self.max_opaque_unitary_qubits
    }

    /// Returns the estimated NISQ circuit success probability $(1-p_{1q})^{N_{1q}}(1-p_{2q})^{N_{2q}}(1-p_{\text{ro}})^n$.
    ///
    /// @return Estimated success probability in `[0.0, 1.0]`.
    pub fn get_estimated_success_probability(&self) -> f64 {
        self.estimated_success_probability
    }

    /// Returns diagnostic Abstraction Cliff, NISQ fidelity, and routing overhead warnings.
    ///
    /// @return Slice of human-readable warning strings.
    pub fn get_warnings(&self) -> &[String] {
        &self.warnings
    }

    /// Serializes this resource estimate into a compact JSON object string.
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        let warnings_json: Vec<String> = self
            .warnings
            .iter()
            .map(|w| format!("\"{}\"", escape_json(w)))
            .collect();
        format!(
            "{{\"logicalQubits\":{},\"totalGates\":{},\"singleQubitGates\":{},\"twoQubitGates\":{},\"tCount\":{},\"toffoliCount\":{},\"circuitDepth\":{},\"twoQubitDepth\":{},\"opaqueUnitaryCount\":{},\"maxOpaqueUnitaryQubits\":{},\"estimatedSuccessProbability\":{:.10},\"warnings\":[{}]}}",
            self.logical_qubits,
            self.total_gates,
            self.single_qubit_gates,
            self.two_qubit_gates,
            self.t_count,
            self.toffoli_count,
            self.circuit_depth,
            self.two_qubit_depth,
            self.opaque_unitary_count,
            self.max_opaque_unitary_qubits,
            self.estimated_success_probability,
            warnings_json.join(",")
        )
    }
}

/// Evaluates honest hardware resource metrics and Abstraction Cliff warnings for `circuit` on `target`.
///
/// @param circuit Core Quantum IR `Circuit` (either pre-synthesis or post-transpilation).
/// @param target Physical `HardwareTarget` supplying error rates and qubit capacity.
/// @param pre_routing_two_qubit_gates Optional pre-routing 2-qubit gate count for SWAP overhead checks.
/// @return Computed `ResourceEstimate`.
pub fn estimate_resources(
    circuit: &Circuit,
    target: &HardwareTarget,
    pre_routing_two_qubit_gates: Option<usize>,
) -> ResourceEstimate {
    let logical_qubits = circuit.get_num_qubits();
    let total_gates = circuit.get_gates().len();
    let mut single_qubit_gates = 0usize;
    let mut two_qubit_gates = 0usize;
    let mut t_count = 0usize;
    let mut toffoli_count = 0usize;
    let mut opaque_unitary_count = 0usize;
    let mut max_opaque_unitary_qubits = 0usize;

    let mut layer_2q = vec![0usize; logical_qubits];
    let mut two_qubit_depth = 0usize;

    for gate in circuit.get_gates() {
        match gate {
            Gate::H(_)
            | Gate::X(_)
            | Gate::Y(_)
            | Gate::Z(_)
            | Gate::S(_)
            | Gate::Sdg(_)
            | Gate::Rx(_, _)
            | Gate::Ry(_, _)
            | Gate::Rz(_, _)
            | Gate::Phase(_, _)
            | Gate::RxParam(_, _)
            | Gate::RyParam(_, _)
            | Gate::RzParam(_, _)
            | Gate::PhaseParam(_, _) => {
                single_qubit_gates += 1;
            }
            Gate::T(_) | Gate::Tdg(_) => {
                single_qubit_gates += 1;
                t_count += 1;
            }
            Gate::Cx { .. }
            | Gate::Cz { .. }
            | Gate::Swap(_, _)
            | Gate::CPhase { .. }
            | Gate::CPhaseParam { .. } => {
                two_qubit_gates += 1;
                advance_entangling_depth(gate, &mut layer_2q, &mut two_qubit_depth);
            }
            Gate::Ccx { .. } => {
                toffoli_count += 1;
                advance_entangling_depth(gate, &mut layer_2q, &mut two_qubit_depth);
            }
            Gate::StatePrep { qubits, .. } | Gate::UnitaryMatrix { qubits, .. } => {
                opaque_unitary_count += 1;
                if qubits.len() > max_opaque_unitary_qubits {
                    max_opaque_unitary_qubits = qubits.len();
                }
                advance_entangling_depth(gate, &mut layer_2q, &mut two_qubit_depth);
            }
            Gate::Channel { .. } | Gate::DensityPrep { .. } => {}
        }
    }

    let circuit_depth = circuit.compute_depth();

    let p1 = target.get_single_qubit_error_rate();
    let p2 = target.get_two_qubit_error_rate();
    let pro = target.get_readout_error_rate();
    // Account for unlowered Toffoli gates (6 CNOTs, 9 single-qubit gates each) in honest fidelity.
    let effective_1q = single_qubit_gates + toffoli_count * 9;
    let effective_2q = two_qubit_gates + toffoli_count * 6;
    let estimated_success_probability = ((1.0 - p1).powf(effective_1q as f64)
        * (1.0 - p2).powf(effective_2q as f64)
        * (1.0 - pro).powf(logical_qubits as f64))
    .clamp(0.0, 1.0);

    let mut warnings = Vec::new();
    if max_opaque_unitary_qubits >= ABSTRACTION_CLIFF_QUBIT_THRESHOLD {
        let approx_cost = 1usize.checked_shl((2 * max_opaque_unitary_qubits) as u32);
        let cost_hint = match approx_cost {
            Some(c) => format!("~{}", c),
            None => format!("4^{}", max_opaque_unitary_qubits),
        };
        warnings.push(format!(
            "Abstraction Cliff: {} opaque unitary/state-prep block(s) up to {} qubits; exact synthesis requires O(4^k) ({} elementary gates) and actual NISQ fidelity will be much lower than pre-synthesis estimates.",
            opaque_unitary_count, max_opaque_unitary_qubits, cost_hint
        ));
    } else if opaque_unitary_count > 0 {
        warnings.push(format!(
            "Unsynthesized blocks: {} opaque unitary/state-prep block(s) (max {} qubits) require `qlang transpile` before hardware execution.",
            opaque_unitary_count, max_opaque_unitary_qubits
        ));
    }

    if logical_qubits > target.get_num_qubits() {
        warnings.push(format!(
            "Target capacity exceeded: circuit requires {} qubits, but '{}' provides only {} physical qubits.",
            logical_qubits,
            target.get_name(),
            target.get_num_qubits()
        ));
    }

    if estimated_success_probability < NISQ_FIDELITY_WARNING_THRESHOLD {
        warnings.push(format!(
            "NISQ fidelity hazard: estimated success probability is {:.2}% (< 50%) on '{}' (1q={}, 2q={}, depth_2q={}).",
            estimated_success_probability * 100.0,
            target.get_name(),
            single_qubit_gates,
            two_qubit_gates,
            two_qubit_depth
        ));
    }

    if let Some(before_2q) = pre_routing_two_qubit_gates {
        if before_2q > 0
            && (two_qubit_gates as f64) > SWAP_OVERHEAD_WARNING_RATIO * (before_2q as f64)
        {
            let ratio = (two_qubit_gates as f64) / (before_2q as f64);
            warnings.push(format!(
                "Routing overhead hazard: SWAP routing increased 2-qubit gate count by {:.2}x ({} -> {}) on '{}'.",
                ratio,
                before_2q,
                two_qubit_gates,
                target.get_name()
            ));
        }
    }

    ResourceEstimate {
        logical_qubits,
        total_gates,
        single_qubit_gates,
        two_qubit_gates,
        t_count,
        toffoli_count,
        circuit_depth,
        two_qubit_depth,
        opaque_unitary_count,
        max_opaque_unitary_qubits,
        estimated_success_probability,
        warnings,
    }
}

/// Updates the per-qubit entangling layer depths for a multi-qubit gate.
///
/// @param gate Multi-qubit gate instruction.
/// @param layer_2q Per-qubit entangling layer counters (mutated in-place).
/// @param max_depth Running maximum entangling depth (mutated in-place).
fn advance_entangling_depth(gate: &Gate, layer_2q: &mut [usize], max_depth: &mut usize) {
    let qubits = gate.get_qubits();
    let start = qubits
        .iter()
        .filter_map(|q| layer_2q.get(q.get_index()).copied())
        .max()
        .unwrap_or(0);
    let next = start + 1;
    for q in qubits {
        if let Some(slot) = layer_2q.get_mut(q.get_index()) {
            *slot = next;
        }
    }
    if next > *max_depth {
        *max_depth = next;
    }
}

/// Escapes special characters for embedding inside a JSON string literal.
///
/// @param raw Unescaped string slice.
/// @return JSON-safe string.
fn escape_json(raw: &str) -> String {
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
