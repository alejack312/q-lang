//! Graph state synthesis and Pauli stabilizer verification for MBQC.
//!
//! Converts any undirected `Graph` $G = (V, E)$ into its graph-state preparation
//! circuit $|G\rangle = \prod_{(i,j)\in E} CZ_{ij}\,|+\rangle^{\otimes |V|}$,
//! constructs all $|V|$ canonical stabilizer generators $K_u = X_u \bigotimes_{v \in N(u)} Z_v$,
//! and verifies exact stabilizer eigenvalues $\langle G | K_u | G \rangle = +1$.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, ir::graph, simulator::complex, simulator::statevector

use crate::ir::circuit::{Circuit, Gate, QubitId, Readout, ReadoutKind};
use crate::ir::graph::Graph;
use crate::simulator::complex::Complex;
use crate::simulator::statevector::Statevector;
use std::fmt;

/// Single-qubit Pauli operator $I, X, Y, Z$.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PauliOp {
    I,
    X,
    Y,
    Z,
}

/// Tensor-product Pauli string acting on an $n$-qubit register.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PauliString {
    operators: Vec<PauliOp>,
}

impl PauliString {
    /// Constructs a Pauli string from an ordered per-qubit operator vector.
    ///
    /// @param operators Slice of `PauliOp` with length equal to the qubit count.
    /// @return Immutable `PauliString`.
    pub fn new(operators: Vec<PauliOp>) -> Self {
        Self { operators }
    }

    /// Returns an immutable slice of the per-qubit Pauli operators.
    ///
    /// @return Slice of `PauliOp`.
    pub fn get_operators(&self) -> &[PauliOp] {
        &self.operators
    }

    /// Formats the non-identity terms as a compact label such as `"X0 Z1 Z3"`.
    ///
    /// @return Human-readable Pauli generator notation.
    pub fn to_compact_label(&self) -> String {
        let terms: Vec<String> = self
            .operators
            .iter()
            .enumerate()
            .filter_map(|(idx, op)| match op {
                PauliOp::I => None,
                PauliOp::X => Some(format!("X{}", idx)),
                PauliOp::Y => Some(format!("Y{}", idx)),
                PauliOp::Z => Some(format!("Z{}", idx)),
            })
            .collect();
        if terms.is_empty() {
            "I".to_string()
        } else {
            terms.join(" ")
        }
    }

    /// Computes exact expectation value $\langle \psi | P | \psi \rangle$ on `state`.
    ///
    /// Because every tensor-product Pauli string is Hermitian with eigenvalues $\pm 1$,
    /// the expectation value is strictly real and lies in $[-1, +1]$.
    ///
    /// @param state Normalized `Statevector` of matching qubit count.
    /// @return `Ok(expectation)` in `[-1.0, 1.0]`, or `Err(String)` on width mismatch.
    pub fn expectation_value(&self, state: &Statevector) -> Result<f64, String> {
        if self.operators.len() != state.get_num_qubits() {
            return Err(format!(
                "PauliString width {} does not match statevector width {}",
                self.operators.len(),
                state.get_num_qubits()
            ));
        }
        let amps = state.get_amplitudes();
        let mut flip_mask = 0usize;
        let mut z_mask = 0usize;
        let mut y_mask = 0usize;
        let mut y_count = 0usize;

        for (bit, &op) in self.operators.iter().enumerate() {
            let mask = 1usize << bit;
            match op {
                PauliOp::I => {}
                PauliOp::X => flip_mask |= mask,
                PauliOp::Y => {
                    flip_mask |= mask;
                    y_mask |= mask;
                    y_count += 1;
                }
                PauliOp::Z => z_mask |= mask,
            }
        }

        // Factor i^{y_count} for Y = i X Z convention: Y|0> = i|1>, Y|1> = -i|0>.
        let mut acc = Complex::ZERO;
        for (ket_idx, &ket_amp) in amps.iter().enumerate() {
            if ket_amp == Complex::ZERO {
                continue;
            }
            let target_idx = ket_idx ^ flip_mask;
            // Count negative signs from Z acting on |1> and Y acting on |1>.
            let z_ones = (ket_idx & z_mask).count_ones();
            let y_ones = (ket_idx & y_mask).count_ones();
            let neg_sign = ((z_ones + y_ones) % 2) == 1;
            let phase = match y_count % 4 {
                0 => Complex::ONE,
                1 => Complex::I,
                2 => Complex::new(-1.0, 0.0),
                _ => Complex::new(0.0, -1.0),
            };
            let signed_phase = if neg_sign {
                phase.scale(-1.0)
            } else {
                phase
            };
            let bra_amp = amps[target_idx].conj();
            acc += bra_amp * signed_phase * ket_amp;
        }
        Ok(acc.get_re())
    }
}

impl fmt::Display for PauliString {
    /// Displays the Pauli string in compact `X0 Z1 ...` format.
    ///
    /// @param f Formatter sink.
    /// @return Formatting result.
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.to_compact_label())
    }
}

/// Synthesizes the canonical graph state $|G\rangle = \prod_{(u,v)\in E} CZ_{uv} |+\rangle^{\otimes |V|}$
/// onto a fresh qubit register inside `circuit`.
///
/// @param circuit Target IR `Circuit`.
/// @param graph Undirected `Graph` specifying entanglement edges.
/// @return Allocated register `Vec<QubitId>` corresponding to vertices `0..|V|`.
pub fn emit_graph_state_into(circuit: &mut Circuit, graph: &Graph) -> Vec<QubitId> {
    let reg = circuit.allocate_register(graph.get_num_vertices());
    for &q in &reg {
        circuit.push_gate(Gate::H(q));
    }
    for (u, v) in graph.get_edges() {
        circuit.push_gate(Gate::Cz {
            control: reg[u],
            target: reg[v],
        });
    }
    reg
}

/// Builds a standalone `Circuit` preparing the graph state $|G\rangle$ with a measurement readout.
///
/// @param name Logical circuit name.
/// @param graph Underlying graph topology.
/// @return Compiled `Circuit` preparing $|G\rangle$.
pub fn build_graph_state_circuit(name: impl Into<String>, graph: &Graph) -> Circuit {
    let mut circuit = Circuit::new(name);
    let reg = emit_graph_state_into(&mut circuit, graph);
    circuit.push_readout(Readout::new("graph_state", reg, ReadoutKind::Bitstring));
    circuit
}

/// Generates the $|V|$ canonical stabilizer generators $K_u = X_u \bigotimes_{v \in N(u)} Z_v$ for `graph`.
///
/// @param graph Undirected graph $G = (V, E)$.
/// @return Vector of $|V|$ `PauliString` stabilizer generators indexed by vertex $u$.
pub fn stabilizer_generators(graph: &Graph) -> Vec<PauliString> {
    let n = graph.get_num_vertices();
    let mut generators = Vec::with_capacity(n);
    for u in 0..n {
        let mut ops = vec![PauliOp::I; n];
        ops[u] = PauliOp::X;
        for &neighbor in graph.get_neighbors(u) {
            ops[neighbor] = PauliOp::Z;
        }
        generators.push(PauliString::new(ops));
    }
    generators
}

/// Verifies that `state` is stabilized by all $|V|$ graph-state generators of `graph` ($\langle K_u \rangle = +1$).
///
/// @param graph Target graph $G$.
/// @param state Simulated `Statevector` to check.
/// @param tolerance Maximum allowed deviation $|1 - \langle K_u \rangle|$.
/// @return `Ok(expectations)` vector if all generators pass, or `Err(String)` naming the failing generator.
pub fn verify_graph_state_stabilizers(
    graph: &Graph,
    state: &Statevector,
    tolerance: f64,
) -> Result<Vec<f64>, String> {
    let generators = stabilizer_generators(graph);
    let mut expectations = Vec::with_capacity(generators.len());
    for (u, gen) in generators.iter().enumerate() {
        let exp_val = gen.expectation_value(state)?;
        if (exp_val - 1.0).abs() > tolerance {
            return Err(format!(
                "Stabilizer generator K_{} ({}) failed: expected +1.0, got {:.10}",
                u, gen, exp_val
            ));
        }
        expectations.push(exp_val);
    }
    Ok(expectations)
}
