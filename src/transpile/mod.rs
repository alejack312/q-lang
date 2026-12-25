//! Hardware-aware transpilation pipeline combining unitary synthesis, SABRE routing, and resource estimation.
//!
//! Orchestrates end-to-end lowering of high-level Core Quantum IR circuits onto realistic physical
//! quantum processors:
//! 1. Exact unitary & state-prep synthesis (`synthesize::lower_to_elementary`)
//! 2. Pre-routing algebraic optimization (`optimize::passes::optimize_circuit`)
//! 3. Bidirectional SABRE SWAP routing onto `HardwareTarget::coupling_map` (`route`)
//! 4. Native gate basis translation and 1-qubit run fusion (`synthesize::translate_to_native_basis`)
//! 5. Honest hardware resource estimation and Abstraction Cliff diagnostics (`resource`)
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, optimize::passes, transpile::resource, transpile::route, transpile::synthesize, transpile::target

pub mod resource;
pub mod route;
pub mod synthesize;
pub mod target;

use crate::ir::circuit::{Circuit, Gate};
use crate::optimize::passes::optimize_circuit;
use crate::transpile::resource::{estimate_resources, ResourceEstimate};
use crate::transpile::route::{route_circuit_sabre, TranspileOutcome};
use crate::transpile::synthesize::{lower_to_elementary, translate_to_native_basis};
use crate::transpile::target::{HardwareTarget, NativeBasis};

/// Runs the full hardware-aware transpilation pipeline on `circuit` targeting `target`.
///
/// Guarantees:
/// - Zero opaque `UnitaryMatrix` or `StatePrep` blocks remain.
/// - Every 2-qubit gate acts strictly on an edge present in `target.get_coupling_map()`.
/// - Every gate belongs strictly to `target.get_basis()`.
/// - Semantic equivalence holds up to global phase under `outcome.get_final_layout()`.
///
/// @param circuit Input Core Quantum IR `Circuit` (purely unitary).
/// @param target Physical `HardwareTarget` describing coupling map, native basis, and error rates.
/// @return `Ok(TranspileOutcome)` or `Err(String)` if non-unitary or exceeding target capacity.
pub fn transpile_circuit(
    circuit: &Circuit,
    target: &HardwareTarget,
) -> Result<TranspileOutcome, String> {
    if circuit.is_dynamic() {
        return Err(
            "Static hardware transpilation cannot flatten dynamic mid-circuit measurement/control-flow ops; emit OpenQASM 3.0 directly or transpile unitary subcircuits".to_string(),
        );
    }

    // 1. Lower all opaque blocks (StatePrep, UnitaryMatrix) and composite gates to elementary IR.
    let elementary = lower_to_elementary(circuit)?;

    // 2. Simplify elementary gates before routing to minimize logical 2-qubit interactions.
    let pre_routed = optimize_circuit(&elementary).into_circuit();
    let pre_routing_2q = count_two_qubit_gates(&pre_routed);

    // 3. Route onto physical coupling map via bidirectional SABRE.
    let routed = route_circuit_sabre(&pre_routed, target)?;

    // 4. Lower inserted SWAPs and translate strictly into target native basis with 1q fusion.
    let native = translate_to_native_basis(&routed.circuit, target.get_basis())?;

    // 5. Apply basis-safe algebraic cleanup on Elementary circuits.
    let final_circuit = if target.get_basis() == NativeBasis::Elementary {
        optimize_circuit(&native).into_circuit()
    } else {
        native
    };

    // 6. Compute honest resource estimate including SWAP overhead and NISQ fidelity hazards.
    let resources: ResourceEstimate =
        estimate_resources(&final_circuit, target, Some(pre_routing_2q));

    Ok(TranspileOutcome::new(
        final_circuit,
        routed.initial_layout,
        routed.final_layout,
        routed.swaps_inserted,
        resources,
    ))
}

/// Counts two-qubit entangling gates (`Cx`, `Cz`, `Swap`, `CPhase`) in `circuit`.
///
/// @param circuit Core Quantum IR `Circuit`.
/// @return Two-qubit gate count.
fn count_two_qubit_gates(circuit: &Circuit) -> usize {
    circuit
        .get_gates()
        .iter()
        .filter(|g| {
            matches!(
                g,
                Gate::Cx { .. }
                    | Gate::Cz { .. }
                    | Gate::Swap(_, _)
                    | Gate::CPhase { .. }
                    | Gate::CPhaseParam { .. }
            )
        })
        .count()
}
