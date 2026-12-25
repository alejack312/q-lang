//! Hardware-aware transpilation pipeline combining unitary synthesis, CFG-aware SABRE routing,
//! dynamical decoupling, and honest hardware resource/latency estimation.
//!
//! Orchestrates end-to-end lowering of high-level Core Quantum IR circuits (both static unitary
//! and dynamic mid-circuit measurement/reset/control-flow circuits) onto realistic physical QPUs:
//! 1. Exact unitary & state-prep synthesis (`synthesize::lower_to_elementary`)
//! 2. Pre-routing basic-block algebraic optimization (`optimize::passes::optimize_circuit`)
//! 3. Noise-weighted & CFG-aware SABRE SWAP routing with exact layout reconciliation (`route`)
//! 4. Native gate basis translation and 1-qubit run fusion (`synthesize::translate_to_native_basis`)
//! 5. Optional basis-native `XX` / `Rx(pi); Rx(-pi)` Dynamical Decoupling (`resource::insert_dynamical_decoupling`)
//! 6. Honest hardware resource, latency, idle-$T_2$, and Abstraction Cliff diagnostics (`resource`)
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
pub use crate::transpile::resource::insert_dynamical_decoupling;
use crate::transpile::route::{route_circuit_sabre, TranspileOutcome};
use crate::transpile::synthesize::{lower_to_elementary, translate_to_native_basis};
use crate::transpile::target::{HardwareTarget, NativeBasis};

/// Runs the full hardware-aware transpilation pipeline on `circuit` targeting `target`.
///
/// Supports both static unitary circuits and dynamic circuits containing mid-circuit
/// measurements, active resets, and runtime `if` / `while` classical control flow.
///
/// Guarantees:
/// - Zero opaque `UnitaryMatrix` or `StatePrep` blocks remain.
/// - Every 2-qubit gate acts strictly on an edge present in `target.get_coupling_map()`.
/// - Every gate belongs strictly to `target.get_basis()`.
/// - Semantic equivalence holds under `outcome.get_final_layout()`.
///
/// @param circuit Input Core Quantum IR `Circuit` (static or dynamic).
/// @param target Physical `HardwareTarget` describing coupling map, native basis, noise, and timing.
/// @return `Ok(TranspileOutcome)` or `Err(String)` if non-unitary channels or exceeding capacity.
pub fn transpile_circuit(
    circuit: &Circuit,
    target: &HardwareTarget,
) -> Result<TranspileOutcome, String> {
    transpile_circuit_with_dd(circuit, target, false)
}

/// Runs the full hardware-aware transpilation pipeline with optional Dynamical Decoupling (`--dd`).
///
/// When `enable_dd` is `true`, inserts basis-native balanced `X; X` (or `Rx(pi); Rx(-pi)` on `IonQ`)
/// refocusing pulses on live idle qubits waiting across mid-circuit measurement barriers, preserving
/// exact noiseless semantic equivalence ($F = 1.0$).
///
/// @param circuit Input Core Quantum IR `Circuit` (static or dynamic).
/// @param target Physical `HardwareTarget`.
/// @param enable_dd Whether to run the post-translation dynamical decoupling insertion pass.
/// @return `Ok(TranspileOutcome)` or `Err(String)`.
pub fn transpile_circuit_with_dd(
    circuit: &Circuit,
    target: &HardwareTarget,
    enable_dd: bool,
) -> Result<TranspileOutcome, String> {
    // 1. Lower all opaque blocks (StatePrep, UnitaryMatrix) and composite gates to elementary IR.
    let elementary = lower_to_elementary(circuit)?;

    // 2. Simplify elementary gates per basic block before routing to minimize 2-qubit interactions.
    let pre_routed = optimize_circuit(&elementary).into_circuit();
    let pre_routing_2q = count_two_qubit_gates(&pre_routed);

    // 3. Route onto physical coupling map via noise-weighted / CFG-aware SABRE.
    let routed = route_circuit_sabre(&pre_routed, target)?;

    // 4. Lower inserted SWAPs and translate strictly into target native basis with 1q fusion.
    let native = translate_to_native_basis(&routed.circuit, target.get_basis())?;

    // 5. Apply basis-safe algebraic cleanup on Elementary circuits.
    let cleaned = if target.get_basis() == NativeBasis::Elementary {
        optimize_circuit(&native).into_circuit()
    } else {
        native
    };

    // 6. Optionally insert basis-native Dynamical Decoupling pulses AFTER optimization so they
    //    are not algebraically cancelled.
    let final_circuit = if enable_dd {
        insert_dynamical_decoupling(&cleaned, target)
    } else {
        cleaned
    };

    // 7. Compute honest resource, timing, and idle-decoherence estimate on the final circuit.
    let resources: ResourceEstimate =
        estimate_resources(&final_circuit, target, Some(pre_routing_2q));

    Ok(TranspileOutcome::new(
        final_circuit,
        routed.initial_layout,
        routed.final_layout,
        routed.swaps_inserted,
        resources,
    )
    .with_reconciliation_swaps(routed.reconciliation_swaps))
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
