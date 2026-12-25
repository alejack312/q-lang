//! Platform-independent command dispatcher shared by the native `qlang` CLI and WebAssembly runtime.
//!
//! Executes all in-memory compiler, simulator, OpenQASM 3.0, TypeScript codegen,
//! QIT, MBQC, Adiabatic/Shor/BV, Quantum Cryptography, QECC, and Quantum Metrology
//! commands without touching the operating system filesystem, enabling identical
//! execution in browsers (`wasm32-unknown-unknown`), Node.js, and the native CLI.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends algorithms, codegen, crypto, desugar, ir, manybody, mbqc, metrology, optimize, qecc, qit, simulator

use crate::algorithms::adiabatic::{run_adiabatic_grover, run_adiabatic_maxcut};
use crate::algorithms::bernstein_vazirani::{synthesize_bernstein_vazirani, OracleMode};
use crate::algorithms::shor::run_shor_order_finding;
use crate::codegen::qasm::emit_openqasm3;
use crate::crypto::bb84::{
    analyze_cq_state, binary_entropy, devetak_winter_bb84_rate, intercept_resend_rate, run_bb84,
    Bb84Config,
};
use crate::crypto::protocols::{run_superdense_coding, run_teleportation};
use crate::iqp::circuit::{
    build_iqp_circuit, estimate_mmd_gradient_variance, gaussian_mmd_squared_mc,
    iqp_expectation_exact, iqp_expectation_mc,
};
use crate::iqp::hypergraph::Hypergraph;
use crate::iqp::init::InitScheme;
use crate::ir::circuit::{Circuit, ReadoutKind};
use crate::ir::graph::Graph;
use crate::ir::param::ParamId;
use crate::manybody::dmrg::{run_two_site_dmrg, Mpo};
use crate::manybody::mps_theory::{analyze_spt_phase, TranslationInvariantMps};
use crate::mbqc::blind::{run_ubqc_protocol1, run_vubqc_verification};
use crate::mbqc::calculus::{OpenGraph, Pattern};
use crate::mbqc::graph_state::{
    build_graph_state_circuit, stabilizer_generators, verify_graph_state_stabilizers, PauliOp,
};
use crate::mbqc::simulator::verify_strong_determinism;
use crate::metrology::fisher::{
    compare_sql_vs_heisenberg, quantum_fisher_information_matrix, run_phase_estimation_inference,
};
use crate::optimize::passes::OptimizationReport;
use crate::qecc::stabilizer::{CodeFamily, NoiseModel, StabilizerCode};
use crate::qit::channel::{Povm, QuantumChannel};
use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use crate::desugar::pebble::{PebbleDag, UncomputeStrategy};
use crate::simulator::mps::{
    run_mps_simulation, DEFAULT_MPS_MAX_BOND, DEFAULT_MPS_SVD_CUTOFF,
};
use crate::simulator::sampler::{run_simulation, SimulationReport, DEFAULT_SEED};
use crate::simulator::stabilizer::run_stabilizer_simulation;
use crate::simulator::statevector::{
    verify_circuit_equivalence, Statevector, MAX_SIMULATION_QUBITS,
};
use crate::transpile::resource::estimate_resources;
use crate::transpile::target::{HardwareTarget, NativeBasis};
use crate::transpile::transpile_circuit_with_dd;
use crate::verify::zx::verify_symbolic_equivalence;
use crate::{
    check_source, compile_and_run_with_options, compile_source, compile_source_with_options,
    CompileOptions, DEFAULT_VERIFY_TOLERANCE,
};
use std::collections::BTreeSet;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

/// Default number of measurement shots when `--shots` is omitted.
pub const DEFAULT_SHOTS: usize = 1024;

/// Dispatches an in-memory `qlang` command slice and returns its output payload (JSON or text).
///
/// @param args Command and flag slice (e.g., `["eval", "--code", "...", "--json"]`).
/// @return `Ok(output)` on success, or `Err(message)` on syntax, type, or runtime errors.
pub fn dispatch_command(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Empty command. Run 'qlang --help' for usage.".to_string());
    }
    match args[0].as_str() {
        "check" => handle_check(&args[1..]),
        "eval" => handle_eval(&args[1..]),
        "qasm" => handle_qasm(&args[1..]),
        "emit-ts" => handle_emit_ts(&args[1..]),
        "verify" => handle_verify(&args[1..]),
        "verify-symbolic" => handle_verify_symbolic(&args[1..]),
        "stabilizer" => handle_stabilizer(&args[1..]),
        "mps" => handle_mps(&args[1..]),
        "qit" => handle_qit(&args[1..]),
        "mbqc" => handle_mbqc(&args[1..]),
        "alg" => handle_alg(&args[1..]),
        "crypto" => handle_crypto(&args[1..]),
        "qecc" => handle_qecc(&args[1..]),
        "metrology" => handle_metrology(&args[1..]),
        "iqp" => handle_iqp(&args[1..]),
        "manybody" => handle_manybody(&args[1..]),
        "transpile" => handle_transpile(&args[1..]),
        "resources" => handle_resources(&args[1..]),
        "param-shift" => handle_param_shift(&args[1..]),
        "pebble" => handle_pebble(&args[1..]),
        unknown => Err(format!(
            "Unknown subcommand '{}'. Run 'qlang --help' for usage.",
            unknown
        )),
    }
}

/// Formats a human-readable summary of compilation, optimization, and simulation results.
///
/// @param name Program name.
/// @param opt Optimization report.
/// @param report Simulation report.
/// @return Multi-line human-readable report string.
pub fn format_human_report(
    name: &str,
    opt: &OptimizationReport,
    report: &SimulationReport,
) -> String {
    let mut out = String::new();
    out.push_str(&format!("=== q-lang run: {} ===\n", name));
    let mode_label = match (report.is_dynamic(), report.is_noisy()) {
        (true, true) => "dynamic-noisy",
        (true, false) => "dynamic-instrument",
        (false, true) => "density-matrix",
        (false, false) => "statevector",
    };
    out.push_str(&format!(
        "Qubits: {} | Gates: {} -> {} | Depth: {} -> {} | Shots: {} | Trace/Norm^2: {:.9} | Mode: {} | Purity: {:.6}\n",
        report.get_num_qubits(),
        opt.get_gates_before(),
        opt.get_gates_after(),
        opt.get_depth_before(),
        opt.get_depth_after(),
        report.get_shots(),
        report.get_norm_squared(),
        mode_label,
        report.get_purity()
    ));
    if let Some(entropy) = report.get_von_neumann_entropy() {
        if report.is_noisy() {
            out.push_str(&format!("von Neumann entropy: {:.6} bits\n", entropy));
        }
    }
    for outcome in report.get_outcomes() {
        out.push_str(&format!("\nReadout '{}':\n", outcome.get_name()));
        match outcome.get_kind() {
            ReadoutKind::GraphWalk {
                algorithm,
                marked_vertices,
                ..
            } => {
                out.push_str(&format!(
                    "  Algorithm: {} | Marked vertices: {:?}\n",
                    algorithm, marked_vertices
                ));
                if let Some(p) = outcome.get_marked_success_probability() {
                    out.push_str(&format!(
                        "  Marked success probability: {:.4}%\n",
                        p * 100.0
                    ));
                }
            }
            ReadoutKind::QuantumSearch {
                marked_indices,
                iterations,
                ..
            } => {
                out.push_str(&format!(
                    "  Grover iterations: {} | Marked indices: {:?}\n",
                    iterations, marked_indices
                ));
                if let Some(p) = outcome.get_marked_success_probability() {
                    out.push_str(&format!(
                        "  Marked success probability: {:.4}%\n",
                        p * 100.0
                    ));
                }
            }
            ReadoutKind::PhaseEstimation {
                precision_qubits,
                expected_phase,
            } => {
                out.push_str(&format!(
                    "  Precision qubits: {} | Expected phase: {:.6}\n",
                    precision_qubits, expected_phase
                ));
                if let Some(est) = outcome.get_estimated_phase() {
                    out.push_str(&format!("  Estimated phase: {:.6}\n", est));
                }
            }
            ReadoutKind::Povm { label, effects, .. } => {
                out.push_str(&format!(
                    "  POVM: '{}' ({} effects)\n",
                    label,
                    effects.len()
                ));
            }
            ReadoutKind::Bitstring => {}
        }
        out.push_str(&format!(
            "  Most likely state: {} (|{}⟩, p = {:.4}%)\n",
            outcome.get_most_likely_state(),
            outcome.format_bitstring(outcome.get_most_likely_state()),
            outcome.get_most_likely_probability() * 100.0
        ));
    }
    out.trim_end_matches('\n').to_string()
}

/// Handles `check --code "<ql>"` by running syntax, static type, and affine no-cloning verification.
///
/// @param args Arguments following `check`.
/// @return Confirmation string or `Err(String)` with diagnostics.
fn handle_check(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code")
        .ok_or_else(|| "Missing source string after --code".to_string())?;
    check_source(&source).map_err(|e| e.to_string())?;
    Ok("OK: syntax, static types, and quantum no-cloning checks passed.".to_string())
}

/// Handles `eval --code "<ql>" [--name N] [--bind "v0,v1,..."] [--shots N] [--seed S] [--backend statevector|stabilizer|mps] [--max-bond 32] [--cutoff 1e-12] [--uncompute-strategy space|gate|balanced:<K>] [--json]`.
///
/// @param args Arguments following `eval`.
/// @return JSON or formatted human simulation summary.
fn handle_eval(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang eval --code \"<source>\" [--bind \"v0,v1,...\"] [--shots N] [--seed S] [--backend statevector|stabilizer|mps] [--max-bond 32] [--cutoff 1e-12] [--uncompute-strategy space|gate|balanced:<K>] [--json]"
            .to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let shots = get_flag_usize(args, "--shots")?.unwrap_or(DEFAULT_SHOTS);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let options = parse_compile_options(args)?;
    let as_json = args.iter().any(|a| a == "--json");
    let bind_raw = get_flag_value(args, "--bind");

    if let Some(backend) = get_flag_value(args, "--backend") {
        match backend.to_ascii_lowercase().as_str() {
            "stabilizer" | "chp" => {
                let compiled = compile_source_with_options(&name, &source, &options)
                    .map_err(|e| e.to_string())?;
                let circuit = if let Some(raw) = &bind_raw {
                    let values = parse_csv_f64(raw)?;
                    compiled.get_optimized_circuit().bind(&values)?
                } else {
                    compiled.get_optimized_circuit().clone()
                };
                let report = run_stabilizer_simulation(&circuit, shots, seed)?;
                return Ok(report.to_json());
            }
            "mps" | "tensor-network" | "tensor_network" => {
                let max_bond = get_flag_usize(args, "--max-bond")?.unwrap_or(DEFAULT_MPS_MAX_BOND);
                let cutoff = get_flag_f64(args, "--cutoff")?.unwrap_or(DEFAULT_MPS_SVD_CUTOFF);
                let compiled = compile_source_with_options(&name, &source, &options)
                    .map_err(|e| e.to_string())?;
                let circuit = if let Some(raw) = &bind_raw {
                    let values = parse_csv_f64(raw)?;
                    compiled.get_optimized_circuit().bind(&values)?
                } else {
                    compiled.get_optimized_circuit().clone()
                };
                let report = run_mps_simulation(&circuit, max_bond, cutoff, shots, seed)?;
                return Ok(report.to_json());
            }
            "statevector" | "default" => {}
            other => {
                return Err(format!(
                    "Unknown --backend '{}', expected statevector, stabilizer, or mps",
                    other
                ));
            }
        }
    }

    let (compiled, report) = if let Some(raw) = bind_raw {
        let values = parse_csv_f64(&raw)?;
        let compiled =
            compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
        let bound = compiled.get_optimized_circuit().bind(&values)?;
        let report = run_simulation(&bound, shots, seed)?;
        (compiled, report)
    } else {
        compile_and_run_with_options(&name, &source, shots, seed, &options)
            .map_err(|e| e.to_string())?
    };
    if as_json {
        Ok(report.to_json())
    } else {
        Ok(format_human_report(
            &name,
            compiled.get_optimization_report(),
            &report,
        ))
    }
}

/// Handles `stabilizer --code "<ql>" [--name N] [--bind "v0,v1,..."] [--shots N] [--seed S] [--uncompute-strategy ...]` using the CHP tableau simulator.
///
/// Supports static and dynamic Clifford circuits scaling to 1,000+ qubits in polynomial time.
///
/// @param args Arguments following `stabilizer`.
/// @return Compact JSON simulation report or `Err(String)` if non-Clifford.
fn handle_stabilizer(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang stabilizer <file.ql | --code \"<source>\"> [--shots N] [--seed S]".to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let shots = get_flag_usize(args, "--shots")?.unwrap_or(DEFAULT_SHOTS);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let options = parse_compile_options(args)?;
    let bind_raw = get_flag_value(args, "--bind");

    let compiled =
        compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    let circuit = if let Some(raw) = &bind_raw {
        let values = parse_csv_f64(raw)?;
        compiled.get_optimized_circuit().bind(&values)?
    } else {
        compiled.get_optimized_circuit().clone()
    };
    let report = run_stabilizer_simulation(&circuit, shots, seed)?;
    Ok(report.to_json())
}

/// Handles `mps --code "<ql>" [--name N] [--max-bond 32] [--cutoff 1e-12] [--bind "v0,v1,..."] [--shots N] [--seed S] [--uncompute-strategy ...]` using the MPS tensor-network simulator.
///
/// Simulates 50–100+ qubit non-Clifford static and dynamic circuits with tracked SVD truncation
/// fidelity lower bounds, exact $\langle Z_i \rangle$ expectations, and bipartite entanglement entropy.
///
/// @param args Arguments following `mps`.
/// @return Compact JSON simulation report or `Err(String)`.
fn handle_mps(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang mps <file.ql | --code \"<source>\"> [--max-bond 32] [--cutoff 1e-12] [--bind \"v0,...\"] [--shots N] [--seed S]"
            .to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let max_bond = get_flag_usize(args, "--max-bond")?.unwrap_or(DEFAULT_MPS_MAX_BOND);
    let cutoff = get_flag_f64(args, "--cutoff")?.unwrap_or(DEFAULT_MPS_SVD_CUTOFF);
    let shots = get_flag_usize(args, "--shots")?.unwrap_or(DEFAULT_SHOTS);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let options = parse_compile_options(args)?;
    let bind_raw = get_flag_value(args, "--bind");

    let compiled =
        compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    let circuit = if let Some(raw) = &bind_raw {
        let values = parse_csv_f64(raw)?;
        compiled.get_optimized_circuit().bind(&values)?
    } else {
        compiled.get_optimized_circuit().clone()
    };
    let report = run_mps_simulation(&circuit, max_bond, cutoff, shots, seed)?;
    Ok(report.to_json())
}

/// Handles `qasm --code "<ql>" [--name N] [--uncompute-strategy space|gate|balanced:<K>]` emitting OpenQASM 3.0.
///
/// @param args Arguments following `qasm`.
/// @return OpenQASM 3.0 source string.
fn handle_qasm(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code")
        .ok_or_else(|| "Missing source string after --code".to_string())?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let options = parse_compile_options(args)?;
    let compiled = compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    Ok(compiled.get_openqasm3().to_string())
}

/// Handles `emit-ts --code "<ql>" [--name N] [--uncompute-strategy space|gate|balanced:<K>]` emitting TypeScript bindings.
///
/// @param args Arguments following `emit-ts`.
/// @return TypeScript bindings module string.
fn handle_emit_ts(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code")
        .ok_or_else(|| "Missing source string after --code".to_string())?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let options = parse_compile_options(args)?;
    let compiled = compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    Ok(compiled.get_typescript().to_string())
}

/// Handles `verify --code "<ql>" [--name N] [--bind "v0,v1,..."] [--uncompute-strategy space|gate|balanced:<K>] [--json]` proving optimizer equivalence.
///
/// Uses exact differential statevector/density-matrix verification up to 22 qubits and
/// automatically falls back to symbolic CHP stabilizer / ZX-calculus verification above 22 qubits.
///
/// @param args Arguments following `verify`.
/// @return Verification summary string (human-readable or JSON).
fn handle_verify(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code")
        .ok_or_else(|| "Missing source string after --code".to_string())?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let options = parse_compile_options(args)?;
    let as_json = args.iter().any(|a| a == "--json");
    let bind_raw = get_flag_value(args, "--bind");

    let compiled =
        compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    let opt = compiled.get_optimization_report();
    let (unopt_owned, opt_owned) = if let Some(raw) = bind_raw {
        let values = parse_csv_f64(&raw)?;
        (
            compiled.get_unoptimized_circuit().bind(&values)?,
            compiled.get_optimized_circuit().bind(&values)?,
        )
    } else {
        (
            compiled.get_unoptimized_circuit().clone(),
            compiled.get_optimized_circuit().clone(),
        )
    };
    let unopt = &unopt_owned;
    let opt_circ = &opt_owned;

    if opt_circ.get_num_qubits() > MAX_SIMULATION_QUBITS
        && !opt_circ.is_dynamic()
        && !opt_circ.is_noisy()
    {
        let sym = verify_symbolic_equivalence(unopt, opt_circ, None)?;
        if !sym.is_proven_equivalent() {
            return Err(format!(
                "Symbolic verification failed for '{}' ({}): status = {}",
                name,
                sym.get_method(),
                sym.get_status().as_str()
            ));
        }
        if as_json {
            return Ok(format!(
                "{{\"name\":\"{}\",\"verified\":true,\"method\":\"{}\",\"status\":\"{}\",\"numQubits\":{},\"initialSpiders\":{},\"finalSpiders\":{},\"rewritesApplied\":{},\"fidelity\":1.000000000000,\"gatesBefore\":{},\"gatesAfter\":{},\"depthBefore\":{},\"depthAfter\":{}}}",
                escape_json_str(&name),
                sym.get_method(),
                sym.get_status().as_str(),
                sym.get_num_qubits(),
                sym.get_initial_spiders(),
                sym.get_final_spiders(),
                sym.get_rewrites_applied(),
                opt.get_gates_before(),
                opt.get_gates_after(),
                opt.get_depth_before(),
                opt.get_depth_after()
            ));
        }
        return Ok(format!(
            "VERIFIED '{}' (symbolic:{}, {} qubits): {} (gates: {} -> {}, depth: {} -> {})",
            name,
            sym.get_method(),
            sym.get_num_qubits(),
            sym.get_status().as_str(),
            opt.get_gates_before(),
            opt.get_gates_after(),
            opt.get_depth_before(),
            opt.get_depth_after()
        ));
    }

    let fidelity = verify_circuit_equivalence(unopt, opt_circ, DEFAULT_VERIFY_TOLERANCE)?;
    if as_json {
        Ok(format!(
            "{{\"name\":\"{}\",\"verified\":true,\"fidelity\":{:.12},\"gatesBefore\":{},\"gatesAfter\":{},\"depthBefore\":{},\"depthAfter\":{}}}",
            escape_json_str(&name),
            fidelity,
            opt.get_gates_before(),
            opt.get_gates_after(),
            opt.get_depth_before(),
            opt.get_depth_after()
        ))
    } else {
        Ok(format!(
            "VERIFIED '{}': fidelity = {:.12} (gates: {} -> {}, depth: {} -> {})",
            name,
            fidelity,
            opt.get_gates_before(),
            opt.get_gates_after(),
            opt.get_depth_before(),
            opt.get_depth_after()
        ))
    }
}

/// Handles `verify-symbolic --code "<ql>" [--name N]` verifying unoptimized vs. optimized IR
/// symbolically via CHP stabilizer RREF (Clifford) or ZX-calculus rewriting (non-Clifford).
///
/// @param args Arguments following `verify-symbolic`.
/// @return Compact JSON report string or `Err(String)`.
fn handle_verify_symbolic(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang verify-symbolic <file.ql | --code \"<source>\">".to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let compiled = compile_source(&name, &source).map_err(|e| e.to_string())?;
    let opt = compiled.get_optimization_report();
    let sym = verify_symbolic_equivalence(
        compiled.get_unoptimized_circuit(),
        compiled.get_optimized_circuit(),
        None,
    )?;
    Ok(format!(
        "{{\"name\":\"{}\",\"status\":\"{}\",\"verified\":{},\"method\":\"{}\",\"numQubits\":{},\"initialSpiders\":{},\"finalSpiders\":{},\"rewritesApplied\":{},\"gatesBefore\":{},\"gatesAfter\":{},\"depthBefore\":{},\"depthAfter\":{}}}",
        escape_json_str(&name),
        sym.get_status().as_str(),
        sym.is_proven_equivalent(),
        sym.get_method(),
        sym.get_num_qubits(),
        sym.get_initial_spiders(),
        sym.get_final_spiders(),
        sym.get_rewrites_applied(),
        opt.get_gates_before(),
        opt.get_gates_after(),
        opt.get_depth_before(),
        opt.get_depth_after()
    ))
}

/// Dispatches `qit` subcommands for channels, Choi matrices, Stinespring dilations, and state analysis.
///
/// @param args Arguments following `qit`.
/// @return JSON payload string or `Err(String)`.
fn handle_qit(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Usage: qlang qit <channel|apply|analyze-state|compare|usd> [flags]".to_string());
    }
    match args[0].as_str() {
        "channel" => handle_qit_channel(&args[1..]),
        "apply" => handle_qit_apply(&args[1..]),
        "analyze-state" => handle_qit_analyze_state(&args[1..]),
        "compare" => handle_qit_compare(&args[1..]),
        "usd" => handle_qit_usd(),
        other => Err(format!("Unknown qit subcommand '{}'", other)),
    }
}

/// Inspects a built-in quantum channel: Choi operator, minimal Stinespring isometry, CPTP & EB flags.
///
/// @param args Flags `--kind <name>` and optional `--param <float>`.
/// @return JSON payload string or `Err(String)`.
fn handle_qit_channel(args: &[String]) -> Result<String, String> {
    let kind = get_flag_value(args, "--kind").ok_or("Missing --kind flag")?;
    let param = get_flag_f64(args, "--param")?.unwrap_or(0.0);
    let channel = build_named_channel(&kind, param)?;
    let choi = channel.choi_matrix()?;
    let stinespring = channel.stinespring()?;
    let kraus_json: Vec<String> = channel
        .get_kraus_operators()
        .iter()
        .map(|k| k.to_json())
        .collect();
    let eb_json = match channel.is_entanglement_breaking() {
        Ok(flag) => flag.to_string(),
        Err(_) => "null".to_string(),
    };
    Ok(format!(
        "{{\"kind\":\"{}\",\"inputDim\":{},\"outputDim\":{},\"krausRank\":{},\"envDim\":{},\"isCompletelyPositive\":{},\"isTracePreserving\":{},\"isCptp\":{},\"isEntanglementBreaking\":{},\"isValidIsometry\":{},\"choi\":{},\"stinespringIsometry\":{},\"krausOperators\":[{}]}}",
        kind,
        channel.get_input_dim(),
        channel.get_output_dim(),
        channel.kraus_rank()?,
        stinespring.get_env_dim(),
        channel.is_completely_positive()?,
        channel.is_trace_preserving()?,
        channel.is_cptp()?,
        eb_json,
        stinespring.is_valid_isometry(),
        choi.to_json(),
        stinespring.get_isometry().to_json(),
        kraus_json.join(",")
    ))
}

/// Applies a quantum channel via both Kraus form and Stinespring dilation, verifying agreement.
///
/// @param args Flags `--kind`, optional `--param`, `--state`, optional `--state-param`.
/// @return JSON payload string or `Err(String)`.
fn handle_qit_apply(args: &[String]) -> Result<String, String> {
    let kind = get_flag_value(args, "--kind").ok_or("Missing --kind flag")?;
    let param = get_flag_f64(args, "--param")?.unwrap_or(0.0);
    let state_name = get_flag_value(args, "--state").ok_or("Missing --state flag")?;
    let state_param = get_flag_f64(args, "--state-param")?.unwrap_or(0.5);

    let channel = build_named_channel(&kind, param)?;
    let input = build_named_state(&state_name, state_param)?;
    let out_kraus = channel.apply(&input)?;
    let stinespring = channel.stinespring()?;
    let out_stinespring = stinespring.apply(&input)?;
    let env_state = stinespring.apply_complementary(&input)?;
    let matches = out_kraus
        .get_matrix()
        .approx_eq(out_stinespring.get_matrix(), 1e-10);

    Ok(format!(
        "{{\"output\":{},\"complementary\":{},\"outputPurity\":{:.10},\"outputEntropy\":{:.10},\"stinespringMatchesKraus\":{}}}",
        out_kraus.get_matrix().to_json(),
        env_state.get_matrix().to_json(),
        out_kraus.purity(),
        out_kraus.von_neumann_entropy()?,
        matches
    ))
}

/// Analyzes a named quantum state's purity, entropy, PPT, negativity, concurrence, and CHSH value.
///
/// @param args Flags `--state <name>` and optional `--param <float>`.
/// @return JSON payload string or `Err(String)`.
fn handle_qit_analyze_state(args: &[String]) -> Result<String, String> {
    let state_name = get_flag_value(args, "--state").ok_or("Missing --state flag")?;
    let param = get_flag_f64(args, "--param")?.unwrap_or(0.5);
    let state = build_named_state(&state_name, param)?;

    let (ppt_json, neg_json, conc_json, mi_json, ci_json, chsh_json) = if state.get_dim() == 4 {
        (
            state.is_ppt(2, 2)?.to_string(),
            format!("{:.10}", state.negativity(2, 2)?),
            format!("{:.10}", state.concurrence()?),
            format!("{:.10}", state.mutual_information(2, 2)?),
            format!("{:.10}", state.coherent_information(2, 2)?),
            format!("{:.10}", state.chsh_win_probability()?),
        )
    } else {
        (
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
            "null".to_string(),
        )
    };

    Ok(format!(
        "{{\"dim\":{},\"purity\":{:.10},\"vonNeumannEntropy\":{:.10},\"isPpt\":{},\"negativity\":{},\"concurrence\":{},\"mutualInformation\":{},\"coherentInformation\":{},\"chshWinProbability\":{},\"matrix\":{}}}",
        state.get_dim(),
        state.purity(),
        state.von_neumann_entropy()?,
        ppt_json,
        neg_json,
        conc_json,
        mi_json,
        ci_json,
        chsh_json,
        state.get_matrix().to_json()
    ))
}

/// Compares two named density matrices by trace distance and Uhlmann–Jozsa fidelity.
///
/// @param args Flags `--state-a`, `--state-b`, optional `--param-a`, `--param-b`.
/// @return JSON payload string or `Err(String)`.
fn handle_qit_compare(args: &[String]) -> Result<String, String> {
    let name_a = get_flag_value(args, "--state-a").ok_or("Missing --state-a flag")?;
    let name_b = get_flag_value(args, "--state-b").ok_or("Missing --state-b flag")?;
    let param_a = get_flag_f64(args, "--param-a")?.unwrap_or(0.5);
    let param_b = get_flag_f64(args, "--param-b")?.unwrap_or(0.5);

    let rho = build_named_state(&name_a, param_a)?;
    let sigma = build_named_state(&name_b, param_b)?;
    let td = rho.trace_distance(&sigma)?;
    let fid = rho.fidelity(&sigma)?;
    Ok(format!(
        "{{\"traceDistance\":{:.10},\"fidelity\":{:.10},\"fidelitySquared\":{:.10}}}",
        td,
        fid,
        fid * fid
    ))
}

/// Evaluates the optimal Unambiguous State Discrimination (USD) POVM on $|0\rangle$ and $|+\rangle$.
///
/// @return JSON payload string or `Err(String)`.
fn handle_qit_usd() -> Result<String, String> {
    let povm = Povm::usd_zero_vs_plus()?;
    let zero = DensityMatrix::basis(2, 0)?;
    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])?;
    let p_zero = povm.probabilities(&zero)?;
    let p_plus = povm.probabilities(&plus)?;
    Ok(format!(
        "{{\"onZero\":[{:.10},{:.10},{:.10}],\"onPlus\":[{:.10},{:.10},{:.10}]}}",
        p_zero[0], p_zero[1], p_zero[2], p_plus[0], p_plus[1], p_plus[2]
    ))
}

/// Instantiates a standard single-qubit channel by name and scalar parameter.
///
/// @param kind Channel identifier.
/// @param param Scalar noise/decay parameter in `[0, 1]`.
/// @return Constructed `QuantumChannel` or `Err(String)`.
fn build_named_channel(kind: &str, param: f64) -> Result<QuantumChannel, String> {
    match kind {
        "depolarizing" => QuantumChannel::depolarizing(param),
        "amplitude_damping" => QuantumChannel::amplitude_damping(param),
        "phase_damping" => QuantumChannel::phase_damping(param),
        "bit_flip" => QuantumChannel::bit_flip(param),
        "phase_flip" => QuantumChannel::phase_flip(param),
        "completely_dephasing" => QuantumChannel::completely_dephasing(2),
        other => Err(format!("Unknown channel kind '{}'", other)),
    }
}

/// Instantiates a canonical 1- or 2-qubit `DensityMatrix` by name.
///
/// @param name State identifier.
/// @param param Optional visibility parameter for Werner states.
/// @return Validated `DensityMatrix` or `Err(String)`.
fn build_named_state(name: &str, param: f64) -> Result<DensityMatrix, String> {
    match name {
        "basis0" => DensityMatrix::basis(2, 0),
        "basis1" => DensityMatrix::basis(2, 1),
        "plus" => Ok(DensityMatrix::plus()),
        "maximally_mixed" => DensityMatrix::maximally_mixed(2),
        "bell_phi_plus" => Ok(DensityMatrix::bell_phi_plus()),
        "bell_psi_minus" => Ok(DensityMatrix::bell_psi_minus()),
        "werner" => DensityMatrix::werner(param),
        other => Err(format!("Unknown state '{}'", other)),
    }
}

/// Dispatches `mbqc` subcommands for graph states, Measurement Calculus, UBQC, and VUBQC.
///
/// @param args Arguments following `mbqc`.
/// @return JSON payload string or `Err(String)`.
fn handle_mbqc(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Usage: qlang mbqc <graph-state|pattern|ubqc|vubqc> [flags]".to_string());
    }
    match args[0].as_str() {
        "graph-state" => handle_mbqc_graph_state(&args[1..]),
        "pattern" => handle_mbqc_pattern(&args[1..]),
        "ubqc" => handle_mbqc_ubqc(&args[1..]),
        "vubqc" => handle_mbqc_vubqc(&args[1..]),
        other => Err(format!("Unknown mbqc subcommand '{}'", other)),
    }
}

/// Synthesizes a graph state $|G\rangle$, verifies all $|V|$ stabilizer generators, and emits OpenQASM 3.0.
///
/// @param args Flags describing graph family.
/// @return JSON payload string or `Err(String)`.
fn handle_mbqc_graph_state(args: &[String]) -> Result<String, String> {
    let graph = build_cli_graph(args)?;
    let circuit = build_graph_state_circuit("graph_state", &graph);
    let state = Statevector::simulate(&circuit)?;
    let generators = stabilizer_generators(&graph);
    let expectations = verify_graph_state_stabilizers(&graph, &state, 1e-10)?;
    let qasm = emit_openqasm3(&circuit);

    let stab_json: Vec<String> = generators
        .iter()
        .zip(expectations.iter())
        .map(|(gen, &exp_val)| {
            format!(
                "{{\"generator\":\"{}\",\"expectation\":{:.10}}}",
                gen.to_compact_label(),
                exp_val
            )
        })
        .collect();

    Ok(format!(
        "{{\"numVertices\":{},\"numEdges\":{},\"allStabilizersVerified\":true,\"stabilizers\":[{}],\"openQasm3\":\"{}\"}}",
        graph.get_num_vertices(),
        graph.get_num_edges(),
        stab_json.join(","),
        escape_json_str(&qasm)
    ))
}

/// Builds, standardizes, flow-checks, and verifies strong determinism for an MBQC pattern.
///
/// @param args Flags `--gate`, optional `--alpha`, `--beta`.
/// @return JSON payload string or `Err(String)`.
fn handle_mbqc_pattern(args: &[String]) -> Result<String, String> {
    let gate = get_flag_value(args, "--gate").ok_or("Missing --gate flag")?;
    let alpha = get_flag_f64(args, "--alpha")?.unwrap_or(0.0);
    let beta = get_flag_f64(args, "--beta")?.unwrap_or(0.0);
    let pattern = build_named_mbqc_pattern(&gate, alpha, beta)?;

    let in_dim = 1usize << pattern.get_inputs().len();
    let probe_ket = make_probe_ket(in_dim);
    let det = verify_strong_determinism(&pattern, &probe_ket)?;

    let resource_graph = pattern.extract_resource_graph()?;
    let open = OpenGraph::new(
        resource_graph,
        pattern.get_inputs().iter().copied().collect::<BTreeSet<_>>(),
        pattern.get_outputs().iter().copied().collect::<BTreeSet<_>>(),
    )?;
    let has_flow = open.find_flow().is_ok();

    Ok(format!(
        "{{\"gate\":\"{}\",\"numQubits\":{},\"isStandardized\":{},\"hasCausalFlow\":{},\"totalBranches\":{},\"totalProbability\":{:.10},\"minBranchFidelity\":{:.10},\"isStronglyDeterministic\":{},\"calculus\":\"{}\"}}",
        gate,
        pattern.get_num_qubits(),
        pattern.is_standardized(),
        has_flow,
        det.get_total_branches(),
        det.get_total_probability(),
        det.get_min_branch_fidelity(),
        det.is_strongly_deterministic(),
        escape_json_str(&pattern.format_calculus())
    ))
}

/// Runs UBQC Protocol 1 on a standardized MBQC pattern and reports correctness and blindness metrics.
///
/// @param args Flags `--gate`, optional `--alpha`, `--beta`, `--seed`.
/// @return JSON payload string or `Err(String)`.
fn handle_mbqc_ubqc(args: &[String]) -> Result<String, String> {
    let gate = get_flag_value(args, "--gate").ok_or("Missing --gate flag")?;
    let alpha = get_flag_f64(args, "--alpha")?.unwrap_or(0.0);
    let beta = get_flag_f64(args, "--beta")?.unwrap_or(0.0);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let pattern = build_named_mbqc_pattern(&gate, alpha, beta)?;
    let probe_ket = make_probe_ket(1usize << pattern.get_inputs().len());
    let report = run_ubqc_protocol1(&pattern, &probe_ket, seed)?;

    let angles_json: Vec<String> = report
        .get_announced_angles()
        .iter()
        .map(|(q, ang)| format!("\"{}\":{:.10}", q, ang))
        .collect();
    Ok(format!(
        "{{\"gate\":\"{}\",\"correctnessFidelity\":{:.12},\"blindnessTraceDistance\":{:.12},\"announcedAngles\":{{{}}}}}",
        gate,
        report.get_correctness_fidelity(),
        report.get_blindness_trace_distance(),
        angles_json.join(",")
    ))
}

/// Runs VUBQC trap-and-dummy verification rounds on a brickwork graph.
///
/// @param args Flags `--rows`, `--cols`, `--trap`, `--rounds`, `--cheat`, optional `--seed`.
/// @return JSON payload string or `Err(String)`.
fn handle_mbqc_vubqc(args: &[String]) -> Result<String, String> {
    let rows = get_flag_usize(args, "--rows")?.unwrap_or(2);
    let cols = get_flag_usize(args, "--cols")?.unwrap_or(5);
    let trap = get_flag_usize(args, "--trap")?.unwrap_or(2);
    let rounds = get_flag_usize(args, "--rounds")?.unwrap_or(20);
    let cheat = get_flag_f64(args, "--cheat")?.unwrap_or(0.0);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let graph = Graph::brickwork(rows, cols)?;
    let report = run_vubqc_verification(&graph, trap, rounds, cheat, seed)?;
    Ok(format!(
        "{{\"rows\":{},\"cols\":{},\"trapVertex\":{},\"numRounds\":{},\"trapsPassed\":{},\"trapsFailed\":{},\"accepted\":{},\"cheatProbability\":{:.6}}}",
        rows,
        cols,
        trap,
        report.get_num_rounds(),
        report.get_traps_passed(),
        report.get_traps_failed(),
        report.is_accepted(),
        report.get_cheat_probability()
    ))
}

/// Dispatches `alg` subcommands for MaxCut AQC, Adiabatic Grover, Bernstein–Vazirani, and Shor.
///
/// @param args Arguments following `alg`.
/// @return JSON payload string or `Err(String)`.
fn handle_alg(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Usage: qlang alg <maxcut|adiabatic-grover|bv|shor> [flags]".to_string());
    }
    match args[0].as_str() {
        "maxcut" => handle_alg_maxcut(&args[1..]),
        "adiabatic-grover" => handle_alg_adiabatic_grover(&args[1..]),
        "bv" => handle_alg_bv(&args[1..]),
        "shor" => handle_alg_shor(&args[1..]),
        other => Err(format!("Unknown alg subcommand '{}'", other)),
    }
}

/// Runs Adiabatic MaxCut on a flag-specified `Graph` and returns JSON solution and gap metrics.
///
/// @param args Graph flags plus `--time <T>` and `--steps <M>`.
/// @return JSON payload string or `Err(String)`.
fn handle_alg_maxcut(args: &[String]) -> Result<String, String> {
    let graph = build_cli_graph(args)?;
    let total_time = get_flag_f64(args, "--time")?.unwrap_or(6.0);
    let steps = get_flag_usize(args, "--steps")?.unwrap_or(48);
    let report = run_adiabatic_maxcut(&graph, total_time, steps)?;
    let gap_json = match report.get_minimum_spectral_gap() {
        Some(g) => format!("{:.10}", g),
        None => "null".to_string(),
    };
    Ok(format!(
        "{{\"bestPartition\":{},\"bestCutValue\":{},\"optimalCutValue\":{},\"bestPartitionProbability\":{:.10},\"optimalSubspaceProbability\":{:.10},\"numQubits\":{},\"gateCount\":{},\"minimumSpectralGap\":{}}}",
        report.get_best_partition(),
        report.get_best_cut_value(),
        report.get_optimal_cut_value(),
        report.get_best_partition_probability(),
        report.get_optimal_subspace_probability(),
        report.get_num_qubits(),
        report.get_gate_count(),
        gap_json
    ))
}

/// Runs 2D Adiabatic Grover search with either linear or Roland–Cerf local schedule.
///
/// @param args Flags `--n <N>`, `--time <T>`, `--steps <M>`, optional `--local`.
/// @return JSON payload string or `Err(String)`.
fn handle_alg_adiabatic_grover(args: &[String]) -> Result<String, String> {
    let n = get_flag_usize(args, "--n")?.unwrap_or(64);
    let total_time = get_flag_f64(args, "--time")?.unwrap_or(100.0);
    let steps = get_flag_usize(args, "--steps")?.unwrap_or(400);
    let local = args.iter().any(|a| a == "--local");
    let report = run_adiabatic_grover(n, total_time, steps, local)?;
    Ok(format!(
        "{{\"searchSpaceSize\":{},\"analyticalMinGap\":{:.10},\"totalTime\":{:.6},\"usedLocalSchedule\":{},\"markedProbability\":{:.10}}}",
        report.get_search_space_size(),
        report.get_analytical_min_gap(),
        report.get_total_time(),
        report.used_local_schedule(),
        report.get_marked_probability()
    ))
}

/// Runs single-query Bernstein–Vazirani in either phase-oracle or bit-oracle kickback mode.
///
/// @param args Flags `--qubits <n>`, `--secret <a>`, optional `--mode <phase|bit>`.
/// @return JSON payload string or `Err(String)`.
fn handle_alg_bv(args: &[String]) -> Result<String, String> {
    let num_qubits = get_flag_usize(args, "--qubits")?.ok_or("Missing --qubits")?;
    let secret = get_flag_usize(args, "--secret")?.ok_or("Missing --secret")?;
    let mode_str = get_flag_value(args, "--mode").unwrap_or_else(|| "phase".to_string());
    let mode = match mode_str.as_str() {
        "phase" => OracleMode::PhaseOracle,
        "bit" => OracleMode::BitOracleKickback,
        other => {
            return Err(format!(
                "Unknown --mode '{}', expected 'phase' or 'bit'",
                other
            ))
        }
    };

    let mut circuit = Circuit::new("bernstein_vazirani");
    let reg = circuit.allocate_register(num_qubits);
    synthesize_bernstein_vazirani(&mut circuit, &reg, secret, mode, "bv")?;
    let state = Statevector::simulate(&circuit)?;
    let probs = state.get_marginal_probabilities(circuit.get_readouts()[0].get_qubits());
    let (recovered, prob) = probs
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(i, &p)| (i, p))
        .unwrap_or((0, 0.0));
    let qasm = emit_openqasm3(&circuit);

    Ok(format!(
        "{{\"numQubits\":{},\"secret\":{},\"recovered\":{},\"probability\":{:.10},\"mode\":\"{}\",\"gateCount\":{},\"openQasm3\":\"{}\"}}",
        num_qubits,
        secret,
        recovered,
        prob,
        mode_str,
        circuit.get_gates().len(),
        escape_json_str(&qasm)
    ))
}

/// Runs Shor's quantum order-finding + continued-fractions factoring algorithm.
///
/// @param args Flags `--n <N>`, `--base <a>`, optional `--counting <t>`, optional `--seed <s>`.
/// @return JSON payload string or `Err(String)`.
fn handle_alg_shor(args: &[String]) -> Result<String, String> {
    let n = get_flag_usize(args, "--n")?.ok_or("Missing --n")?;
    let base = get_flag_usize(args, "--base")?.ok_or("Missing --base")?;
    let counting = get_flag_usize(args, "--counting")?.unwrap_or(8);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let report = run_shor_order_finding(n, base, counting, seed)?;
    let factors_json = match report.get_factors() {
        Some((p, q)) => format!("[{},{}]", p, q),
        None => "null".to_string(),
    };
    Ok(format!(
        "{{\"targetN\":{},\"baseA\":{},\"countingQubits\":{},\"workQubits\":{},\"circuitQubits\":{},\"foundOrder\":{},\"factors\":{},\"measuredPeak\":{},\"peakProbability\":{:.10}}}",
        report.get_target_n(),
        report.get_base_a(),
        report.get_counting_qubits(),
        report.get_work_qubits(),
        report.get_circuit_qubits(),
        report.get_found_order(),
        factors_json,
        report.get_measured_peak(),
        report.get_peak_probability()
    ))
}

/// Dispatches `crypto` subcommands for Teleportation, Superdense Coding, BB84, and CQ secrecy.
///
/// @param args Arguments following `crypto`.
/// @return JSON payload string or `Err(String)`.
fn handle_crypto(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err(
            "Usage: qlang crypto <teleport|superdense|bb84|key-rate|cq-secrecy> [flags]".to_string(),
        );
    }
    match args[0].as_str() {
        "teleport" => handle_crypto_teleport(&args[1..]),
        "superdense" => handle_crypto_superdense(&args[1..]),
        "bb84" => handle_crypto_bb84(&args[1..]),
        "key-rate" => handle_crypto_key_rate(&args[1..]),
        "cq-secrecy" => handle_crypto_cq_secrecy(&args[1..]),
        other => Err(format!("Unknown crypto subcommand '{}'", other)),
    }
}

/// Executes 4-branch Quantum Teleportation for Bloch angles `(--theta, --phi)`.
///
/// @param args Flags `--theta <rad>` and `--phi <rad>`.
/// @return JSON payload string or `Err(String)`.
fn handle_crypto_teleport(args: &[String]) -> Result<String, String> {
    let theta = get_flag_f64(args, "--theta")?.unwrap_or(1.1);
    let phi = get_flag_f64(args, "--phi")?.unwrap_or(0.7);
    let report = run_teleportation(theta, phi)?;
    let branches_json: Vec<String> = report
        .get_branches()
        .iter()
        .map(|b| {
            format!(
                "{{\"aliceBits\":[{},{}],\"probability\":{:.10},\"fidelity\":{:.12}}}",
                b.get_alice_bits().0,
                b.get_alice_bits().1,
                b.get_probability(),
                b.get_fidelity()
            )
        })
        .collect();
    Ok(format!(
        "{{\"theta\":{:.10},\"phi\":{:.10},\"minFidelity\":{:.12},\"branches\":[{}],\"openQasm3\":\"{}\"}}",
        theta,
        phi,
        report.get_min_fidelity(),
        branches_json.join(","),
        escape_json_str(report.get_circuit_qasm())
    ))
}

/// Executes Superdense Coding for classical bits `--b0` and `--b1`.
///
/// @param args Flags `--b0 <0|1>` and `--b1 <0|1>`.
/// @return JSON payload string or `Err(String)`.
fn handle_crypto_superdense(args: &[String]) -> Result<String, String> {
    let b0 = get_flag_usize(args, "--b0")?.unwrap_or(0) as u8;
    let b1 = get_flag_usize(args, "--b1")?.unwrap_or(0) as u8;
    let report = run_superdense_coding(b0, b1)?;
    Ok(format!(
        "{{\"sentBits\":[{},{}],\"decodedBits\":[{},{}],\"successProbability\":{:.12},\"gateCount\":{},\"openQasm3\":\"{}\"}}",
        report.get_sent_bits().0,
        report.get_sent_bits().1,
        report.get_decoded_bits().0,
        report.get_decoded_bits().1,
        report.get_success_probability(),
        report.get_gate_count(),
        escape_json_str(report.get_openqasm3())
    ))
}

/// Executes full BB84 QKD simulation with optional eavesdropper, noise, and Toeplitz extraction.
///
/// @param args Flags `--signals`, `--eavesdrop`, `--noise`, `--sample`, `--epsilon`, `--seed`.
/// @return JSON payload string or `Err(String)`.
fn handle_crypto_bb84(args: &[String]) -> Result<String, String> {
    let num_signals = get_flag_usize(args, "--signals")?.unwrap_or(2000);
    let eavesdrop_rate = get_flag_f64(args, "--eavesdrop")?.unwrap_or(0.0);
    let channel_noise = get_flag_f64(args, "--noise")?.unwrap_or(0.0);
    let sample_fraction = get_flag_f64(args, "--sample")?.unwrap_or(0.25);
    let epsilon_sec = get_flag_f64(args, "--epsilon")?.unwrap_or(1e-6);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let config = Bb84Config::new(
        num_signals,
        eavesdrop_rate,
        channel_noise,
        sample_fraction,
        epsilon_sec,
        seed,
    )?;
    let report = run_bb84(&config);
    Ok(format!(
        "{{\"numSignals\":{},\"siftedLength\":{},\"testSampleSize\":{},\"rawKeyLength\":{},\"observedQber\":{:.10},\"expectedQber\":{:.10},\"devetakWinterRate\":{:.10},\"interceptResendRate\":{:.10},\"finiteKeyLength\":{},\"aborted\":{},\"keysMatch\":{},\"extractedKeyHex\":\"{}\"}}",
        report.get_num_signals(),
        report.get_sifted_length(),
        report.get_test_sample_size(),
        report.get_raw_key_length(),
        report.get_observed_qber(),
        report.get_expected_qber(),
        report.get_devetak_winter_rate(),
        report.get_intercept_resend_rate(),
        report.get_finite_key_length(),
        report.is_aborted(),
        report.keys_match(),
        report.get_extracted_key_hex()
    ))
}

/// Evaluates analytical Devetak–Winter and intercept-and-resend BB84 key rates.
///
/// @param args Flags `--qber <Q>` and optional `--eavesdrop <r>`.
/// @return JSON payload string or `Err(String)`.
fn handle_crypto_key_rate(args: &[String]) -> Result<String, String> {
    let qber = get_flag_f64(args, "--qber")?.unwrap_or(0.0);
    let eavesdrop = get_flag_f64(args, "--eavesdrop")?.unwrap_or((4.0 * qber).min(1.0));
    Ok(format!(
        "{{\"qber\":{:.10},\"binaryEntropy\":{:.10},\"devetakWinterRate\":{:.10},\"interceptResendRate\":{:.10}}}",
        qber,
        binary_entropy(qber),
        devetak_winter_bb84_rate(qber),
        intercept_resend_rate(eavesdrop)
    ))
}

/// Evaluates canonical classical–quantum state secrecy (`perfect`, `leaked`, `partial`).
///
/// @param args Flag `--mode <perfect|leaked|partial>`.
/// @return JSON payload string or `Err(String)`.
fn handle_crypto_cq_secrecy(args: &[String]) -> Result<String, String> {
    let mode = get_flag_value(args, "--mode").unwrap_or_else(|| "perfect".to_string());
    let ensemble = match mode.as_str() {
        "perfect" => {
            let mix = DensityMatrix::maximally_mixed(2)?;
            vec![(0.5, mix.clone()), (0.5, mix)]
        }
        "leaked" => vec![
            (0.5, DensityMatrix::basis(2, 0)?),
            (0.5, DensityMatrix::basis(2, 1)?),
        ],
        "partial" => {
            let zero = DensityMatrix::basis(2, 0)?;
            let plus = DensityMatrix::plus();
            vec![(0.5, zero), (0.5, plus)]
        }
        other => {
            return Err(format!(
                "Unknown cq-secrecy mode '{}', expected perfect, leaked, or partial",
                other
            ));
        }
    };
    let report = analyze_cq_state(&ensemble)?;
    Ok(format!(
        "{{\"mode\":\"{}\",\"holevoChi\":{:.10},\"secrecyTraceDistance\":{:.10}}}",
        mode,
        report.get_holevo_chi(),
        report.get_secrecy_trace_distance()
    ))
}

/// Dispatches `qecc` subcommands for stabilizer codes, Knill–Laflamme, recovery, and noisy channels.
///
/// @param args Arguments following `qecc`.
/// @return JSON payload string or `Err(String)`.
fn handle_qecc(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Usage: qlang qecc <inspect|recover|discretize|noise> [flags]".to_string());
    }
    match args[0].as_str() {
        "inspect" => handle_qecc_inspect(&args[1..]),
        "recover" => handle_qecc_recover(&args[1..]),
        "discretize" => handle_qecc_discretize(&args[1..]),
        "noise" => handle_qecc_noise(&args[1..]),
        other => Err(format!("Unknown qecc subcommand '{}'", other)),
    }
}

/// Inspects a stabilizer code's parameters, generators, logical operators, Knill–Laflamme proof, and OpenQASM 3.0.
///
/// @param args Flag `--code <bit_flip_3|phase_flip_3|perfect_5|steane_7|shor_9>`.
/// @return JSON payload string or `Err(String)`.
fn handle_qecc_inspect(args: &[String]) -> Result<String, String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let kl_pairs = code.verify_knill_laflamme()?;
    let gens_json: Vec<String> = code
        .get_generators()
        .iter()
        .map(|g| format!("\"{}\"", g.to_compact_label()))
        .collect();
    let qasm = code.emit_encoding_qasm();
    Ok(format!(
        "{{\"code\":\"{}\",\"numPhysical\":{},\"distance\":{},\"logicalX\":\"{}\",\"logicalZ\":\"{}\",\"knillLaflammeVerified\":true,\"knillLaflammePairsChecked\":{},\"generators\":[{}],\"encodingOpenQasm3\":\"{}\"}}",
        code.get_family().get_name(),
        code.get_num_physical(),
        code.get_distance(),
        code.get_logical_x().to_compact_label(),
        code.get_logical_z().to_compact_label(),
        kl_pairs,
        gens_json.join(","),
        escape_json_str(&qasm)
    ))
}

/// Injects a single-qubit Pauli error (`X`, `Y`, `Z`) on `--qubit` and performs syndrome recovery.
///
/// @param args Flags `--code`, `--qubit`, `--error <I|X|Y|Z>`.
/// @return JSON payload string or `Err(String)`.
fn handle_qecc_recover(args: &[String]) -> Result<String, String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let qubit = get_flag_usize(args, "--qubit")?.unwrap_or(0);
    let err_str = get_flag_value(args, "--error").unwrap_or_else(|| "X".to_string());
    let op = match err_str.as_str() {
        "I" => PauliOp::I,
        "X" => PauliOp::X,
        "Y" => PauliOp::Y,
        "Z" => PauliOp::Z,
        other => {
            return Err(format!(
                "Unknown Pauli error '{}', expected I, X, Y, or Z",
                other
            ))
        }
    };
    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let report = code.inject_and_recover_pauli(
        Complex::new(0.6, 0.0),
        Complex::new(0.0, 0.8),
        qubit,
        op,
    )?;
    Ok(format!(
        "{{\"code\":\"{}\",\"error\":\"{}\",\"syndromeBits\":{},\"recovery\":\"{}\",\"recoveredFidelity\":{:.12}}}",
        report.get_code_name(),
        report.get_error_label(),
        report.get_syndrome_bits(),
        report.get_recovery_label(),
        report.get_recovered_fidelity()
    ))
}

/// Demonstrates discretization and recovery of a continuous rotation $R_x(\theta_x) R_z(\theta_z)$ on `--qubit`.
///
/// @param args Flags `--code`, `--qubit`, `--rx`, `--rz`.
/// @return JSON payload string or `Err(String)`.
fn handle_qecc_discretize(args: &[String]) -> Result<String, String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let qubit = get_flag_usize(args, "--qubit")?.unwrap_or(0);
    let rx = get_flag_f64(args, "--rx")?.unwrap_or(0.7);
    let rz = get_flag_f64(args, "--rz")?.unwrap_or(0.9);
    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let report = code.correct_continuous_rotation(
        Complex::new(0.6, 0.0),
        Complex::new(0.0, 0.8),
        qubit,
        rx,
        rz,
    )?;
    Ok(format!(
        "{{\"code\":\"{}\",\"qubit\":{},\"branchesObserved\":{},\"totalProbability\":{:.10},\"minBranchFidelity\":{:.12}}}",
        report.get_code_name(),
        report.get_qubit(),
        report.get_branches_observed(),
        report.get_total_probability(),
        report.get_min_branch_fidelity()
    ))
}

/// Evaluates logical vs. physical error rate under i.i.d. single-qubit noise channels.
///
/// @param args Flags `--code`, `--noise`, `--p`, `--trials`, `--seed`.
/// @return JSON payload string or `Err(String)`.
fn handle_qecc_noise(args: &[String]) -> Result<String, String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let noise_name = get_flag_value(args, "--noise").unwrap_or_else(|| "depolarizing".to_string());
    let physical_p = get_flag_f64(args, "--p")?.unwrap_or(0.05);
    let trials = get_flag_usize(args, "--trials")?.unwrap_or(5000);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let noise = NoiseModel::from_name(&noise_name)?;
    let report = code.simulate_noisy_channel(noise, physical_p, trials, seed)?;
    Ok(format!(
        "{{\"code\":\"{}\",\"noise\":\"{}\",\"physicalErrorRate\":{:.8},\"numTrials\":{},\"logicalSuccessRate\":{:.8},\"logicalErrorRate\":{:.8},\"unencodedFidelity\":{:.8},\"hasQeccAdvantage\":{}}}",
        report.get_code_name(),
        noise_name,
        report.get_physical_error_rate(),
        report.get_num_trials(),
        report.get_logical_success_rate(),
        report.get_logical_error_rate(),
        report.get_unencoded_fidelity(),
        report.has_qecc_advantage()
    ))
}

/// Dispatches `metrology` subcommands for SQL vs. Heisenberg scaling, phase inference, and QFIM.
///
/// @param args Arguments following `metrology`.
/// @return JSON payload string or `Err(String)`.
fn handle_metrology(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Usage: qlang metrology <scaling|infer|qfim> [flags]".to_string());
    }
    match args[0].as_str() {
        "scaling" => handle_metrology_scaling(&args[1..]),
        "infer" => handle_metrology_infer(&args[1..]),
        "qfim" => handle_metrology_qfim(&args[1..]),
        other => Err(format!("Unknown metrology subcommand '{}'", other)),
    }
}

/// Evaluates SQL (separable) vs. Heisenberg (GHZ) QFI and QCRB under optional dephasing noise.
///
/// @param args Flags `--qubits <n>` and optional `--dephasing <lambda>`.
/// @return JSON payload string or `Err(String)`.
fn handle_metrology_scaling(args: &[String]) -> Result<String, String> {
    let qubits = get_flag_usize(args, "--qubits")?.unwrap_or(4);
    let dephasing = get_flag_f64(args, "--dephasing")?.unwrap_or(0.0);
    let rep = compare_sql_vs_heisenberg(qubits, dephasing)?;
    Ok(format!(
        "{{\"numQubits\":{},\"dephasingLambda\":{:.8},\"sqlQfi\":{:.10},\"ghzQfi\":{:.10},\"sqlQcrbStd\":{:.10},\"ghzQcrbStd\":{:.10},\"quantumAdvantageRatio\":{:.10}}}",
        rep.get_num_qubits(),
        rep.get_dephasing_lambda(),
        rep.get_sql_qfi(),
        rep.get_ghz_qfi(),
        rep.get_sql_qcrb_std(),
        rep.get_ghz_qcrb_std(),
        rep.get_quantum_advantage_ratio()
    ))
}

/// Runs Frequentist MLE and Bayesian posterior phase estimation with QCRB comparison.
///
/// @param args Flags `--phase <phi>`, `--qubits <n>`, `--reps <mu>`, optional `--seed <s>`.
/// @return JSON payload string or `Err(String)`.
fn handle_metrology_infer(args: &[String]) -> Result<String, String> {
    let phase = get_flag_f64(args, "--phase")?.unwrap_or(0.5);
    let qubits = get_flag_usize(args, "--qubits")?.unwrap_or(1);
    let reps = get_flag_usize(args, "--reps")?.unwrap_or(1000);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let rep = run_phase_estimation_inference(phase, qubits, reps, seed)?;
    Ok(format!(
        "{{\"truePhase\":{:.10},\"numQubits\":{},\"repetitions\":{},\"plusCounts\":{},\"mleEstimate\":{:.10},\"bayesianMean\":{:.10},\"bayesianStd\":{:.10},\"classicalFisherInfo\":{:.10},\"quantumFisherInfo\":{:.10},\"qcrbStd\":{:.10}}}",
        rep.get_true_phase(),
        rep.get_num_qubits(),
        rep.get_repetitions(),
        rep.get_plus_counts(),
        rep.get_mle_estimate(),
        rep.get_bayesian_mean(),
        rep.get_bayesian_std(),
        rep.get_classical_fisher_info(),
        rep.get_quantum_fisher_info(),
        rep.get_qcrb_std()
    ))
}

/// Evaluates the 2x2 multi-parameter QFIM for Bloch angles $(\theta, \phi)$ on a pure or depolarized qubit.
///
/// @param args Optional flags `--theta <rad>` and `--noise <p>`.
/// @return JSON payload string or `Err(String)`.
fn handle_metrology_qfim(args: &[String]) -> Result<String, String> {
    let theta = get_flag_f64(args, "--theta")?.unwrap_or(std::f64::consts::FRAC_PI_2);
    let noise = get_flag_f64(args, "--noise")?.unwrap_or(0.0);
    let (sin_h, cos_h) = (theta / 2.0).sin_cos();
    let pure = DensityMatrix::from_ket(&[Complex::new(cos_h, 0.0), Complex::new(sin_h, 0.0)])?;
    let channel = QuantumChannel::depolarizing(noise)?;
    let state = channel.apply(&pure)?;

    let gy_half = Matrix::from_entries(
        2,
        2,
        vec![
            Complex::ZERO,
            Complex::new(0.0, -0.5),
            Complex::new(0.0, 0.5),
            Complex::ZERO,
        ],
    )?;
    let g_phi = Matrix::from_entries(
        2,
        2,
        vec![Complex::ZERO, Complex::ZERO, Complex::ZERO, Complex::ONE],
    )?;
    let d_theta = gy_half
        .mul(state.get_matrix())?
        .sub(&state.get_matrix().mul(&gy_half)?)?
        .scale(Complex::new(0.0, -1.0));
    let d_phi = g_phi
        .mul(state.get_matrix())?
        .sub(&state.get_matrix().mul(&g_phi)?)?
        .scale(Complex::new(0.0, -1.0));

    let qfim = quantum_fisher_information_matrix(&state, &[d_theta, d_phi])?;
    let det = qfim[0][0] * qfim[1][1] - qfim[0][1] * qfim[1][0];
    let is_sym = (qfim[0][1] - qfim[1][0]).abs() < 1e-12;
    Ok(format!(
        "{{\"theta\":{:.10},\"noise\":{:.8},\"qfim\":[[{:.10},{:.10}],[{:.10},{:.10}]],\"determinant\":{:.10},\"isSymmetric\":{}}}",
        theta, noise, qfim[0][0], qfim[0][1], qfim[1][0], qfim[1][1], det, is_sym
    ))
}

/// Dispatches `iqp` subcommands for hypergraph inspection, den Nest expectations, locked MMD², and BP variance.
///
/// @param args Arguments following `iqp`.
/// @return JSON payload string or `Err(String)`.
fn handle_iqp(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err("Usage: qlang iqp <inspect|expectation|mmd|grad-variance> [flags]".to_string());
    }
    match args[0].as_str() {
        "inspect" => handle_iqp_inspect(&args[1..]),
        "expectation" => handle_iqp_expectation(&args[1..]),
        "mmd" => handle_iqp_mmd(&args[1..]),
        "grad-variance" => handle_iqp_grad_variance(&args[1..]),
        other => Err(format!("Unknown iqp subcommand '{}'", other)),
    }
}

/// Inspects an IQP connectivity hypergraph and optionally emits elementary OpenQASM 3.0.
///
/// @param args Family and parameter flags.
/// @return JSON payload string or `Err(String)`.
fn handle_iqp_inspect(args: &[String]) -> Result<String, String> {
    let hg = build_cli_hypergraph(args)?;
    let include_qasm = args.iter().any(|a| a == "--qasm");
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let gens_json: Vec<String> = hg
        .get_generators()
        .iter()
        .map(|row| {
            let nums: Vec<String> = row.iter().map(|q| q.to_string()).collect();
            format!("[{}]", nums.join(","))
        })
        .collect();
    let qasm_json = if include_qasm {
        let theta = InitScheme::small_angle(0.1, seed)?.sample_theta(&hg)?;
        let circuit = build_iqp_circuit(hg.get_family_name(), &hg, &theta)?;
        format!("\"{}\"", escape_json_str(&emit_openqasm3(&circuit)))
    } else {
        "null".to_string()
    };
    Ok(format!(
        "{{\"family\":\"{}\",\"numQubits\":{},\"numGenerators\":{},\"averageQubitDegree\":{:.10},\"maxGeneratorWeight\":{},\"generators\":[{}],\"openQasm3\":{}}}",
        escape_json_str(hg.get_family_name()),
        hg.get_num_qubits(),
        hg.get_num_generators(),
        hg.average_qubit_degree(),
        hg.max_generator_weight(),
        gens_json.join(","),
        qasm_json
    ))
}

/// Evaluates classical den Nest Monte Carlo (and optional exact) Pauli-Z expectation $\langle Z_a \rangle_{q_\theta}$.
///
/// @param args Family, init, `--z-word`, `--samples`, `--exact`, and `--seed` flags.
/// @return JSON payload string or `Err(String)`.
fn handle_iqp_expectation(args: &[String]) -> Result<String, String> {
    let hg = build_cli_hypergraph(args)?;
    let init = build_cli_init_scheme(args)?;
    let z_word = parse_csv_usize(get_flag_value(args, "--z-word").as_deref().unwrap_or("0"))?;
    let samples = get_flag_usize(args, "--samples")?.unwrap_or(2048);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let compute_exact = args.iter().any(|a| a == "--exact");

    let theta = init.sample_theta(&hg)?;
    let est = iqp_expectation_mc(&hg, &theta, &z_word, samples, seed)?;
    let exact_json = if compute_exact {
        format!("{:.12}", iqp_expectation_exact(&hg, &theta, &z_word)?)
    } else {
        "null".to_string()
    };
    Ok(format!(
        "{{\"family\":\"{}\",\"initScheme\":\"{}\",\"numQubits\":{},\"numGenerators\":{},\"mcValue\":{:.10},\"mcStdError\":{:.10},\"activeGenerators\":{},\"exactValue\":{}}}",
        escape_json_str(hg.get_family_name()),
        init.get_name(),
        hg.get_num_qubits(),
        hg.get_num_generators(),
        est.get_value(),
        est.get_std_error(),
        est.get_active_generators(),
        exact_json
    ))
}

/// Evaluates the locked Gaussian squared MMD loss $\mathrm{MMD}^2_\sigma(p, q_\theta; G)$.
///
/// @param args Family, init, `--sigma`, `--a-samples`, `--z-samples`, and `--seed` flags.
/// @return JSON payload string or `Err(String)`.
fn handle_iqp_mmd(args: &[String]) -> Result<String, String> {
    let hg = build_cli_hypergraph(args)?;
    let init = build_cli_init_scheme(args)?;
    let sigma = get_flag_f64(args, "--sigma")?.unwrap_or(1.0);
    let a_samples = get_flag_usize(args, "--a-samples")?.unwrap_or(128);
    let z_samples = get_flag_usize(args, "--z-samples")?.unwrap_or(256);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let theta = init.sample_theta(&hg)?;
    let est = gaussian_mmd_squared_mc(&hg, &theta, &[], sigma, a_samples, z_samples, seed)?;
    Ok(format!(
        "{{\"family\":\"{}\",\"initScheme\":\"{}\",\"numQubits\":{},\"numGenerators\":{},\"sigma\":{:.8},\"tau\":{:.10},\"pSigma\":{:.10},\"mmdSquared\":{:.10},\"numASamples\":{},\"numZSamples\":{}}}",
        escape_json_str(hg.get_family_name()),
        init.get_name(),
        hg.get_num_qubits(),
        hg.get_num_generators(),
        est.get_sigma(),
        est.get_tau(),
        est.get_p_sigma(),
        est.get_mmd_squared(),
        est.get_num_a_samples(),
        est.get_num_z_samples()
    ))
}

/// Evaluates the barren-plateau gradient variance $\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]$.
///
/// @param args Family, init, `--sigma`, `--param-index`, `--trials`, `--a-samples`, `--z-samples`, `--seed`.
/// @return JSON payload string or `Err(String)`.
fn handle_iqp_grad_variance(args: &[String]) -> Result<String, String> {
    let hg = build_cli_hypergraph(args)?;
    let init = build_cli_init_scheme(args)?;
    let sigma = get_flag_f64(args, "--sigma")?.unwrap_or(1.0);
    let param_idx = get_flag_usize(args, "--param-index")?.unwrap_or(0);
    let trials = get_flag_usize(args, "--trials")?.unwrap_or(32);
    let a_samples = get_flag_usize(args, "--a-samples")?.unwrap_or(64);
    let z_samples = get_flag_usize(args, "--z-samples")?.unwrap_or(128);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let rep = estimate_mmd_gradient_variance(
        &hg, &init, &[], sigma, param_idx, trials, a_samples, z_samples, seed,
    )?;
    Ok(format!(
        "{{\"family\":\"{}\",\"initScheme\":\"{}\",\"numQubits\":{},\"numGenerators\":{},\"paramIndex\":{},\"sigma\":{:.8},\"tau\":{:.10},\"numTrials\":{},\"meanGradient\":{:.10},\"gradientVariance\":{:.12},\"gradientStd\":{:.10},\"meanMmdSquared\":{:.10},\"activeObservableFraction\":{:.8}}}",
        escape_json_str(rep.get_family()),
        rep.get_init_scheme(),
        rep.get_num_qubits(),
        rep.get_num_generators(),
        rep.get_param_index(),
        rep.get_sigma(),
        rep.get_tau(),
        rep.get_num_trials(),
        rep.get_mean_gradient(),
        rep.get_gradient_variance(),
        rep.get_gradient_std(),
        rep.get_mean_mmd_squared(),
        rep.get_active_observable_fraction()
    ))
}

/// Builds a `Hypergraph` from CLI/WASM flags (`--family`, `--n`, `--m`, `--avg-degree`, etc.).
///
/// @param args Flag slice.
/// @return Constructed `Hypergraph` or `Err(String)`.
fn build_cli_hypergraph(args: &[String]) -> Result<Hypergraph, String> {
    let family = get_flag_value(args, "--family").ok_or("Missing --family flag")?;
    let n = get_flag_usize(args, "--n")?.ok_or("Missing --n flag")?;
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    match family.as_str() {
        "product_state" => Hypergraph::product_state(n),
        "lattice2d" | "lattice_2d" => Hypergraph::lattice_2d(n),
        "complete" | "complete_graph" => Hypergraph::complete_graph(n),
        "erdos_renyi" => {
            let avg_deg = get_flag_f64(args, "--avg-degree")?.unwrap_or(2.0);
            Hypergraph::erdos_renyi(n, avg_deg, seed)
        }
        "bounded_degree" => {
            let m = get_flag_usize(args, "--m")?.unwrap_or(n);
            let max_w = get_flag_usize(args, "--max-weight")?.unwrap_or(3);
            let max_d = get_flag_usize(args, "--max-degree")?.unwrap_or(4);
            Hypergraph::bounded_degree(n, m, max_w, max_d, seed)
        }
        "dense" => {
            let m = get_flag_usize(args, "--m")?.unwrap_or(n);
            let exp_w = get_flag_f64(args, "--expected-weight")?.unwrap_or((n as f64) * 0.5);
            Hypergraph::dense(n, m, exp_w, seed)
        }
        "community" => {
            let m = get_flag_usize(args, "--m")?.unwrap_or(n);
            let blocks = get_flag_usize(args, "--blocks")?.unwrap_or(2);
            let p_in = get_flag_f64(args, "--p-intra")?.unwrap_or(0.6);
            let p_out = get_flag_f64(args, "--p-inter")?.unwrap_or(0.1);
            Hypergraph::community(n, m, blocks, p_in, p_out, seed)
        }
        "symmetric" => {
            let m = get_flag_usize(args, "--m")?.unwrap_or(n);
            let parity = get_flag_value(args, "--parity").unwrap_or_else(|| "even".to_string());
            Hypergraph::symmetric(n, m, &parity, seed)
        }
        other => Err(format!("Unknown hypergraph family '{}'", other)),
    }
}

/// Builds an `InitScheme` from CLI/WASM flags (`--init`, `--std`, `--low`, `--high`, `--const`, `--seed`).
///
/// @param args Flag slice.
/// @return Constructed `InitScheme` or `Err(String)`.
fn build_cli_init_scheme(args: &[String]) -> Result<InitScheme, String> {
    let scheme = get_flag_value(args, "--init").unwrap_or_else(|| "uniform".to_string());
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    match scheme.as_str() {
        "uniform" => {
            let low = get_flag_f64(args, "--low")?.unwrap_or(-std::f64::consts::PI);
            let high = get_flag_f64(args, "--high")?.unwrap_or(std::f64::consts::PI);
            InitScheme::uniform(low, high, seed)
        }
        "small_angle" => {
            let std = get_flag_f64(args, "--std")?.unwrap_or(0.1);
            InitScheme::small_angle(std, seed)
        }
        "zeros" => Ok(InitScheme::Zeros),
        "constant" => {
            let val = get_flag_f64(args, "--const")?.unwrap_or(0.1);
            Ok(InitScheme::Constant(val))
        }
        other => Err(format!(
            "Unknown --init scheme '{}', expected uniform, small_angle, zeros, or constant",
            other
        )),
    }
}

/// Parses a comma-separated list of non-negative integers (e.g., `"0,2,3"`).
///
/// @param raw Comma-separated string.
/// @return Vector of `usize` indices or `Err(String)`.
fn parse_csv_usize(raw: &str) -> Result<Vec<usize>, String> {
    let mut out = Vec::new();
    for token in raw.split(',').filter(|s| !s.trim().is_empty()) {
        let val = token
            .trim()
            .parse::<usize>()
            .map_err(|_| format!("Invalid integer '{}' in comma-separated list", token))?;
        out.push(val);
    }
    Ok(out)
}

/// Builds a `Graph` from command flags (`--kind complete|cycle|hypercube|brickwork|edges`).
///
/// @param args Flag slice.
/// @return Constructed `Graph` or `Err(String)`.
fn build_cli_graph(args: &[String]) -> Result<Graph, String> {
    let kind = get_flag_value(args, "--kind").ok_or("Missing --kind flag")?;
    match kind.as_str() {
        "complete" => Graph::complete(get_flag_usize(args, "--n")?.ok_or("Missing --n")?),
        "cycle" => Graph::cycle(get_flag_usize(args, "--n")?.ok_or("Missing --n")?),
        "hypercube" => Graph::hypercube(get_flag_usize(args, "--n")?.ok_or("Missing --n")?),
        "brickwork" => {
            let rows = get_flag_usize(args, "--rows")?.ok_or("Missing --rows")?;
            let cols = get_flag_usize(args, "--cols")?.ok_or("Missing --cols")?;
            Graph::brickwork(rows, cols)
        }
        "edges" => {
            let n = get_flag_usize(args, "--n")?.ok_or("Missing --n")?;
            let raw = get_flag_value(args, "--edges").unwrap_or_default();
            let mut edges = Vec::new();
            for pair in raw.split(',').filter(|s| !s.trim().is_empty()) {
                let parts: Vec<&str> = pair.split('-').collect();
                if parts.len() != 2 {
                    return Err(format!("Invalid edge token '{}', expected u-v", pair));
                }
                let u = parts[0]
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid vertex '{}'", parts[0]))?;
                let v = parts[1]
                    .trim()
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid vertex '{}'", parts[1]))?;
                edges.push((u, v));
            }
            Graph::from_edges(n, &edges)
        }
        other => Err(format!("Unknown graph kind '{}'", other)),
    }
}

/// Builds one of the canonical standardized MBQC patterns (`hadamard`, `j`, `phase`, `cnot`, `j-compose`).
///
/// @param gate Gate name.
/// @param alpha Primary rotation angle in radians.
/// @param beta Secondary angle for `j-compose`.
/// @return Standardized `Pattern` or `Err(String)`.
fn build_named_mbqc_pattern(gate: &str, alpha: f64, beta: f64) -> Result<Pattern, String> {
    match gate {
        "hadamard" => Ok(Pattern::hadamard()),
        "j" => Ok(Pattern::j_gate(alpha)),
        "phase" => Pattern::phase_gate(alpha),
        "cnot" => Pattern::cnot(),
        "j-compose" => {
            let step1 = Pattern::compose_serial(&Pattern::j_gate(beta), &Pattern::hadamard())?;
            let step2 = Pattern::compose_serial(&step1, &Pattern::j_gate(alpha))?;
            step2.standardize()
        }
        other => Err(format!("Unknown MBQC pattern '{}'", other)),
    }
}

/// Creates a normalized non-trivial complex probe ket of length `dim` for determinism checks.
///
/// @param dim Hilbert space dimension $2^{|I|}$.
/// @return Normalized `Vec<Complex>`.
fn make_probe_ket(dim: usize) -> Vec<Complex> {
    let mut ket: Vec<Complex> = (0..dim)
        .map(|i| Complex::new((i as f64) + 1.0, 0.5 * ((i % 2) as f64)))
        .collect();
    let norm = ket.iter().map(|z| z.norm_sq()).sum::<f64>().sqrt();
    for z in &mut ket {
        *z = z.scale(1.0 / norm);
    }
    ket
}

/// Extracts the string value following a named flag `--flag value`.
///
/// @param args Argument slice.
/// @param flag Exact flag string (e.g., `"--kind"`).
/// @return `Some(String)` if found, else `None`.
fn get_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
}

/// Parses an optional floating-point flag value.
///
/// @param args Argument slice.
/// @param flag Exact flag string.
/// @return `Ok(Some(f64))`, `Ok(None)`, or `Err(String)`.
fn get_flag_f64(args: &[String], flag: &str) -> Result<Option<f64>, String> {
    match get_flag_value(args, flag) {
        Some(raw) => raw
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("Invalid float for {}: '{}'", flag, raw)),
        None => Ok(None),
    }
}

/// Parses an optional unsigned integer flag value.
///
/// @param args Argument slice.
/// @param flag Exact flag string.
/// @return `Ok(Some(usize))`, `Ok(None)`, or `Err(String)`.
fn get_flag_usize(args: &[String], flag: &str) -> Result<Option<usize>, String> {
    match get_flag_value(args, flag) {
        Some(raw) => raw
            .parse::<usize>()
            .map(Some)
            .map_err(|_| format!("Invalid integer for {}: '{}'", flag, raw)),
        None => Ok(None),
    }
}

/// Parses an optional `u64` flag value.
///
/// @param args Argument slice.
/// @param flag Exact flag string.
/// @return `Ok(Some(u64))`, `Ok(None)`, or `Err(String)`.
fn get_flag_u64(args: &[String], flag: &str) -> Result<Option<u64>, String> {
    match get_flag_value(args, flag) {
        Some(raw) => raw
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("Invalid u64 for {}: '{}'", flag, raw)),
        None => Ok(None),
    }
}

/// Escapes quotes, backslashes, and control characters for JSON string values.
///
/// @param raw Raw string slice.
/// @return JSON-escaped string.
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

/// Handles `transpile --code "<ql>" [--name N] [--target linear|grid|heavy-hex|all-to-all] [--basis elementary|ibm-eagle|ibm-heron|ionq] [--dd] [--qasm]`.
///
/// Synthesizes all opaque unitaries/state-preps, routes via CFG-aware SABRE onto the selected
/// coupling map, translates to the target native basis, optionally inserts dynamical decoupling
/// refocusing pulses (`--dd`), and returns either OpenQASM 3.0 (`--qasm`) or a JSON report.
///
/// @param args Arguments following `transpile`.
/// @return OpenQASM 3.0 or JSON string, or `Err(String)`.
fn handle_transpile(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang transpile <file.ql | --code \"...\"> [--target linear|grid|heavy-hex|all-to-all] [--basis elementary|ibm-eagle|ibm-heron|ionq] [--dd] [--qasm]".to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let target_kind =
        get_flag_value(args, "--target").unwrap_or_else(|| "all-to-all".to_string());
    let basis_override = get_flag_value(args, "--basis");
    let options = parse_compile_options(args)?;
    let enable_dd = args.iter().any(|a| a == "--dd");
    let emit_qasm_only = args.iter().any(|a| a == "--qasm");

    let compiled = compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    let circuit = compiled.get_optimized_circuit();
    let target = build_cli_hardware_target(
        &target_kind,
        basis_override.as_deref(),
        circuit.get_num_qubits(),
    )?;

    let outcome = transpile_circuit_with_dd(circuit, &target, enable_dd)?;
    if emit_qasm_only {
        Ok(emit_openqasm3(outcome.get_circuit()))
    } else {
        Ok(outcome.to_json(target.get_name(), target.get_basis().get_name(), true))
    }
}

/// Handles `resources --code "<ql>" [--name N] [--target linear|grid|heavy-hex|all-to-all] [--basis ...]`.
///
/// Evaluates honest hardware resource metrics (CNOT count, T-count, two-qubit depth, NISQ fidelity)
/// and Abstraction Cliff warnings without hiding opaque block complexity.
///
/// @param args Arguments following `resources`.
/// @return JSON resource report string or `Err(String)`.
fn handle_resources(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang resources <file.ql | --code \"...\"> [--target linear|grid|heavy-hex|all-to-all]".to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let target_kind =
        get_flag_value(args, "--target").unwrap_or_else(|| "heavy-hex".to_string());
    let basis_override = get_flag_value(args, "--basis");
    let options = parse_compile_options(args)?;

    let compiled = compile_source_with_options(&name, &source, &options).map_err(|e| e.to_string())?;
    let circuit = compiled.get_optimized_circuit();
    let target = build_cli_hardware_target(
        &target_kind,
        basis_override.as_deref(),
        circuit.get_num_qubits(),
    )?;

    let estimate = estimate_resources(circuit, &target, None);
    Ok(format!(
        "{{\"circuitName\":\"{}\",\"target\":\"{}\",\"basis\":\"{}\",\"resources\":{}}}",
        escape_json_str(circuit.get_name()),
        escape_json_str(target.get_name()),
        escape_json_str(target.get_basis().get_name()),
        estimate.to_json()
    ))
}

/// Handles `param-shift --code "<ql>" --param <idx|name> --values "v0,v1,..." [--shift S] [--shots N] [--seed S]`.
///
/// Evaluates the bound circuit at `values`, the shifted pair at $\vec{\theta} \pm s e_i$,
/// and the exact analytic parameter-shift gradient (applying the chain rule across all gate
/// occurrences of the target parameter).
///
/// @param args Arguments following `param-shift`.
/// @return JSON payload string with bound probabilities, shifted energies, and exact gradients.
fn handle_param_shift(args: &[String]) -> Result<String, String> {
    let source = get_flag_value(args, "--code").ok_or_else(|| {
        "Usage: qlang param-shift --code \"<ql>\" --param <idx> --values \"v0,v1,...\" [--shift S] [--shots N] [--seed S]"
            .to_string()
    })?;
    let name = get_flag_value(args, "--name").unwrap_or_else(|| "inline_program".to_string());
    let param_raw =
        get_flag_value(args, "--param").ok_or_else(|| "Missing --param flag".to_string())?;
    let values_raw =
        get_flag_value(args, "--values").ok_or_else(|| "Missing --values flag".to_string())?;
    let shift = get_flag_f64(args, "--shift")?.unwrap_or(FRAC_PI_2);
    let shots = get_flag_usize(args, "--shots")?.unwrap_or(DEFAULT_SHOTS);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let values = parse_csv_f64(&values_raw)?;
    let compiled = compile_source(&name, &source).map_err(|e| e.to_string())?;
    let circuit = compiled.get_optimized_circuit();
    let params = circuit.get_params();
    if params.is_empty() {
        return Err(format!(
            "Circuit '{}' declares no symbolic parameters for param-shift",
            name
        ));
    }

    let param_idx = match param_raw.parse::<usize>() {
        Ok(idx) => {
            if idx >= params.len() {
                return Err(format!(
                    "Parameter index {} out of bounds ({} parameter(s) declared)",
                    idx,
                    params.len()
                ));
            }
            idx
        }
        Err(_) => params
            .iter()
            .position(|p| p.get_name() == param_raw)
            .ok_or_else(|| {
                format!(
                    "Unknown parameter '{}' in circuit '{}' (expected index 0..{} or declared name)",
                    param_raw,
                    name,
                    params.len()
                )
            })?,
    };
    let param_id = ParamId::new(param_idx);
    let param_name = params[param_idx].get_name();

    let bound_center = circuit.bind(&values)?;
    let center_probs = extract_exact_probabilities(&bound_center, shots, seed)?;
    let center_z0 = expectation_z0(&center_probs);
    let center_p0 = center_probs.first().copied().unwrap_or(0.0);

    let (plus_circuit, minus_circuit) = circuit.parameter_shift_pair(param_id, &values, shift)?;
    let plus_probs = extract_exact_probabilities(&plus_circuit, shots, seed)?;
    let minus_probs = extract_exact_probabilities(&minus_circuit, shots, seed)?;
    let plus_z0 = expectation_z0(&plus_probs);
    let minus_z0 = expectation_z0(&minus_probs);

    let shift_terms = circuit.parameter_shift_terms(param_id, &values, shift)?;
    let num_terms = shift_terms.len();
    let mut grad_probs = vec![0.0f64; center_probs.len()];
    let mut grad_z0 = 0.0f64;
    for (weight, term_plus, term_minus) in &shift_terms {
        let p_plus = extract_exact_probabilities(term_plus, shots, seed)?;
        let p_minus = extract_exact_probabilities(term_minus, shots, seed)?;
        for (dst, (&pp, &pm)) in grad_probs
            .iter_mut()
            .zip(p_plus.iter().zip(p_minus.iter()))
        {
            *dst += weight * (pp - pm);
        }
        grad_z0 += weight * (expectation_z0(&p_plus) - expectation_z0(&p_minus));
    }
    let grad_p0 = grad_probs.first().copied().unwrap_or(0.0);

    Ok(format!(
        "{{\"circuitName\":\"{}\",\"paramIndex\":{},\"paramName\":\"{}\",\"paramValue\":{:.10},\"shift\":{:.10},\"numTerms\":{},\"shots\":{},\"seed\":{},\"expectationZ0\":{:.12},\"plusExpectationZ0\":{:.12},\"minusExpectationZ0\":{:.12},\"gradientExpectationZ0\":{:.12},\"probZero\":{:.12},\"gradientProbZero\":{:.12},\"probabilities\":[{}],\"plusProbabilities\":[{}],\"minusProbabilities\":[{}],\"gradientProbabilities\":[{}]}}",
        escape_json_str(circuit.get_name()),
        param_idx,
        escape_json_str(param_name),
        values[param_idx],
        shift,
        num_terms,
        shots,
        seed,
        center_z0,
        plus_z0,
        minus_z0,
        grad_z0,
        center_p0,
        grad_p0,
        format_f64_csv(&center_probs),
        format_f64_csv(&plus_probs),
        format_f64_csv(&minus_probs),
        format_f64_csv(&grad_probs)
    ))
}

/// Extracts exact computational-basis probabilities from a bound `Circuit` (preferring its first readout).
///
/// @param circuit Bound numeric `Circuit`.
/// @param shots Shot count passed to `run_simulation`.
/// @param seed Deterministic RNG seed.
/// @return Vector of exact probabilities summing to 1.0, or `Err(String)`.
fn extract_exact_probabilities(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<Vec<f64>, String> {
    let report = run_simulation(circuit, shots, seed)?;
    if let Some(first) = report.get_outcomes().first() {
        Ok(first.get_probabilities().to_vec())
    } else {
        let state = Statevector::simulate(circuit)?;
        Ok(state.get_amplitudes().iter().map(|a| a.norm_sq()).collect())
    }
}

/// Computes the $\langle Z_0 \rangle = \sum_x (-1)^{x_0} p_x$ expectation value from basis probabilities.
///
/// @param probs Probability distribution indexed by computational basis integer $x$.
/// @return Expectation value in `[-1.0, 1.0]`.
fn expectation_z0(probs: &[f64]) -> f64 {
    probs
        .iter()
        .enumerate()
        .map(|(x, &p)| if (x & 1) == 0 { p } else { -p })
        .sum()
}

/// Formats a slice of `f64` values as a comma-separated JSON number sequence.
///
/// @param values Floating-point slice.
/// @return Comma-separated formatted string.
fn format_f64_csv(values: &[f64]) -> String {
    values
        .iter()
        .map(|v| format!("{:.12}", v))
        .collect::<Vec<String>>()
        .join(",")
}

/// Parses a comma-separated list of finite floating-point values (e.g., `"0.5,1.2,-0.3"`).
///
/// @param raw Comma-separated string.
/// @return Vector of `f64` values or `Err(String)`.
fn parse_csv_f64(raw: &str) -> Result<Vec<f64>, String> {
    let mut out = Vec::new();
    for token in raw.split(',').filter(|s| !s.trim().is_empty()) {
        let val = token
            .trim()
            .parse::<f64>()
            .map_err(|_| format!("Invalid float '{}' in comma-separated list", token))?;
        if !val.is_finite() {
            return Err(format!(
                "Non-finite float '{}' in comma-separated list",
                token
            ));
        }
        out.push(val);
    }
    Ok(out)
}

/// Constructs a `HardwareTarget` from CLI `--target` and optional `--basis` flags.
///
/// Automatically sizes parametric topologies (`linear`, `grid`, `all-to-all`) to accommodate
/// `min_qubits` while keeping `heavy-hex` fixed to the 16-qubit IBM Guadalupe patch.
///
/// @param target_kind Topology name (`"linear"`, `"grid"`, `"heavy-hex"`, `"all-to-all"`).
/// @param basis_override Optional `NativeBasis` name override.
/// @param min_qubits Minimum qubit count required by the compiled circuit.
/// @return `Ok(HardwareTarget)` or `Err(String)` on unknown topology or basis.
fn build_cli_hardware_target(
    target_kind: &str,
    basis_override: Option<&str>,
    min_qubits: usize,
) -> Result<HardwareTarget, String> {
    let n = min_qubits.max(2);
    let mut target = match target_kind.to_ascii_lowercase().as_str() {
        "all-to-all" | "all_to_all" | "ionq" => HardwareTarget::all_to_all(n)?,
        "linear" | "linear-chain" | "linear_chain" => HardwareTarget::linear_chain(n)?,
        "grid" | "grid-2d" | "grid_2d" => {
            let cols = (n as f64).sqrt().ceil() as usize;
            let rows = n.div_ceil(cols).max(1);
            HardwareTarget::grid_2d(rows, cols)?
        }
        "heavy-hex" | "heavy_hex" | "heavy-hex-small" => HardwareTarget::heavy_hex_small(),
        other => {
            return Err(format!(
                "Unknown --target '{}', expected linear, grid, heavy-hex, or all-to-all",
                other
            ));
        }
    };
    if let Some(basis_name) = basis_override {
        target = target.with_basis(NativeBasis::from_name(basis_name)?);
    }
    Ok(target)
}

/// Parses optional `--uncompute-strategy space|gate|balanced:<K>` into `CompileOptions`.
///
/// @param args Command flag slice.
/// @return `Ok(CompileOptions)` or `Err(String)` on invalid strategy syntax.
fn parse_compile_options(args: &[String]) -> Result<CompileOptions, String> {
    let strategy = match get_flag_value(args, "--uncompute-strategy") {
        Some(raw) => UncomputeStrategy::from_name(&raw)?,
        None => UncomputeStrategy::SpaceOptimal,
    };
    Ok(CompileOptions::new(strategy))
}

/// Handles `pebble --steps <N> [--budget <K>] [--strategy space|gate|balanced:<K>]`.
///
/// Solves Bennett's reversible pebble game on an `N`-step chain and returns a JSON report
/// detailing peak ancillas, compute/uncompute counts, and space–time frontier comparisons
/// against `GateOptimal` and `SpaceOptimal`.
///
/// @param args Arguments following `pebble`.
/// @return JSON string describing the pebble schedule and space–time metrics.
fn handle_pebble(args: &[String]) -> Result<String, String> {
    let steps = get_flag_usize(args, "--steps")?.ok_or_else(|| {
        "Usage: qlang pebble --steps <N> [--budget <K>] [--strategy space|gate|balanced:<K>]"
            .to_string()
    })?;
    let dag = PebbleDag::linear_chain(steps)?;
    let strategy = if let Some(budget) = get_flag_usize(args, "--budget")? {
        if budget == 0 {
            return Err("Balanced ancilla budget must be at least 1".to_string());
        }
        UncomputeStrategy::Balanced(budget)
    } else if let Some(raw) = get_flag_value(args, "--strategy") {
        UncomputeStrategy::from_name(&raw)?
    } else {
        UncomputeStrategy::SpaceOptimal
    };

    let schedule = dag.solve_for_dag(strategy)?;
    let gate_opt = dag.solve_for_dag(UncomputeStrategy::GateOptimal)?;
    let space_opt = dag.solve_for_dag(UncomputeStrategy::SpaceOptimal)?;
    let min_ancillas = PebbleDag::min_chain_ancillas(steps);
    let overhead_ratio = if gate_opt.get_total_steps() > 0 {
        (schedule.get_total_steps() as f64) / (gate_opt.get_total_steps() as f64)
    } else {
        1.0
    };
    let ancilla_savings = gate_opt
        .get_peak_ancillas()
        .saturating_sub(schedule.get_peak_ancillas());

    let actions_json: Vec<String> = schedule
        .get_actions()
        .iter()
        .map(|a| format!("\"{}\"", a.to_compact_label()))
        .collect();
    let budget_json = match strategy {
        UncomputeStrategy::Balanced(k) => k.to_string(),
        _ => "null".to_string(),
    };

    Ok(format!(
        "{{\"steps\":{},\"strategy\":\"{}\",\"budget\":{},\"minAncillas\":{},\"peakAncillas\":{},\"totalComputeSteps\":{},\"totalUncomputeSteps\":{},\"totalSteps\":{},\"gateOptimalAncillas\":{},\"gateOptimalSteps\":{},\"spaceOptimalAncillas\":{},\"spaceOptimalSteps\":{},\"ancillaSavings\":{},\"gateOverheadRatio\":{:.6},\"actions\":[{}]}}",
        steps,
        escape_json_str(&strategy.get_name()),
        budget_json,
        min_ancillas,
        schedule.get_peak_ancillas(),
        schedule.get_total_compute_steps(),
        schedule.get_total_uncompute_steps(),
        schedule.get_total_steps(),
        gate_opt.get_peak_ancillas(),
        gate_opt.get_total_steps(),
        space_opt.get_peak_ancillas(),
        space_opt.get_total_steps(),
        ancilla_savings,
        overhead_ratio,
        actions_json.join(",")
    ))
}

/// Handles `manybody <inspect|parent|spt|dmrg> [flags]` for 1D MPS theory, parent Hamiltonians,
/// SPT phase classification ($H^2(G, U(1))$), and two-site variational DMRG.
///
/// @param args Arguments following `manybody`.
/// @return Valid JSON payload string or `Err(String)` on unknown subcommand/model or invalid flags.
fn handle_manybody(args: &[String]) -> Result<String, String> {
    if args.is_empty() {
        return Err(
            "Usage: qlang manybody <inspect|parent|spt|dmrg> [flags]".to_string(),
        );
    }
    match args[0].as_str() {
        "inspect" => handle_manybody_inspect(&args[1..]),
        "parent" => handle_manybody_parent(&args[1..]),
        "spt" => handle_manybody_spt(&args[1..]),
        "dmrg" => handle_manybody_dmrg(&args[1..]),
        other => Err(format!(
            "Unknown manybody subcommand '{}'. Expected inspect, parent, spt, or dmrg.",
            other
        )),
    }
}

/// Resolves a named built-in translation-invariant MPS (`aklt`, `ghz`, `cluster`, `product`).
///
/// @param model Model identifier string.
/// @return `Ok(TranslationInvariantMps)` or `Err(String)` on unknown model.
fn build_named_ti_mps(model: &str) -> Result<TranslationInvariantMps, String> {
    match model.to_ascii_lowercase().as_str() {
        "aklt" => Ok(TranslationInvariantMps::aklt()),
        "ghz" => Ok(TranslationInvariantMps::ghz(2)),
        "cluster" | "cluster-1d" | "cluster_1d" => Ok(TranslationInvariantMps::cluster_1d()),
        "product" | "product-spin1" | "product_spin1" => {
            Ok(TranslationInvariantMps::product_spin1())
        }
        other => Err(format!(
            "Unknown MPS model '{}'. Expected aklt, ghz, cluster, or product.",
            other
        )),
    }
}

/// Handles `manybody inspect --model aklt|ghz|cluster|product [--max-block 3]`.
///
/// @param args Arguments following `manybody inspect`.
/// @return JSON report combining transfer-matrix spectrum and Condition C1 injectivity ranks.
fn handle_manybody_inspect(args: &[String]) -> Result<String, String> {
    let model = get_flag_value(args, "--model").ok_or_else(|| {
        "Usage: qlang manybody inspect --model aklt|ghz|cluster|product [--max-block 3]".to_string()
    })?;
    let max_block = get_flag_usize(args, "--max-block")?.unwrap_or(3);
    let mps = build_named_ti_mps(&model)?;
    let transfer = mps.analyze_transfer_matrix()?;
    let injectivity = mps.check_injectivity(max_block)?;

    Ok(format!(
        "{{\"model\":\"{}\",\"physicalDim\":{},\"bondDim\":{},\"transferMatrix\":{},\"injectivity\":{}}}",
        escape_json_str(mps.get_name()),
        mps.get_physical_dim(),
        mps.get_bond_dim(),
        transfer.to_json(),
        injectivity.to_json()
    ))
}

/// Handles `manybody parent --model aklt|ghz|cluster|product [--block 2] [--sites 4]`.
///
/// @param args Arguments following `manybody parent`.
/// @return JSON serialization of `ParentHamiltonianReport`.
fn handle_manybody_parent(args: &[String]) -> Result<String, String> {
    let model = get_flag_value(args, "--model").ok_or_else(|| {
        "Usage: qlang manybody parent --model aklt|ghz|cluster|product [--block 2] [--sites 4]"
            .to_string()
    })?;
    let block = get_flag_usize(args, "--block")?.unwrap_or(2);
    let sites = get_flag_usize(args, "--sites")?.unwrap_or(4);
    let mps = build_named_ti_mps(&model)?;
    let report = mps.analyze_parent_hamiltonian(block, sites)?;
    Ok(report.to_json())
}

/// Handles `manybody spt --model aklt|product|cluster [--max-r 6]`.
///
/// @param args Arguments following `manybody spt`.
/// @return JSON serialization of `SptPhaseReport`.
fn handle_manybody_spt(args: &[String]) -> Result<String, String> {
    let model = get_flag_value(args, "--model").ok_or_else(|| {
        "Usage: qlang manybody spt --model aklt|product|cluster [--max-r 6]".to_string()
    })?;
    let max_r = get_flag_usize(args, "--max-r")?.unwrap_or(6);
    let mps = build_named_ti_mps(&model)?;
    let report = analyze_spt_phase(&mps, max_r)?;
    Ok(report.to_json())
}

/// Handles `manybody dmrg --model tfim|heisenberg|aklt [--sites 8] [--max-bond 16] [--sweeps 6] [--j 1.0] [--h 1.0] [--jz 1.0] [--cutoff 1e-12] [--seed 42]`.
///
/// @param args Arguments following `manybody dmrg`.
/// @return JSON serialization of `DmrgReport`.
fn handle_manybody_dmrg(args: &[String]) -> Result<String, String> {
    let model = get_flag_value(args, "--model").ok_or_else(|| {
        "Usage: qlang manybody dmrg --model tfim|heisenberg|aklt [--sites 8] [--max-bond 16] [--sweeps 6] [--j 1.0] [--h 1.0] [--seed 42]"
            .to_string()
    })?;
    let sites = get_flag_usize(args, "--sites")?.unwrap_or(8);
    let max_bond = get_flag_usize(args, "--max-bond")?.unwrap_or(16);
    let sweeps = get_flag_usize(args, "--sweeps")?.unwrap_or(6);
    let j = get_flag_f64(args, "--j")?.unwrap_or(1.0);
    let h = get_flag_f64(args, "--h")?.unwrap_or(1.0);
    let jz = get_flag_f64(args, "--jz")?.unwrap_or(j);
    let cutoff = get_flag_f64(args, "--cutoff")?.unwrap_or(DEFAULT_MPS_SVD_CUTOFF);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let mpo = match model.to_ascii_lowercase().as_str() {
        "tfim" | "ising" => Mpo::transverse_field_ising(sites, j, h)?,
        "heisenberg" | "xxz" | "xxx" => Mpo::heisenberg_xxz(sites, j, jz)?,
        "aklt" => Mpo::aklt_chain(sites)?,
        other => {
            return Err(format!(
                "Unknown DMRG model '{}'. Expected tfim, heisenberg, or aklt.",
                other
            ));
        }
    };

    let report = run_two_site_dmrg(&mpo, max_bond, sweeps, cutoff, seed)?;
    Ok(report.to_json())
}
