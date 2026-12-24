//! Command-line interface (`qlang`) for compiling, checking, verifying, and simulating `.ql` programs.
//!
//! Subcommands:
//! - `check <file.ql>`: Parse and run static type + affine no-cloning checks.
//! - `run <file.ql> [--shots N] [--seed S] [--json]`: Compile, optimize, and simulate.
//! - `eval --code "<ql>" [--shots N] [--seed S] [--json]`: Compile and simulate inline code.
//! - `qasm <file.ql> | --code "<ql>"`: Emit optimized OpenQASM 3.0.
//! - `emit-ts <file.ql> [--out <file.ts>]`: Emit typed TypeScript bindings.
//! - `verify <file.ql>`: Differentially verify unoptimized vs. optimized statevectors.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang, std::env, std::fs, std::path::Path, std::process

use q_lang::algorithms::adiabatic::{run_adiabatic_grover, run_adiabatic_maxcut};
use q_lang::algorithms::bernstein_vazirani::{synthesize_bernstein_vazirani, OracleMode};
use q_lang::algorithms::shor::run_shor_order_finding;
use q_lang::codegen::qasm::emit_openqasm3;
use q_lang::crypto::bb84::{
    analyze_cq_state, binary_entropy, devetak_winter_bb84_rate, intercept_resend_rate, run_bb84,
    Bb84Config,
};
use q_lang::crypto::protocols::{run_superdense_coding, run_teleportation};
use q_lang::ir::circuit::{Circuit, ReadoutKind};
use q_lang::ir::graph::Graph;
use q_lang::mbqc::blind::{run_ubqc_protocol1, run_vubqc_verification};
use q_lang::mbqc::calculus::{OpenGraph, Pattern};
use q_lang::mbqc::graph_state::{
    build_graph_state_circuit, stabilizer_generators, verify_graph_state_stabilizers, PauliOp,
};
use q_lang::mbqc::simulator::verify_strong_determinism;
use q_lang::metrology::fisher::{
    compare_sql_vs_heisenberg, quantum_fisher_information_matrix, run_phase_estimation_inference,
};
use q_lang::qecc::stabilizer::{CodeFamily, NoiseModel, StabilizerCode};
use q_lang::qit::channel::{Povm, QuantumChannel};
use q_lang::qit::matrix::Matrix;
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::{SimulationReport, DEFAULT_SEED};
use q_lang::simulator::statevector::Statevector;
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source};
use std::collections::BTreeSet;
use std::env;
use std::f64::consts::FRAC_1_SQRT_2;
use std::fs;
use std::path::Path;
use std::process;

/// Default number of measurement shots when `--shots` is not provided.
const DEFAULT_SHOTS: usize = 1024;

/// CLI entry point dispatching subcommands and exiting with non-zero status on error.
fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let result = match args[0].as_str() {
        "check" => handle_check(&args[1..]),
        "run" => handle_run(&args[1..]),
        "eval" => handle_eval(&args[1..]),
        "qasm" => handle_qasm(&args[1..]),
        "emit-ts" => handle_emit_ts(&args[1..]),
        "verify" => handle_verify(&args[1..]),
        "qit" => handle_qit(&args[1..]),
        "mbqc" => handle_mbqc(&args[1..]),
        "alg" => handle_alg(&args[1..]),
        "crypto" => handle_crypto(&args[1..]),
        "qecc" => handle_qecc(&args[1..]),
        "metrology" => handle_metrology(&args[1..]),
        unknown => Err(format!(
            "Unknown subcommand '{}'. Run 'qlang --help' for usage.",
            unknown
        )),
    };

    if let Err(err) = result {
        eprintln!("{}", err);
        process::exit(1);
    }
}

/// Prints concise CLI usage instructions to stdout.
fn print_usage() {
    println!(
        "q-lang compiler & statevector simulator (v0.1.0)\n\n\
         USAGE:\n\
         \tqlang check <file.ql | --code \"...\">\n\
         \tqlang run <file.ql> [--shots N] [--seed S] [--json]\n\
         \tqlang eval --code \"<ql source>\" [--shots N] [--seed S] [--json]\n\
         \tqlang qasm <file.ql | --code \"...\">\n\
         \tqlang emit-ts <file.ql> [--out <file.ts>]\n\
         \tqlang verify <file.ql>\n\
         \tqlang qit <channel|apply|analyze-state|compare|usd> [flags]\n\
         \tqlang mbqc <graph-state|pattern|ubqc|vubqc> [flags]\n\
         \tqlang alg <maxcut|adiabatic-grover|bv|shor> [flags]\n\
         \tqlang crypto <teleport|superdense|bb84|key-rate|cq-secrecy> [flags]\n\
         \tqlang qecc <inspect|recover|discretize|noise> [flags]\n\
         \tqlang metrology <scaling|infer|qfim> [flags]"
    );
}

/// Handles `qlang check` by running syntax, type, and no-cloning verification.
///
/// @param args Arguments following `check`.
/// @return `Ok(())` on valid program or `Err(String)` with diagnostics.
fn handle_check(args: &[String]) -> Result<(), String> {
    let (_, source) = load_source_arg(args)?;
    check_source(&source).map_err(|e| e.to_string())?;
    println!("OK: syntax, static types, and quantum no-cloning checks passed.");
    Ok(())
}

/// Handles `qlang run <file.ql>` by compiling, optimizing, simulating, and printing results.
///
/// @param args Arguments following `run`.
/// @return `Ok(())` or `Err(String)`.
fn handle_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: qlang run <file.ql> [--shots N] [--seed S] [--json]".to_string());
    }
    let path = &args[0];
    let source = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
    let name = extract_program_name(path);
    let (shots, seed, as_json) = parse_run_flags(&args[1..])?;
    let (compiled, report) =
        compile_and_run(&name, &source, shots, seed).map_err(|e| e.to_string())?;

    if as_json {
        println!("{}", report.to_json());
    } else {
        print_human_report(&name, compiled.get_optimization_report(), &report);
    }
    Ok(())
}

/// Handles `qlang eval --code "..."` for inline execution and TypeScript SDK integration.
///
/// @param args Arguments following `eval`.
/// @return `Ok(())` or `Err(String)`.
fn handle_eval(args: &[String]) -> Result<(), String> {
    let mut code: Option<String> = None;
    let mut rest = Vec::new();
    let mut i = 0usize;
    while i < args.len() {
        if args[i] == "--code" {
            let val = args
                .get(i + 1)
                .ok_or_else(|| "Missing source string after --code".to_string())?;
            code = Some(val.clone());
            i += 2;
        } else {
            rest.push(args[i].clone());
            i += 1;
        }
    }
    let source = code.ok_or_else(|| "Usage: qlang eval --code \"<source>\" [--shots N] [--seed S] [--json]".to_string())?;
    let (shots, seed, as_json) = parse_run_flags(&rest)?;
    let (compiled, report) =
        compile_and_run("inline_program", &source, shots, seed).map_err(|e| e.to_string())?;

    if as_json {
        println!("{}", report.to_json());
    } else {
        print_human_report("inline_program", compiled.get_optimization_report(), &report);
    }
    Ok(())
}

/// Handles `qlang qasm` by emitting optimized OpenQASM 3.0 to stdout.
///
/// @param args Arguments following `qasm`.
/// @return `Ok(())` or `Err(String)`.
fn handle_qasm(args: &[String]) -> Result<(), String> {
    let (name, source) = load_source_arg(args)?;
    let compiled = compile_source(&name, &source).map_err(|e| e.to_string())?;
    print!("{}", compiled.get_openqasm3());
    Ok(())
}

/// Handles `qlang emit-ts <file.ql> [--out <file.ts>]` by emitting typed TypeScript bindings.
///
/// @param args Arguments following `emit-ts`.
/// @return `Ok(())` or `Err(String)`.
fn handle_emit_ts(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: qlang emit-ts <file.ql> [--out <file.ts>]".to_string());
    }
    let path = &args[0];
    let source = fs::read_to_string(path)
        .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
    let name = extract_program_name(path);
    let compiled = compile_source(&name, &source).map_err(|e| e.to_string())?;

    let mut out_path: Option<String> = None;
    let mut i = 1usize;
    while i < args.len() {
        if args[i] == "--out" {
            out_path = Some(
                args.get(i + 1)
                    .ok_or_else(|| "Missing path after --out".to_string())?
                    .clone(),
            );
            i += 2;
        } else {
            return Err(format!("Unknown flag '{}'", args[i]));
        }
    }

    if let Some(target) = out_path {
        fs::write(&target, compiled.get_typescript())
            .map_err(|e| format!("Failed to write '{}': {}", target, e))?;
        println!("Wrote TypeScript bindings to {}", target);
    } else {
        print!("{}", compiled.get_typescript());
    }
    Ok(())
}

/// Handles `qlang verify <file.ql>` proving optimizer equivalence via statevector fidelity.
///
/// @param args Arguments following `verify`.
/// @return `Ok(())` or `Err(String)`.
fn handle_verify(args: &[String]) -> Result<(), String> {
    let (name, source) = load_source_arg(args)?;
    let (compiled, fidelity) = compile_and_verify(&name, &source).map_err(|e| e.to_string())?;
    let opt = compiled.get_optimization_report();
    println!(
        "VERIFIED '{}': fidelity = {:.12} (gates: {} -> {}, depth: {} -> {})",
        name,
        fidelity,
        opt.get_gates_before(),
        opt.get_gates_after(),
        opt.get_depth_before(),
        opt.get_depth_after()
    );
    Ok(())
}

/// Loads `.ql` source either from a file path or from `--code "<source>"`.
///
/// @param args Slice of CLI arguments.
/// @return `(program_name, source_text)` tuple or `Err(String)`.
fn load_source_arg(args: &[String]) -> Result<(String, String), String> {
    if args.is_empty() {
        return Err("Expected a .ql file path or --code \"<source>\"".to_string());
    }
    if args[0] == "--code" {
        let code = args
            .get(1)
            .ok_or_else(|| "Missing source string after --code".to_string())?;
        Ok(("inline_program".to_string(), code.clone()))
    } else {
        let path = &args[0];
        let source = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
        Ok((extract_program_name(path), source))
    }
}

/// Extracts a clean stem name from a `.ql` file path.
///
/// @param path File path string.
/// @return File stem or `"program"` fallback.
fn extract_program_name(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("program")
        .to_string()
}

/// Parses optional `--shots N`, `--seed S`, and `--json` flags.
///
/// @param flags Flag slice.
/// @return `(shots, seed, as_json)` tuple or `Err(String)`.
fn parse_run_flags(flags: &[String]) -> Result<(usize, u64, bool), String> {
    let mut shots = DEFAULT_SHOTS;
    let mut seed = DEFAULT_SEED;
    let mut as_json = false;
    let mut i = 0usize;
    while i < flags.len() {
        match flags[i].as_str() {
            "--shots" => {
                let raw = flags
                    .get(i + 1)
                    .ok_or_else(|| "Missing integer after --shots".to_string())?;
                shots = raw
                    .parse::<usize>()
                    .map_err(|_| format!("Invalid --shots value '{}'", raw))?;
                i += 2;
            }
            "--seed" => {
                let raw = flags
                    .get(i + 1)
                    .ok_or_else(|| "Missing integer after --seed".to_string())?;
                seed = raw
                    .parse::<u64>()
                    .map_err(|_| format!("Invalid --seed value '{}'", raw))?;
                i += 2;
            }
            "--json" => {
                as_json = true;
                i += 1;
            }
            other => return Err(format!("Unknown flag '{}'", other)),
        }
    }
    Ok((shots, seed, as_json))
}

/// Prints a formatted human-readable summary of compilation and simulation outcomes.
///
/// @param name Program name.
/// @param opt Optimization report.
/// @param report Simulation report.
fn print_human_report(
    name: &str,
    opt: &q_lang::optimize::passes::OptimizationReport,
    report: &SimulationReport,
) {
    println!("=== q-lang run: {} ===", name);
    println!(
        "Qubits: {} | Gates: {} -> {} | Depth: {} -> {} | Shots: {} | Trace/Norm^2: {:.9} | Mode: {} | Purity: {:.6}",
        report.get_num_qubits(),
        opt.get_gates_before(),
        opt.get_gates_after(),
        opt.get_depth_before(),
        opt.get_depth_after(),
        report.get_shots(),
        report.get_norm_squared(),
        if report.is_noisy() { "density-matrix" } else { "statevector" },
        report.get_purity()
    );
    if let Some(entropy) = report.get_von_neumann_entropy() {
        if report.is_noisy() {
            println!("von Neumann entropy: {:.6} bits", entropy);
        }
    }
    for outcome in report.get_outcomes() {
        println!("\nReadout '{}':", outcome.get_name());
        match outcome.get_kind() {
            ReadoutKind::GraphWalk {
                algorithm,
                marked_vertices,
                ..
            } => {
                println!(
                    "  Algorithm: {} | Marked vertices: {:?}",
                    algorithm, marked_vertices
                );
                if let Some(p) = outcome.get_marked_success_probability() {
                    println!("  Marked success probability: {:.4}%", p * 100.0);
                }
            }
            ReadoutKind::QuantumSearch {
                marked_indices,
                iterations,
                ..
            } => {
                println!(
                    "  Grover iterations: {} | Marked indices: {:?}",
                    iterations, marked_indices
                );
                if let Some(p) = outcome.get_marked_success_probability() {
                    println!("  Marked success probability: {:.4}%", p * 100.0);
                }
            }
            ReadoutKind::PhaseEstimation {
                precision_qubits,
                expected_phase,
            } => {
                println!(
                    "  Precision qubits: {} | Expected phase: {:.6}",
                    precision_qubits, expected_phase
                );
                if let Some(est) = outcome.get_estimated_phase() {
                    println!("  Estimated phase: {:.6}", est);
                }
            }
            ReadoutKind::Povm { label, effects, .. } => {
                println!("  POVM: '{}' ({} effects)", label, effects.len());
            }
            ReadoutKind::Bitstring => {}
        }
        println!(
            "  Most likely state: {} (|{}⟩, p = {:.4}%)",
            outcome.get_most_likely_state(),
            outcome.format_bitstring(outcome.get_most_likely_state()),
            outcome.get_most_likely_probability() * 100.0
        );
    }
}

/// Dispatches `qlang qit` subcommands for channels, Choi matrices, Stinespring dilations, and state analysis.
///
/// @param args Arguments following `qit`.
/// @return `Ok(())` on success, or `Err(String)` on invalid flags or domain errors.
fn handle_qit(args: &[String]) -> Result<(), String> {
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
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qit_channel(args: &[String]) -> Result<(), String> {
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
    println!(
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
    );
    Ok(())
}

/// Applies a quantum channel via both Kraus form and Stinespring dilation, verifying agreement.
///
/// @param args Flags `--kind`, optional `--param`, `--state`, optional `--state-param`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qit_apply(args: &[String]) -> Result<(), String> {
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

    println!(
        "{{\"output\":{},\"complementary\":{},\"outputPurity\":{:.10},\"outputEntropy\":{:.10},\"stinespringMatchesKraus\":{}}}",
        out_kraus.get_matrix().to_json(),
        env_state.get_matrix().to_json(),
        out_kraus.purity(),
        out_kraus.von_neumann_entropy()?,
        matches
    );
    Ok(())
}

/// Analyzes a named quantum state's purity, entropy, PPT, negativity, concurrence, and CHSH value.
///
/// @param args Flags `--state <name>` and optional `--param <float>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qit_analyze_state(args: &[String]) -> Result<(), String> {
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

    println!(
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
    );
    Ok(())
}

/// Compares two named density matrices by trace distance and Uhlmann–Jozsa fidelity.
///
/// @param args Flags `--state-a`, `--state-b`, optional `--param-a`, `--param-b`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qit_compare(args: &[String]) -> Result<(), String> {
    let name_a = get_flag_value(args, "--state-a").ok_or("Missing --state-a flag")?;
    let name_b = get_flag_value(args, "--state-b").ok_or("Missing --state-b flag")?;
    let param_a = get_flag_f64(args, "--param-a")?.unwrap_or(0.5);
    let param_b = get_flag_f64(args, "--param-b")?.unwrap_or(0.5);

    let rho = build_named_state(&name_a, param_a)?;
    let sigma = build_named_state(&name_b, param_b)?;
    let td = rho.trace_distance(&sigma)?;
    let fid = rho.fidelity(&sigma)?;
    println!(
        "{{\"traceDistance\":{:.10},\"fidelity\":{:.10},\"fidelitySquared\":{:.10}}}",
        td,
        fid,
        fid * fid
    );
    Ok(())
}

/// Evaluates the optimal Unambiguous State Discrimination (USD) POVM on $|0\rangle$ and $|+\rangle$.
///
/// @return `Ok(())` printing JSON probabilities to stdout, or `Err(String)`.
fn handle_qit_usd() -> Result<(), String> {
    let povm = Povm::usd_zero_vs_plus()?;
    let zero = DensityMatrix::basis(2, 0)?;
    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])?;
    let p_zero = povm.probabilities(&zero)?;
    let p_plus = povm.probabilities(&plus)?;
    println!(
        "{{\"onZero\":[{:.10},{:.10},{:.10}],\"onPlus\":[{:.10},{:.10},{:.10}]}}",
        p_zero[0], p_zero[1], p_zero[2], p_plus[0], p_plus[1], p_plus[2]
    );
    Ok(())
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
        "completely_dephasing" => QuantumChannel::completely_dephasing(2),
        other => Err(format!("Unknown channel kind '{}'", other)),
    }
}

/// Instantiates a canonical 1- or 2-qubit `DensityMatrix` by name.
///
/// @param name State identifier (`basis0`, `basis1`, `plus`, `maximally_mixed`, `bell_phi_plus`, `bell_psi_minus`, `werner`).
/// @param param Optional parameter (visibility $p$ for Werner states).
/// @return Validated `DensityMatrix` or `Err(String)`.
fn build_named_state(name: &str, param: f64) -> Result<DensityMatrix, String> {
    match name {
        "basis0" => DensityMatrix::basis(2, 0),
        "basis1" => DensityMatrix::basis(2, 1),
        "plus" => DensityMatrix::from_ket(&[
            Complex::new(FRAC_1_SQRT_2, 0.0),
            Complex::new(FRAC_1_SQRT_2, 0.0),
        ]),
        "maximally_mixed" => DensityMatrix::maximally_mixed(2),
        "bell_phi_plus" => Ok(DensityMatrix::bell_phi_plus()),
        "bell_psi_minus" => Ok(DensityMatrix::bell_psi_minus()),
        "werner" => DensityMatrix::werner(param),
        other => Err(format!("Unknown state '{}'", other)),
    }
}

/// Extracts the string value following a named CLI flag `--flag value`.
///
/// @param args CLI argument slice.
/// @param flag Exact flag string (e.g., `"--kind"`).
/// @return `Some(String)` if found, else `None`.
fn get_flag_value(args: &[String], flag: &str) -> Option<String> {
    args.windows(2)
        .find(|pair| pair[0] == flag)
        .map(|pair| pair[1].clone())
}

/// Parses an optional floating-point CLI flag value.
///
/// @param args CLI argument slice.
/// @param flag Exact flag string (e.g., `"--param"`).
/// @return `Ok(Some(f64))` if present, `Ok(None)` if absent, or `Err(String)` on parse failure.
fn get_flag_f64(args: &[String], flag: &str) -> Result<Option<f64>, String> {
    match get_flag_value(args, flag) {
        Some(raw) => raw
            .parse::<f64>()
            .map(Some)
            .map_err(|_| format!("Invalid float for {}: '{}'", flag, raw)),
        None => Ok(None),
    }
}

/// Parses an optional unsigned integer CLI flag value.
///
/// @param args CLI argument slice.
/// @param flag Exact flag string (e.g., `"--rounds"`).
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

/// Parses an optional `u64` CLI flag value.
///
/// @param args CLI argument slice.
/// @param flag Exact flag string (e.g., `"--seed"`).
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

/// Dispatches `qlang mbqc` subcommands for graph states, Measurement Calculus, UBQC, and VUBQC.
///
/// @param args Arguments following `mbqc`.
/// @return `Ok(())` or `Err(String)`.
fn handle_mbqc(args: &[String]) -> Result<(), String> {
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
/// @param args Flags describing graph family (`--kind`, `--n`, `--rows`, `--cols`, `--edges`).
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_mbqc_graph_state(args: &[String]) -> Result<(), String> {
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

    println!(
        "{{\"numVertices\":{},\"numEdges\":{},\"allStabilizersVerified\":true,\"stabilizers\":[{}],\"openQasm3\":\"{}\"}}",
        graph.get_num_vertices(),
        graph.get_num_edges(),
        stab_json.join(","),
        escape_cli_json(&qasm)
    );
    Ok(())
}

/// Builds, standardizes, flow-checks, and verifies strong determinism for an MBQC pattern.
///
/// @param args Flags `--gate <hadamard|j|phase|cnot|j-compose>`, optional `--alpha`, `--beta`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_mbqc_pattern(args: &[String]) -> Result<(), String> {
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

    println!(
        "{{\"gate\":\"{}\",\"numQubits\":{},\"isStandardized\":{},\"hasCausalFlow\":{},\"totalBranches\":{},\"totalProbability\":{:.10},\"minBranchFidelity\":{:.10},\"isStronglyDeterministic\":{},\"calculus\":\"{}\"}}",
        gate,
        pattern.get_num_qubits(),
        pattern.is_standardized(),
        has_flow,
        det.get_total_branches(),
        det.get_total_probability(),
        det.get_min_branch_fidelity(),
        det.is_strongly_deterministic(),
        escape_cli_json(&pattern.format_calculus())
    );
    Ok(())
}

/// Runs UBQC Protocol 1 on a standardized MBQC pattern and reports correctness and blindness metrics.
///
/// @param args Flags `--gate`, optional `--alpha`, `--beta`, `--seed`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_mbqc_ubqc(args: &[String]) -> Result<(), String> {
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
    println!(
        "{{\"gate\":\"{}\",\"correctnessFidelity\":{:.12},\"blindnessTraceDistance\":{:.12},\"announcedAngles\":{{{}}}}}",
        gate,
        report.get_correctness_fidelity(),
        report.get_blindness_trace_distance(),
        angles_json.join(",")
    );
    Ok(())
}

/// Runs VUBQC trap-and-dummy verification rounds on a brickwork graph.
///
/// @param args Flags `--rows`, `--cols`, `--trap`, `--rounds`, `--cheat`, optional `--seed`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_mbqc_vubqc(args: &[String]) -> Result<(), String> {
    let rows = get_flag_usize(args, "--rows")?.unwrap_or(2);
    let cols = get_flag_usize(args, "--cols")?.unwrap_or(5);
    let trap = get_flag_usize(args, "--trap")?.unwrap_or(2);
    let rounds = get_flag_usize(args, "--rounds")?.unwrap_or(20);
    let cheat = get_flag_f64(args, "--cheat")?.unwrap_or(0.0);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let graph = Graph::brickwork(rows, cols)?;
    let report = run_vubqc_verification(&graph, trap, rounds, cheat, seed)?;
    println!(
        "{{\"rows\":{},\"cols\":{},\"trapVertex\":{},\"numRounds\":{},\"trapsPassed\":{},\"trapsFailed\":{},\"accepted\":{},\"cheatProbability\":{:.6}}}",
        rows,
        cols,
        trap,
        report.get_num_rounds(),
        report.get_traps_passed(),
        report.get_traps_failed(),
        report.is_accepted(),
        report.get_cheat_probability()
    );
    Ok(())
}

/// Builds a `Graph` from CLI flags (`--kind complete|cycle|hypercube|brickwork|edges`).
///
/// @param args CLI flag slice.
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
/// @param beta Secondary angle for `j-compose` ($J(\alpha) \circ J(0) \circ J(\beta) = J(\alpha+\beta)$).
/// @return Standardized `Pattern` or `Err(String)`.
fn build_named_mbqc_pattern(gate: &str, alpha: f64, beta: f64) -> Result<Pattern, String> {
    match gate {
        "hadamard" => Ok(Pattern::hadamard()),
        "j" => Ok(Pattern::j_gate(alpha)),
        "phase" => Pattern::phase_gate(alpha),
        "cnot" => Pattern::cnot(),
        "j-compose" => {
            // Note 03 identity: J(alpha) J(0) J(beta) = J(alpha + beta).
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

/// Escapes quotes, backslashes, and newlines for JSON string values in CLI output.
///
/// @param raw Raw string.
/// @return JSON-escaped string.
fn escape_cli_json(raw: &str) -> String {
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

/// Dispatches `qlang alg` subcommands for MaxCut AQC, Adiabatic Grover, Bernstein–Vazirani, and Shor.
///
/// @param args Arguments following `alg`.
/// @return `Ok(())` or `Err(String)`.
fn handle_alg(args: &[String]) -> Result<(), String> {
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

/// Runs Adiabatic MaxCut on a CLI-specified `Graph` and prints JSON solution and gap metrics.
///
/// @param args Graph flags plus `--time <T>` and `--steps <M>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_alg_maxcut(args: &[String]) -> Result<(), String> {
    let graph = build_cli_graph(args)?;
    let total_time = get_flag_f64(args, "--time")?.unwrap_or(6.0);
    let steps = get_flag_usize(args, "--steps")?.unwrap_or(48);
    let report = run_adiabatic_maxcut(&graph, total_time, steps)?;
    let gap_json = match report.get_minimum_spectral_gap() {
        Some(g) => format!("{:.10}", g),
        None => "null".to_string(),
    };
    println!(
        "{{\"bestPartition\":{},\"bestCutValue\":{},\"optimalCutValue\":{},\"bestPartitionProbability\":{:.10},\"optimalSubspaceProbability\":{:.10},\"numQubits\":{},\"gateCount\":{},\"minimumSpectralGap\":{}}}",
        report.get_best_partition(),
        report.get_best_cut_value(),
        report.get_optimal_cut_value(),
        report.get_best_partition_probability(),
        report.get_optimal_subspace_probability(),
        report.get_num_qubits(),
        report.get_gate_count(),
        gap_json
    );
    Ok(())
}

/// Runs 2D Adiabatic Grover search with either linear or Roland–Cerf local schedule.
///
/// @param args Flags `--n <N>`, `--time <T>`, `--steps <M>`, optional `--local`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_alg_adiabatic_grover(args: &[String]) -> Result<(), String> {
    let n = get_flag_usize(args, "--n")?.unwrap_or(64);
    let total_time = get_flag_f64(args, "--time")?.unwrap_or(100.0);
    let steps = get_flag_usize(args, "--steps")?.unwrap_or(400);
    let local = args.iter().any(|a| a == "--local");
    let report = run_adiabatic_grover(n, total_time, steps, local)?;
    println!(
        "{{\"searchSpaceSize\":{},\"analyticalMinGap\":{:.10},\"totalTime\":{:.6},\"usedLocalSchedule\":{},\"markedProbability\":{:.10}}}",
        report.get_search_space_size(),
        report.get_analytical_min_gap(),
        report.get_total_time(),
        report.used_local_schedule(),
        report.get_marked_probability()
    );
    Ok(())
}

/// Runs single-query Bernstein–Vazirani in either phase-oracle or bit-oracle kickback mode.
///
/// @param args Flags `--qubits <n>`, `--secret <a>`, optional `--mode <phase|bit>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_alg_bv(args: &[String]) -> Result<(), String> {
    let num_qubits = get_flag_usize(args, "--qubits")?.ok_or("Missing --qubits")?;
    let secret = get_flag_usize(args, "--secret")?.ok_or("Missing --secret")?;
    let mode_str = get_flag_value(args, "--mode").unwrap_or_else(|| "phase".to_string());
    let mode = match mode_str.as_str() {
        "phase" => OracleMode::PhaseOracle,
        "bit" => OracleMode::BitOracleKickback,
        other => return Err(format!("Unknown --mode '{}', expected 'phase' or 'bit'", other)),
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

    println!(
        "{{\"numQubits\":{},\"secret\":{},\"recovered\":{},\"probability\":{:.10},\"mode\":\"{}\",\"gateCount\":{},\"openQasm3\":\"{}\"}}",
        num_qubits,
        secret,
        recovered,
        prob,
        mode_str,
        circuit.get_gates().len(),
        escape_cli_json(&qasm)
    );
    Ok(())
}

/// Runs Shor's quantum order-finding + continued-fractions factoring algorithm.
///
/// @param args Flags `--n <N>`, `--base <a>`, optional `--counting <t>`, optional `--seed <s>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_alg_shor(args: &[String]) -> Result<(), String> {
    let n = get_flag_usize(args, "--n")?.ok_or("Missing --n")?;
    let base = get_flag_usize(args, "--base")?.ok_or("Missing --base")?;
    let counting = get_flag_usize(args, "--counting")?.unwrap_or(8);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let report = run_shor_order_finding(n, base, counting, seed)?;
    let factors_json = match report.get_factors() {
        Some((p, q)) => format!("[{},{}]", p, q),
        None => "null".to_string(),
    };
    println!(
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
    );
    Ok(())
}

/// Dispatches `qlang crypto` subcommands for Teleportation, Superdense Coding, BB84, and CQ secrecy.
///
/// @param args Arguments following `crypto`.
/// @return `Ok(())` or `Err(String)`.
fn handle_crypto(args: &[String]) -> Result<(), String> {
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
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_crypto_teleport(args: &[String]) -> Result<(), String> {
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
    println!(
        "{{\"theta\":{:.10},\"phi\":{:.10},\"minFidelity\":{:.12},\"branches\":[{}],\"openQasm3\":\"{}\"}}",
        theta,
        phi,
        report.get_min_fidelity(),
        branches_json.join(","),
        escape_cli_json(report.get_circuit_qasm())
    );
    Ok(())
}

/// Executes Superdense Coding for classical bits `--b0` and `--b1`.
///
/// @param args Flags `--b0 <0|1>` and `--b1 <0|1>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_crypto_superdense(args: &[String]) -> Result<(), String> {
    let b0 = get_flag_usize(args, "--b0")?.unwrap_or(0) as u8;
    let b1 = get_flag_usize(args, "--b1")?.unwrap_or(0) as u8;
    let report = run_superdense_coding(b0, b1)?;
    println!(
        "{{\"sentBits\":[{},{}],\"decodedBits\":[{},{}],\"successProbability\":{:.12},\"gateCount\":{},\"openQasm3\":\"{}\"}}",
        report.get_sent_bits().0,
        report.get_sent_bits().1,
        report.get_decoded_bits().0,
        report.get_decoded_bits().1,
        report.get_success_probability(),
        report.get_gate_count(),
        escape_cli_json(report.get_openqasm3())
    );
    Ok(())
}

/// Executes full BB84 QKD simulation with optional eavesdropper, noise, and Toeplitz extraction.
///
/// @param args Flags `--signals`, `--eavesdrop`, `--noise`, `--sample`, `--epsilon`, `--seed`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_crypto_bb84(args: &[String]) -> Result<(), String> {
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
    println!(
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
    );
    Ok(())
}

/// Evaluates analytical Devetak–Winter and intercept-and-resend BB84 key rates.
///
/// @param args Flags `--qber <Q>` and optional `--eavesdrop <r>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_crypto_key_rate(args: &[String]) -> Result<(), String> {
    let qber = get_flag_f64(args, "--qber")?.unwrap_or(0.0);
    let eavesdrop = get_flag_f64(args, "--eavesdrop")?.unwrap_or((4.0 * qber).min(1.0));
    println!(
        "{{\"qber\":{:.10},\"binaryEntropy\":{:.10},\"devetakWinterRate\":{:.10},\"interceptResendRate\":{:.10}}}",
        qber,
        binary_entropy(qber),
        devetak_winter_bb84_rate(qber),
        intercept_resend_rate(eavesdrop)
    );
    Ok(())
}

/// Evaluates canonical classical–quantum state secrecy (`perfect`, `leaked`, `partial`).
///
/// @param args Flag `--mode <perfect|leaked|partial>`.
/// @return `Ok(())` printing JSON Holevo chi and secrecy trace distance.
fn handle_crypto_cq_secrecy(args: &[String]) -> Result<(), String> {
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
            let plus = DensityMatrix::from_ket(&[
                Complex::new(FRAC_1_SQRT_2, 0.0),
                Complex::new(FRAC_1_SQRT_2, 0.0),
            ])?;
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
    println!(
        "{{\"mode\":\"{}\",\"holevoChi\":{:.10},\"secrecyTraceDistance\":{:.10}}}",
        mode,
        report.get_holevo_chi(),
        report.get_secrecy_trace_distance()
    );
    Ok(())
}

/// Dispatches `qlang qecc` subcommands for stabilizer codes, Knill–Laflamme, recovery, and noisy channels.
///
/// @param args Arguments following `qecc`.
/// @return `Ok(())` or `Err(String)`.
fn handle_qecc(args: &[String]) -> Result<(), String> {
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
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qecc_inspect(args: &[String]) -> Result<(), String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let kl_pairs = code.verify_knill_laflamme()?;
    let gens_json: Vec<String> = code
        .get_generators()
        .iter()
        .map(|g| format!("\"{}\"", g.to_compact_label()))
        .collect();
    let qasm = code.emit_encoding_qasm();
    println!(
        "{{\"code\":\"{}\",\"numPhysical\":{},\"distance\":{},\"logicalX\":\"{}\",\"logicalZ\":\"{}\",\"knillLaflammeVerified\":true,\"knillLaflammePairsChecked\":{},\"generators\":[{}],\"encodingOpenQasm3\":\"{}\"}}",
        code.get_family().get_name(),
        code.get_num_physical(),
        code.get_distance(),
        code.get_logical_x().to_compact_label(),
        code.get_logical_z().to_compact_label(),
        kl_pairs,
        gens_json.join(","),
        escape_cli_json(&qasm)
    );
    Ok(())
}

/// Injects a single-qubit Pauli error (`X`, `Y`, `Z`) on `--qubit` and performs syndrome recovery.
///
/// @param args Flags `--code`, `--qubit`, `--error <I|X|Y|Z>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qecc_recover(args: &[String]) -> Result<(), String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let qubit = get_flag_usize(args, "--qubit")?.unwrap_or(0);
    let err_str = get_flag_value(args, "--error").unwrap_or_else(|| "X".to_string());
    let op = match err_str.as_str() {
        "I" => PauliOp::I,
        "X" => PauliOp::X,
        "Y" => PauliOp::Y,
        "Z" => PauliOp::Z,
        other => return Err(format!("Unknown Pauli error '{}', expected I, X, Y, or Z", other)),
    };
    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let report = code.inject_and_recover_pauli(
        Complex::new(0.6, 0.0),
        Complex::new(0.0, 0.8),
        qubit,
        op,
    )?;
    println!(
        "{{\"code\":\"{}\",\"error\":\"{}\",\"syndromeBits\":{},\"recovery\":\"{}\",\"recoveredFidelity\":{:.12}}}",
        report.get_code_name(),
        report.get_error_label(),
        report.get_syndrome_bits(),
        report.get_recovery_label(),
        report.get_recovered_fidelity()
    );
    Ok(())
}

/// Demonstrates discretization and recovery of a continuous rotation $R_x(\theta_x) R_z(\theta_z)$ on `--qubit`.
///
/// @param args Flags `--code`, `--qubit`, `--rx`, `--rz`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qecc_discretize(args: &[String]) -> Result<(), String> {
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
    println!(
        "{{\"code\":\"{}\",\"qubit\":{},\"branchesObserved\":{},\"totalProbability\":{:.10},\"minBranchFidelity\":{:.12}}}",
        report.get_code_name(),
        report.get_qubit(),
        report.get_branches_observed(),
        report.get_total_probability(),
        report.get_min_branch_fidelity()
    );
    Ok(())
}

/// Evaluates logical vs. physical error rate under i.i.d. single-qubit noise channels.
///
/// @param args Flags `--code`, `--noise <bit_flip|phase_flip|depolarizing>`, `--p <f64>`, `--trials <M>`, `--seed <S>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_qecc_noise(args: &[String]) -> Result<(), String> {
    let code_name = get_flag_value(args, "--code").ok_or("Missing --code flag")?;
    let noise_name = get_flag_value(args, "--noise").unwrap_or_else(|| "depolarizing".to_string());
    let physical_p = get_flag_f64(args, "--p")?.unwrap_or(0.05);
    let trials = get_flag_usize(args, "--trials")?.unwrap_or(5000);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);

    let code = StabilizerCode::new(CodeFamily::from_name(&code_name)?);
    let noise = NoiseModel::from_name(&noise_name)?;
    let report = code.simulate_noisy_channel(noise, physical_p, trials, seed)?;
    println!(
        "{{\"code\":\"{}\",\"noise\":\"{}\",\"physicalErrorRate\":{:.8},\"numTrials\":{},\"logicalSuccessRate\":{:.8},\"logicalErrorRate\":{:.8},\"unencodedFidelity\":{:.8},\"hasQeccAdvantage\":{}}}",
        report.get_code_name(),
        noise_name,
        report.get_physical_error_rate(),
        report.get_num_trials(),
        report.get_logical_success_rate(),
        report.get_logical_error_rate(),
        report.get_unencoded_fidelity(),
        report.has_qecc_advantage()
    );
    Ok(())
}

/// Dispatches `qlang metrology` subcommands for SQL vs. Heisenberg scaling, phase inference, and QFIM.
///
/// @param args Arguments following `metrology`.
/// @return `Ok(())` or `Err(String)`.
fn handle_metrology(args: &[String]) -> Result<(), String> {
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
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_metrology_scaling(args: &[String]) -> Result<(), String> {
    let qubits = get_flag_usize(args, "--qubits")?.unwrap_or(4);
    let dephasing = get_flag_f64(args, "--dephasing")?.unwrap_or(0.0);
    let rep = compare_sql_vs_heisenberg(qubits, dephasing)?;
    println!(
        "{{\"numQubits\":{},\"dephasingLambda\":{:.8},\"sqlQfi\":{:.10},\"ghzQfi\":{:.10},\"sqlQcrbStd\":{:.10},\"ghzQcrbStd\":{:.10},\"quantumAdvantageRatio\":{:.10}}}",
        rep.get_num_qubits(),
        rep.get_dephasing_lambda(),
        rep.get_sql_qfi(),
        rep.get_ghz_qfi(),
        rep.get_sql_qcrb_std(),
        rep.get_ghz_qcrb_std(),
        rep.get_quantum_advantage_ratio()
    );
    Ok(())
}

/// Runs Frequentist MLE and Bayesian posterior phase estimation with QCRB comparison.
///
/// @param args Flags `--phase <phi>`, `--qubits <n>`, `--reps <mu>`, optional `--seed <s>`.
/// @return `Ok(())` printing JSON to stdout, or `Err(String)`.
fn handle_metrology_infer(args: &[String]) -> Result<(), String> {
    let phase = get_flag_f64(args, "--phase")?.unwrap_or(0.5);
    let qubits = get_flag_usize(args, "--qubits")?.unwrap_or(1);
    let reps = get_flag_usize(args, "--reps")?.unwrap_or(1000);
    let seed = get_flag_u64(args, "--seed")?.unwrap_or(DEFAULT_SEED);
    let rep = run_phase_estimation_inference(phase, qubits, reps, seed)?;
    println!(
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
    );
    Ok(())
}

/// Evaluates the 2x2 multi-parameter QFIM for Bloch angles $(\theta, \phi)$ on a pure or depolarized qubit.
///
/// For pure state $|\psi(\theta,\phi)\rangle = \cos(\theta/2)|0\rangle + e^{i\phi}\sin(\theta/2)|1\rangle$,
/// exact QFIM is $\operatorname{diag}(1, \sin^2\theta)$; depolarizing by $p$ scales QFIM by $(1 - 4p/3)^2$.
///
/// @param args Optional flags `--theta <rad>` (default `pi/2`) and `--noise <p>` (default `0.0`).
/// @return `Ok(())` printing JSON QFIM matrix to stdout, or `Err(String)`.
fn handle_metrology_qfim(args: &[String]) -> Result<(), String> {
    let theta = get_flag_f64(args, "--theta")?.unwrap_or(std::f64::consts::FRAC_PI_2);
    let noise = get_flag_f64(args, "--noise")?.unwrap_or(0.0);
    let (sin_h, cos_h) = (theta / 2.0).sin_cos();
    let pure = DensityMatrix::from_ket(&[Complex::new(cos_h, 0.0), Complex::new(sin_h, 0.0)])?;
    let channel = QuantumChannel::depolarizing(noise)?;
    let state = channel.apply(&pure)?;

    // Derivatives via generators G_theta = Y/2 and G_phi = |1><1| (commuting with depolarizing channel).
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
    println!(
        "{{\"theta\":{:.10},\"noise\":{:.8},\"qfim\":[[{:.10},{:.10}],[{:.10},{:.10}]],\"determinant\":{:.10},\"isSymmetric\":{}}}",
        theta, noise, qfim[0][0], qfim[0][1], qfim[1][0], qfim[1][1], det, is_sym
    );
    Ok(())
}
