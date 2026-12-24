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

use q_lang::ir::circuit::ReadoutKind;
use q_lang::qit::channel::{Povm, QuantumChannel};
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::{SimulationReport, DEFAULT_SEED};
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source};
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
         \tqlang qit <channel|apply|analyze-state|compare|usd> [flags]"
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
        "Qubits: {} | Gates: {} -> {} | Depth: {} -> {} | Shots: {} | Norm^2: {:.9}",
        report.get_num_qubits(),
        opt.get_gates_before(),
        opt.get_gates_after(),
        opt.get_depth_before(),
        opt.get_depth_after(),
        report.get_shots(),
        report.get_norm_squared()
    );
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
