//! Command-line interface (`qlang`) for compiling, checking, verifying, and simulating `.ql` programs.
//!
//! Resolves local `.ql` file arguments on the native OS and delegates all
//! compiler, simulator, QIT, MBQC, Adiabatic/Shor/BV, QCrypt, QECC, and
//! Quantum Metrology subcommands to the shared platform-independent `q_lang::dispatch`
//! module used identically by the `wasm32` browser runtime.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang::dispatch, std::env, std::fs, std::path::Path, std::process

use q_lang::dispatch::dispatch_command;
use std::env;
use std::fs;
use std::path::Path;
use std::process;

/// CLI entry point dispatching subcommands and exiting with non-zero status on error.
fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.is_empty() || args[0] == "--help" || args[0] == "-h" {
        print_usage();
        return;
    }

    let result = match args[0].as_str() {
        "check" => handle_file_or_code_subcommand("check", &args[1..]),
        "run" => handle_run(&args[1..]),
        "qasm" => handle_file_or_code_subcommand("qasm", &args[1..]),
        "verify" => handle_file_or_code_subcommand("verify", &args[1..]),
        "verify-symbolic" => handle_file_or_code_subcommand("verify-symbolic", &args[1..]),
        "stabilizer" => handle_file_or_code_subcommand("stabilizer", &args[1..]),
        "mps" => handle_file_or_code_subcommand("mps", &args[1..]),
        "transpile" => handle_file_or_code_subcommand("transpile", &args[1..]),
        "resources" => handle_file_or_code_subcommand("resources", &args[1..]),
        "param-shift" => handle_file_or_code_subcommand("param-shift", &args[1..]),
        "emit-ts" => handle_emit_ts(&args[1..]),
        _ => dispatch_command(&args).map(|out| {
            println!("{}", out);
        }),
    };

    if let Err(err) = result {
        eprintln!("{}", err);
        process::exit(1);
    }
}

/// Prints concise CLI usage instructions to stdout.
fn print_usage() {
    println!(
        "q-lang compiler & statevector/density-matrix simulator (v0.1.0)\n\n\
         USAGE:\n\
         \tqlang check <file.ql | --code \"...\">\n\
         \tqlang run <file.ql> [--bind \"v0,v1,...\"] [--shots N] [--seed S] [--backend statevector|stabilizer|mps] [--max-bond 32] [--cutoff 1e-12] [--uncompute-strategy space|gate|balanced:<K>] [--json]\n\
         \tqlang eval --code \"<ql source>\" [--bind \"v0,v1,...\"] [--shots N] [--seed S] [--backend statevector|stabilizer|mps] [--max-bond 32] [--cutoff 1e-12] [--uncompute-strategy space|gate|balanced:<K>] [--json]\n\
         \tqlang stabilizer <file.ql | --code \"...\"> [--bind \"v0,v1,...\"] [--shots N] [--seed S]\n\
         \tqlang mps <file.ql | --code \"...\"> [--max-bond 32] [--cutoff 1e-12] [--bind \"v0,v1,...\"] [--shots N] [--seed S]\n\
         \tqlang qasm <file.ql | --code \"...\"> [--uncompute-strategy space|gate|balanced:<K>]\n\
         \tqlang emit-ts <file.ql> [--out <file.ts>]\n\
         \tqlang verify <file.ql | --code \"...\"> [--bind \"v0,v1,...\"] [--uncompute-strategy space|gate|balanced:<K>] [--json]\n\
         \tqlang verify-symbolic <file.ql | --code \"...\">\n\
         \tqlang param-shift <file.ql | --code \"...\"> --param <idx|name> --values \"v0,v1,...\" [--shift S] [--shots N] [--seed S]\n\
         \tqlang transpile <file.ql | --code \"...\"> [--target linear|grid|heavy-hex|all-to-all] [--basis elementary|ibm-eagle|ibm-heron|ionq] [--uncompute-strategy space|gate|balanced:<K>] [--dd] [--qasm]\n\
         \tqlang resources <file.ql | --code \"...\"> [--target linear|grid|heavy-hex|all-to-all] [--uncompute-strategy space|gate|balanced:<K>]\n\
         \tqlang pebble --steps <N> [--budget <K>] [--strategy space|gate|balanced:<K>]\n\
         \tqlang qit <channel|apply|analyze-state|compare|usd> [flags]\n\
         \tqlang mbqc <graph-state|pattern|ubqc|vubqc> [flags]\n\
         \tqlang alg <maxcut|adiabatic-grover|bv|shor> [flags]\n\
         \tqlang crypto <teleport|superdense|bb84|key-rate|cq-secrecy> [flags]\n\
         \tqlang qecc <inspect|recover|discretize|noise> [flags]\n\
         \tqlang metrology <scaling|infer|qfim> [flags]\n\
         \tqlang iqp <inspect|expectation|mmd|grad-variance> [flags]\n\
         \tqlang manybody <inspect|parent|spt|dmrg> [flags]"
    );
}

/// Resolves `<file.ql>` or `--code "<ql>"` for `check`, `qasm`, and `verify`, then dispatches.
///
/// @param subcommand Subcommand name (`"check"`, `"qasm"`, or `"verify"`).
/// @param args Trailing CLI arguments.
/// @return `Ok(())` or `Err(String)`.
fn handle_file_or_code_subcommand(subcommand: &str, args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err(format!(
            "Usage: qlang {} <file.ql | --code \"<source>\">",
            subcommand
        ));
    }
    let mut forwarded = vec![subcommand.to_string()];
    if args[0] == "--code" {
        forwarded.extend_from_slice(args);
    } else {
        let path = &args[0];
        let source = fs::read_to_string(path)
            .map_err(|e| format!("Failed to read '{}': {}", path, e))?;
        forwarded.push("--code".to_string());
        forwarded.push(source);
        forwarded.push("--name".to_string());
        forwarded.push(extract_program_name(path));
        forwarded.extend_from_slice(&args[1..]);
    }
    let output = dispatch_command(&forwarded)?;
    let raw_qasm = subcommand == "qasm"
        || (subcommand == "transpile" && forwarded.iter().any(|a| a == "--qasm"));
    if raw_qasm {
        print!("{}", output);
    } else {
        println!("{}", output);
    }
    Ok(())
}

/// Handles `qlang run <file.ql> [--shots N] [--seed S] [--json]` by reading the file and forwarding to `eval`.
///
/// @param args Arguments following `run`.
/// @return `Ok(())` or `Err(String)`.
fn handle_run(args: &[String]) -> Result<(), String> {
    if args.is_empty() {
        return Err("Usage: qlang run <file.ql> [--shots N] [--seed S] [--json]".to_string());
    }
    let path = &args[0];
    let source =
        fs::read_to_string(path).map_err(|e| format!("Failed to read '{}': {}", path, e))?;
    let mut forwarded = vec![
        "eval".to_string(),
        "--code".to_string(),
        source,
        "--name".to_string(),
        extract_program_name(path),
    ];
    forwarded.extend_from_slice(&args[1..]);
    let output = dispatch_command(&forwarded)?;
    println!("{}", output);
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
    let source =
        fs::read_to_string(path).map_err(|e| format!("Failed to read '{}': {}", path, e))?;
    let name = extract_program_name(path);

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

    let ts = dispatch_command(&[
        "emit-ts".to_string(),
        "--code".to_string(),
        source,
        "--name".to_string(),
        name,
    ])?;

    if let Some(target) = out_path {
        fs::write(&target, ts).map_err(|e| format!("Failed to write '{}': {}", target, e))?;
        println!("Wrote TypeScript bindings to {}", target);
    } else {
        print!("{}", ts);
    }
    Ok(())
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
