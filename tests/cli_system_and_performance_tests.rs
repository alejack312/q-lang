//! System-level CLI end-to-end tests and multi-run performance/scaling verification.
//!
//! Follows CSCI 2340 (Lectures 17–18) and Brown testing standards:
//! - Exercises the compiled `qlang` executable end-to-end across every example `.ql` file,
//!   every CLI subcommand, file output (`emit-ts --out`), and non-zero error exit codes.
//! - Runs repeated multi-trial scaling tests (median of 3 runs per input size) on both
//!   `Statevector` and `DensityState` to guard against performance regressions while
//!   avoiding transient OS timing spikes.
//! - Stress-tests WASM linear-memory C-ABI allocation/deallocation over 200 sequential calls.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang, std::fs, std::path, std::process::Command, std::time::Instant

use q_lang::ir::circuit::{Amplitude, Circuit, Gate};
use q_lang::qit::channel::QuantumChannel;
use q_lang::simulator::density::DensityState;
use q_lang::simulator::statevector::Statevector;
use q_lang::wasm::{
    encode_framed_args, qlang_alloc, qlang_dealloc, qlang_dispatch, qlang_result_len,
    qlang_result_ptr,
};
use std::fs;
use std::path::PathBuf;
use std::process::Command;
use std::time::Instant;

/// All example `.ql` programs bundled in `examples/` that must pass `check`, `run`, `verify`, and `qasm`.
const EXAMPLE_FILES: &[&str] = &[
    "examples/auto_uncompute.ql",
    "examples/bell_circuit.ql",
    "examples/dynamic_teleportation.ql",
    "examples/graph_state.ql",
    "examples/grover_search.ql",
    "examples/iqp_circuits.ql",
    "examples/maxcut_and_bv.ql",
    "examples/open_quantum_systems.ql",
    "examples/qft_qpe.ql",
    "examples/quantum_walk.ql",
];

/// Returns the path to the compiled `qlang` CLI binary built by Cargo.
///
/// @return Path string to `qlang` executable.
fn qlang_bin() -> &'static str {
    env!("CARGO_BIN_EXE_qlang")
}

/// Returns the crate root directory (`CARGO_MANIFEST_DIR`).
///
/// @return Repository root `PathBuf`.
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// System test: dogfoods every single bundled `.ql` example through the real `qlang` CLI binary
/// (`--help`, `check`, `run --json`, `verify`, `qasm`, and `emit-ts --out` with temp cleanup).
#[test]
fn test_system_cli_end_to_end_on_all_examples_and_emit_ts() {
    // 1. `--help` prints usage and exits 0.
    let help = Command::new(qlang_bin())
        .arg("--help")
        .output()
        .expect("spawn qlang --help");
    assert!(help.status.success());
    let help_stdout = String::from_utf8_lossy(&help.stdout);
    assert!(help_stdout.contains("qlang check"));
    assert!(help_stdout.contains("qlang metrology"));

    // 2. Every example `.ql` file passes check, run --json, verify, and qasm.
    for rel_path in EXAMPLE_FILES {
        let abs_path = repo_root().join(rel_path);
        assert!(abs_path.exists(), "Missing example file {:?}", abs_path);

        let check = Command::new(qlang_bin())
            .args(["check", abs_path.to_str().unwrap()])
            .output()
            .expect("spawn qlang check");
        assert!(
            check.status.success(),
            "qlang check failed on {}: {}",
            rel_path,
            String::from_utf8_lossy(&check.stderr)
        );

        let run = Command::new(qlang_bin())
            .args([
                "run",
                abs_path.to_str().unwrap(),
                "--shots",
                "128",
                "--seed",
                "42",
                "--json",
            ])
            .output()
            .expect("spawn qlang run");
        assert!(
            run.status.success(),
            "qlang run failed on {}: {}",
            rel_path,
            String::from_utf8_lossy(&run.stderr)
        );
        let run_stdout = String::from_utf8_lossy(&run.stdout);
        assert!(run_stdout.contains("\"normSquared\":"));
        assert!(run_stdout.contains("\"outcomes\":"));

        let verify = Command::new(qlang_bin())
            .args(["verify", abs_path.to_str().unwrap()])
            .output()
            .expect("spawn qlang verify");
        assert!(
            verify.status.success(),
            "qlang verify failed on {}: {}",
            rel_path,
            String::from_utf8_lossy(&verify.stderr)
        );
        assert!(String::from_utf8_lossy(&verify.stdout).contains("VERIFIED"));

        let qasm = Command::new(qlang_bin())
            .args(["qasm", abs_path.to_str().unwrap()])
            .output()
            .expect("spawn qlang qasm");
        assert!(qasm.status.success());
        assert!(String::from_utf8_lossy(&qasm.stdout).starts_with("OPENQASM 3.0;"));
    }

    // 3. `emit-ts --out <temp>` writes valid TypeScript bindings and cleans up cleanly.
    let temp_ts = std::env::temp_dir().join("qlang_test_bell_bindings.ts");
    let _ = fs::remove_file(&temp_ts);
    let emit = Command::new(qlang_bin())
        .args([
            "emit-ts",
            repo_root().join("examples/bell_circuit.ql").to_str().unwrap(),
            "--out",
            temp_ts.to_str().unwrap(),
        ])
        .output()
        .expect("spawn qlang emit-ts");
    assert!(emit.status.success());
    let written = fs::read_to_string(&temp_ts).expect("generated ts file should exist");
    assert!(written.contains("export const OPENQASM_SOURCE"));
    assert!(written.contains("export function runBellCircuit"));
    let _ = fs::remove_file(&temp_ts);
}

/// System test: verifies invalid CLI invocations exit non-zero with clear stderr diagnostics.
#[test]
fn test_system_cli_negative_exit_codes_and_missing_files() {
    let failing_invocations: &[&[&str]] = &[
        &["unknown-subcommand"],
        &["run", "does_not_exist_12345.ql"],
        &["check", "does_not_exist_12345.ql"],
        &["eval"],
        &["eval", "--code", "let q: Qubit = Qubit(); cx(q, q);"],
        &["eval", "--code", "let q: Qubit = Qubit();", "--shots", "abc"],
        &["qit", "channel", "--kind", "nonexistent"],
        &["mbqc", "pattern", "--gate", "nonexistent"],
        &["qecc", "inspect", "--code", "nonexistent"],
        &["metrology", "unknown"],
    ];

    for args in failing_invocations {
        let output = Command::new(qlang_bin())
            .args(*args)
            .output()
            .expect("spawn qlang");
        assert!(
            !output.status.success(),
            "Expected non-zero exit for args {:?}",
            args
        );
        assert!(
            !output.stderr.is_empty(),
            "Expected stderr diagnostic for args {:?}",
            args
        );
    }
}

/// Multi-trial performance & scaling test (CSCI 2340 L18 slides 20–23; Notes on testing p. 1):
/// executes repeated trials across scaling qubit sizes for both `Statevector` ($n = 8, 10, 12, 14$)
/// and `DensityState` ($n = 2, 4, 6$), verifying median timings stay well within budget and
/// exact unit norm/trace is preserved at scale.
#[test]
fn test_performance_and_scaling_statevector_and_density_matrix() {
    // 1. Pure Statevector scaling across n = 8, 10, 12, 14 qubits (median of 3 runs each).
    for &n in &[8usize, 10, 12, 14] {
        let mut circuit = Circuit::new(format!("scale_sv_{}", n));
        let reg = circuit.allocate_register(n);
        circuit.push_gate(Gate::H(reg[0]));
        for i in 0..(n - 1) {
            circuit.push_gate(Gate::Cx {
                control: reg[i],
                target: reg[i + 1],
            });
            circuit.push_gate(Gate::Rz(reg[i + 1], 0.25));
        }

        let mut durations_ms = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let sv = Statevector::simulate(&circuit).expect("statevector scale");
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            assert!((sv.get_norm_squared() - 1.0).abs() < 1e-10);
            durations_ms.push(dt);
        }
        durations_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = durations_ms[1];
        assert!(
            median_ms < 2000.0,
            "Statevector simulation for n={} took {:.2} ms (budget < 2000 ms)",
            n,
            median_ms
        );
    }

    // 2. Noisy DensityState scaling across n = 2, 4, 6 qubits (median of 3 runs each).
    let depol = QuantumChannel::depolarizing(0.1).expect("depol");
    let kraus: Vec<Vec<Amplitude>> = depol
        .get_kraus_operators()
        .iter()
        .map(|m| {
            m.get_entries()
                .iter()
                .map(|z| Amplitude::new(z.get_re(), z.get_im()))
                .collect()
        })
        .collect();

    for &n in &[2usize, 4, 6] {
        let mut circuit = Circuit::new(format!("scale_dm_{}", n));
        let reg = circuit.allocate_register(n);
        circuit.push_gate(Gate::H(reg[0]));
        for i in 0..(n - 1) {
            circuit.push_gate(Gate::Cx {
                control: reg[i],
                target: reg[i + 1],
            });
        }
        for &q in &reg {
            circuit.push_gate(Gate::Channel {
                label: "depol".to_string(),
                qubits: vec![q],
                dimension: 2,
                kraus_operators: kraus.clone(),
            });
        }

        let mut durations_ms = Vec::with_capacity(3);
        for _ in 0..3 {
            let t0 = Instant::now();
            let rho = DensityState::simulate(&circuit).expect("density scale");
            let dt = t0.elapsed().as_secs_f64() * 1000.0;
            assert!((rho.get_trace() - 1.0).abs() < 1e-9);
            assert!(rho.get_purity() < 1.0 && rho.get_purity() > 0.0);
            durations_ms.push(dt);
        }
        durations_ms.sort_by(|a, b| a.total_cmp(b));
        let median_ms = durations_ms[1];
        assert!(
            median_ms < 2500.0,
            "DensityState simulation for n={} took {:.2} ms (budget < 2500 ms)",
            n,
            median_ms
        );
    }

    // 3. WASM C-ABI stress loop (200 sequential alloc/dispatch/dealloc calls).
    let frame = encode_framed_args(&[
        "eval".to_string(),
        "--code".to_string(),
        "let q0: Qubit = Qubit(); let q1: Qubit = Qubit(); h(q0); cx(q0, q1); let m: Measurement = measure(q0, q1);".to_string(),
        "--shots".to_string(),
        "64".to_string(),
        "--json".to_string(),
    ]);
    let t0 = Instant::now();
    for _ in 0..200 {
        let ptr = qlang_alloc(frame.len());
        assert!(!ptr.is_null());
        unsafe {
            std::ptr::copy_nonoverlapping(frame.as_ptr(), ptr, frame.len());
            let status = qlang_dispatch(ptr, frame.len());
            assert_eq!(status, 0);
            let out = std::slice::from_raw_parts(qlang_result_ptr(), qlang_result_len());
            assert!(out.len() > 20);
            qlang_dealloc(ptr, frame.len());
        }
    }
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert!(
        elapsed_ms < 5000.0,
        "200 sequential WASM ABI dispatches took {:.2} ms (budget < 5000 ms)",
        elapsed_ms
    );
}
