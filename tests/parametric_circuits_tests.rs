//! Comprehensive verification suite for Milestone 4: Parametric Circuits for Hybrid VQE / QAOA / IQP Loops.
//!
//! Validates:
//! 1. Exact symbolic `AngleExpr` affine algebra, near-zero pruning, shifting, and OpenQASM 3.0 formatting.
//! 2. Compile-once + SABRE route-once onto `linear_chain` (`IbmEagle` & `IbmHeron`) followed by
//!    10 random parameter bindings matching eager compile-and-simulate to fidelity > 0.999999999.
//! 3. Symbolic peephole optimization (adjacent same-axis merge, mixed numeric+symbolic merge,
//!    exact inverse cancellation, and constant folding).
//! 4. Exact analytic parameter-shift gradients matching central finite differences to < 1e-7
//!    on multi-layer ansatzes with shared/scaled parameters and transpiled native circuits.
//! 5. Adversarial negative tests (non-linear products, compile-time leaks, unbound simulation,
//!    binding length/name mismatches).
//! 6. OpenQASM 3.0 `input float[64]` emission and CLI `--bind` / `param-shift` end-to-end execution
//!    including `examples/parametric_vqe.ql`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang, std::f64::consts::FRAC_PI_2, std::path::PathBuf, std::process::Command

use q_lang::codegen::qasm::emit_openqasm3;
use q_lang::dispatch::dispatch_command;
use q_lang::ir::circuit::Gate;
use q_lang::ir::param::{AngleExpr, ParamId};
use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::density::DensityState;
use q_lang::simulator::sampler::{run_simulation, Sampler};
use q_lang::simulator::statevector::Statevector;
use q_lang::transpile::resource::estimate_resources;
use q_lang::transpile::route::verify_transpiled_equivalence;
use q_lang::transpile::target::{HardwareTarget, NativeBasis};
use q_lang::transpile::transpile_circuit;
use q_lang::{check_source, compile_source, CompileError};
use std::f64::consts::{FRAC_PI_2, PI};
use std::fs;
use std::path::PathBuf;
use std::process::Command;

/// Returns the path to the compiled `qlang` CLI executable.
///
/// @return Executable path string.
fn qlang_bin() -> &'static str {
    env!("CARGO_BIN_EXE_qlang")
}

/// Returns the repository root directory.
///
/// @return `PathBuf` pointing to `CARGO_MANIFEST_DIR`.
fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

/// Computes $\langle Z_0 \rangle = \sum_x (-1)^{x_0} |\psi_x|^2$ on a pure `Statevector`.
///
/// @param state Simulated `Statevector`.
/// @return Expectation value in `[-1.0, 1.0]`.
fn z0_expectation_from_state(state: &Statevector) -> f64 {
    state
        .get_amplitudes()
        .iter()
        .enumerate()
        .map(|(idx, amp)| {
            let p = amp.norm_sq();
            if (idx & 1) == 0 {
                p
            } else {
                -p
            }
        })
        .sum()
}

/// Computes multi-qubit Ising-like diagonal energy $\langle Z_0 Z_1 + 0.5 Z_2 \rangle$ on a `Statevector`.
///
/// @param state Simulated `Statevector` of at least 3 qubits.
/// @return Scalar observable expectation value.
fn multi_qubit_observable(state: &Statevector) -> f64 {
    state
        .get_amplitudes()
        .iter()
        .enumerate()
        .map(|(idx, amp)| {
            let p = amp.norm_sq();
            let z0 = if (idx & 1) == 0 { 1.0 } else { -1.0 };
            let z1 = if ((idx >> 1) & 1) == 0 { 1.0 } else { -1.0 };
            let z2 = if ((idx >> 2) & 1) == 0 { 1.0 } else { -1.0 };
            p * (z0 * z1 + 0.5 * z2)
        })
        .sum()
}

/// Extracts a floating-point JSON field value `"field":<number>` from a compact JSON payload.
///
/// @param json Compact JSON string.
/// @param field Exact JSON property name.
/// @return Parsed `f64` value.
fn extract_json_f64(json: &str, field: &str) -> f64 {
    let needle = format!("\"{}\":", field);
    let start = json
        .find(&needle)
        .unwrap_or_else(|| panic!("Missing field '{}' in JSON: {}", field, json))
        + needle.len();
    let tail = &json[start..];
    let end = tail
        .find([',', '}', ']'])
        .unwrap_or(tail.len());
    tail[..end]
        .trim()
        .parse::<f64>()
        .unwrap_or_else(|e| panic!("Invalid float for '{}': {} ({})", field, &tail[..end], e))
}

/// Unit test: verifies `AngleExpr` algebraic identities, deduplication, pruning, shifting, and QASM formatting.
#[test]
fn test_angle_expr_algebra_and_qasm_formatting() {
    let p0 = ParamId::new(0);
    let p1 = ParamId::new(1);
    let names = vec!["theta_0".to_string(), "theta_1".to_string()];

    let a = AngleExpr::param(p0).scale(2.0).add(&AngleExpr::constant(FRAC_PI_2));
    assert!(!a.is_constant());
    assert_eq!(a.as_constant(), None);
    assert!((a.evaluate(&[0.5, 1.0]).unwrap() - (1.0 + FRAC_PI_2)).abs() < 1e-14);

    let qasm_a = a.format_qasm(&names);
    assert!(
        qasm_a.starts_with("2.0 * theta_0 + 1.57079632679"),
        "Unexpected QASM angle formatting: {}",
        qasm_a
    );

    // Exact cancellation drops terms below 1e-14 and folds to constant.
    let cancelled = AngleExpr::param(p0)
        .add(&AngleExpr::param(p1).scale(3.0))
        .sub(&AngleExpr::param(p0))
        .sub(&AngleExpr::param(p1).scale(3.0));
    assert!(cancelled.is_constant());
    assert_eq!(cancelled.as_constant(), Some(0.0));

    // Symbolic shift adds coeff * delta to constant term.
    let shifted = a.shift_param(p0, 0.25);
    let expected_val = a.evaluate(&[0.5 + 0.25, 1.0]).unwrap();
    let shifted_val = shifted.evaluate(&[0.5, 1.0]).unwrap();
    assert!((expected_val - shifted_val).abs() < 1e-14);

    // Out-of-bounds or non-finite evaluation fails cleanly.
    assert!(a.evaluate(&[]).is_err());
    assert!(a.evaluate(&[f64::NAN, 0.0]).is_err());
}

/// Core Milestone 4 test: compile & SABRE-route a 4-qubit parametric VQE/QAOA circuit ONCE onto
/// `linear_chain` (`IbmEagle` and `IbmHeron`), then bind 10 random parameter vectors and verify
/// every single binding matches eager numeric compile-and-simulate to fidelity > 0.999999999.
#[test]
fn test_compile_and_route_once_bind_ten_random_vectors_ibm_eagle_and_heron() {
    let parametric_source = r#"
        param theta[6];
        let q = QRegister(4);
        for i in 0..4 {
            ry(q[i], theta[i]);
        }
        cx(q[0], q[3]);
        cx(q[1], q[2]);
        cphase(q[0], q[2], theta[4] + 0.3);
        rx(q[1], 2.0 * theta[5] - pi / 3.0);
        rz(q[3], theta[0] - theta[1] / 2.0);
        phase(q[2], theta[4]);
        cx(q[3], q[1]);
        let m = q.measureAll();
    "#;

    let compiled = compile_source("vqe_route_once", parametric_source)
        .expect("parametric VQE source must compile cleanly");
    let logical_parametric = compiled.get_optimized_circuit();
    assert!(logical_parametric.is_parametric());
    assert_eq!(logical_parametric.get_params().len(), 6);

    let targets = [
        HardwareTarget::linear_chain(4)
            .unwrap()
            .with_basis(NativeBasis::IbmEagle),
        HardwareTarget::linear_chain(4)
            .unwrap()
            .with_basis(NativeBasis::IbmHeron),
    ];

    for target in &targets {
        let outcome = transpile_circuit(logical_parametric, target)
            .expect("symbolic transpilation + SABRE routing must succeed");
        let transpiled = outcome.get_circuit();
        assert!(transpiled.is_parametric());
        assert_eq!(transpiled.get_params().len(), 6);

        // Every gate in the transpiled symbolic circuit must be native AND respect coupling edges.
        for gate in transpiled.get_gates() {
            assert!(
                target.get_basis().is_gate_native(gate),
                "Non-native gate {:?} emitted for {:?}",
                gate,
                target.get_basis()
            );
            let qs = gate.get_qubits();
            if qs.len() == 2 {
                assert!(
                    target.has_edge(qs[0].get_index(), qs[1].get_index()),
                    "2-qubit gate {:?} violates linear_chain coupling map",
                    gate
                );
            }
        }

        // Bind 10 deterministic pseudo-random parameter vectors without re-compiling or re-routing.
        let mut rng = Sampler::from_seed(0xC0FFEE_2026);
        for trial in 0..10 {
            let values: Vec<f64> = (0..6)
                .map(|_| (rng.next_unit_f64() * 2.0 - 1.0) * PI)
                .collect();

            // Eagerly compile an equivalent purely numeric program with literal angles.
            let eager_source = format!(
                r#"
                let t0 = {t0:.16};
                let t1 = {t1:.16};
                let t2 = {t2:.16};
                let t3 = {t3:.16};
                let t4 = {t4:.16};
                let t5 = {t5:.16};
                let q = QRegister(4);
                ry(q[0], t0);
                ry(q[1], t1);
                ry(q[2], t2);
                ry(q[3], t3);
                cx(q[0], q[3]);
                cx(q[1], q[2]);
                cphase(q[0], q[2], t4 + 0.3);
                rx(q[1], 2.0 * t5 - pi / 3.0);
                rz(q[3], t0 - t1 / 2.0);
                phase(q[2], t4);
                cx(q[3], q[1]);
                let m = q.measureAll();
                "#,
                t0 = values[0],
                t1 = values[1],
                t2 = values[2],
                t3 = values[3],
                t4 = values[4],
                t5 = values[5],
            );
            let eager_compiled = compile_source("eager_numeric", &eager_source)
                .expect("eager numeric compilation must succeed");
            let eager_circuit = eager_compiled.get_optimized_circuit();
            assert!(!eager_circuit.is_parametric());

            let bound_transpiled = transpiled
                .bind(&values)
                .expect("binding transpiled circuit must succeed");
            assert!(!bound_transpiled.is_parametric());

            let fidelity = verify_transpiled_equivalence(
                eager_circuit,
                &bound_transpiled,
                outcome.get_final_layout(),
                1e-9,
            )
            .unwrap_or_else(|e| {
                panic!(
                    "Fidelity mismatch on {:?} trial {}: {}",
                    target.get_basis(),
                    trial,
                    e
                )
            });
            assert!(
                fidelity > 0.999_999_999,
                "Expected fidelity > 0.999999999 on {:?} trial {}, got {:.12}",
                target.get_basis(),
                trial,
                fidelity
            );
        }
    }
}

/// Verifies symbolic peephole optimization:
/// - `rz(theta[0]); rz(theta[0]);` merges into a single `RzParam(q, 2 * theta_0)`
/// - `rz(theta[0]); rz(-theta[0]);` cancels completely to 0 gates
/// - mixed numeric + symbolic rotations merge cleanly and preserve semantics when bound
/// - `adjoint` of an `mfree` parametric circuit cancels symbolically to 0 gates
#[test]
fn test_symbolic_optimization_merging_cancellation_and_adjoint() {
    // 1. Merge rz(theta[0]); rz(theta[0]); -> RzParam(q, 2 * theta_0)
    let merge_src = r#"
        param theta[2];
        let q = Qubit();
        rz(q, theta[0]);
        rz(q, theta[0]);
    "#;
    let merge_out = compile_source("sym_merge", merge_src).unwrap();
    let opt = merge_out.get_optimized_circuit();
    assert_eq!(opt.get_gates().len(), 1);
    match &opt.get_gates()[0] {
        Gate::RzParam(_, expr) => {
            assert_eq!(expr.get_terms(), &[(ParamId::new(0), 2.0)]);
            assert_eq!(expr.get_constant(), 0.0);
        }
        other => panic!("Expected merged RzParam(2 * theta_0), got {:?}", other),
    }

    // 2. Cancel rz(theta[0]); rz(-theta[0]); -> 0 gates
    let cancel_src = r#"
        param theta[2];
        let q = Qubit();
        rz(q, theta[0]);
        rz(q, -theta[0]);
        ry(q, 0.5 + theta[1]);
        ry(q, -theta[1] - 0.5);
    "#;
    let cancel_out = compile_source("sym_cancel", cancel_src).unwrap();
    assert_eq!(
        cancel_out.get_optimized_circuit().get_gates().len(),
        0,
        "Inverse symbolic rotations should cancel completely"
    );

    // 3. Mixed numeric + parametric merge & constant folding
    let mixed_src = r#"
        param alpha: Float;
        let q = QRegister(2);
        q.rz(0, 0.75);
        q.rz(0, alpha);
        q[1].rx(alpha + 0.4);
        q[1].rx(-alpha + 0.6);
        cphase(q[0], q[1], alpha);
        cphase(q[0], q[1], 0.5);
    "#;
    let mixed_out = compile_source("sym_mixed", mixed_src).unwrap();
    let mixed_opt = mixed_out.get_optimized_circuit();
    assert_eq!(mixed_opt.get_gates().len(), 3);
    assert!(matches!(mixed_opt.get_gates()[1], Gate::Rx(_, theta) if (theta - 1.0).abs() < 1e-12));

    // Verify optimized circuit matches unoptimized circuit at multiple concrete bindings.
    for val in [-1.23, 0.0, 0.87, 2.41] {
        let s_unopt = Statevector::simulate(&mixed_out.get_unoptimized_circuit().bind(&[val]).unwrap()).unwrap();
        let s_opt = Statevector::simulate(&mixed_opt.bind(&[val]).unwrap()).unwrap();
        let fid = q_lang::simulator::statevector::verify_statevector_equivalence(&s_unopt, &s_opt, 1e-12).unwrap();
        assert!(fid > 0.999_999_999_9);
    }

    // 4. Adjoint of parametric mfree circuit cancels symbolically with forward call
    let adjoint_src = r#"
        mfree circuit layer(q: QRegister, a: Param) {
            ry(q[0], a);
            cx(q[0], q[1]);
            rz(q[1], 2.0 * a + 0.25);
        }
        param phi;
        let q = QRegister(2);
        layer(q, phi);
        adjoint layer(q, phi);
    "#;
    let adj_out = compile_source("sym_adjoint", adjoint_src).unwrap();
    assert_eq!(
        adj_out.get_optimized_circuit().get_gates().len(),
        0,
        "layer(q, phi) followed by adjoint layer(q, phi) should cancel symbolically to 0 gates"
    );
}

/// Verifies exact analytic parameter-shift gradients match central finite-difference gradients
/// to < 1e-7 across every parameter of a multi-layer ansatz (including shared & scaled parameters,
/// `cphase`, and both logical and IBM-Heron-transpiled circuits).
#[test]
fn test_parameter_shift_gradient_matches_central_finite_difference() {
    let ansatz_src = r#"
        param theta[4];
        let q = QRegister(3);
        ry(q[0], theta[0]);
        rx(q[1], theta[1]);
        ry(q[2], theta[2]);
        cx(q[0], q[1]);
        cphase(q[1], q[2], theta[3]);
        rz(q[0], 2.0 * theta[0] + 0.3);
        ry(q[1], theta[1] - 0.5 * theta[2]);
        cx(q[2], q[0]);
        rx(q[2], theta[3] + theta[0]);
    "#;

    let compiled = compile_source("vqe_grad_test", ansatz_src).unwrap();
    let logical = compiled.get_optimized_circuit();
    let values = [0.43, -0.71, 1.19, 0.62];
    let eps = 1e-6;

    // Also test on the IBM Heron transpiled version of the same parametric circuit!
    let heron = HardwareTarget::linear_chain(3)
        .unwrap()
        .with_basis(NativeBasis::IbmHeron);
    let transpiled_outcome = transpile_circuit(logical, &heron).unwrap();
    let transpiled = transpiled_outcome.get_circuit();

    for (label, circuit, is_transpiled) in [
        ("logical", logical, false),
        ("ibm_heron_transpiled", transpiled, true),
    ] {
        for p_idx in 0..values.len() {
            let param_id = ParamId::new(p_idx);
            let terms = circuit
                .parameter_shift_terms(param_id, &values, FRAC_PI_2)
                .expect("parameter_shift_terms must succeed");
            assert!(
                !terms.is_empty(),
                "Parameter {} should appear in {} circuit",
                p_idx,
                label
            );

            // Analytic parameter-shift gradient
            let mut analytic_grad = 0.0f64;
            for (weight, plus_c, minus_c) in &terms {
                let s_plus = Statevector::simulate(plus_c).unwrap();
                let s_minus = Statevector::simulate(minus_c).unwrap();
                let val_plus = if is_transpiled {
                    z0_expectation_from_state(&s_plus)
                } else {
                    multi_qubit_observable(&s_plus)
                };
                let val_minus = if is_transpiled {
                    z0_expectation_from_state(&s_minus)
                } else {
                    multi_qubit_observable(&s_minus)
                };
                analytic_grad += weight * (val_plus - val_minus);
            }

            // Central finite-difference reference gradient: (f(theta + eps) - f(theta - eps)) / (2 * eps)
            let mut v_plus = values;
            let mut v_minus = values;
            v_plus[p_idx] += eps;
            v_minus[p_idx] -= eps;
            let s_fd_plus = Statevector::simulate(&circuit.bind(&v_plus).unwrap()).unwrap();
            let s_fd_minus = Statevector::simulate(&circuit.bind(&v_minus).unwrap()).unwrap();
            let fd_plus = if is_transpiled {
                z0_expectation_from_state(&s_fd_plus)
            } else {
                multi_qubit_observable(&s_fd_plus)
            };
            let fd_minus = if is_transpiled {
                z0_expectation_from_state(&s_fd_minus)
            } else {
                multi_qubit_observable(&s_fd_minus)
            };
            let fd_grad = (fd_plus - fd_minus) / (2.0 * eps);

            let diff = (analytic_grad - fd_grad).abs();
            assert!(
                diff < 1e-7,
                "{} param {}: analytic={:.12}, fd={:.12}, diff={:.3e}",
                label,
                p_idx,
                analytic_grad,
                fd_grad,
                diff
            );
        }
    }

    // Verify single-occurrence parameter_shift_pair directly matches exact derivative.
    let single_src = r#"
        param alpha;
        let q = Qubit();
        ry(q, alpha);
    "#;
    let single_circuit = compile_source("single_shift", single_src)
        .unwrap()
        .get_optimized_circuit()
        .clone();
    let theta = 0.73;
    let (plus_c, minus_c) = single_circuit
        .parameter_shift_pair(ParamId::new(0), &[theta], FRAC_PI_2)
        .unwrap();
    let z_plus = z0_expectation_from_state(&Statevector::simulate(&plus_c).unwrap());
    let z_minus = z0_expectation_from_state(&Statevector::simulate(&minus_c).unwrap());
    let grad = 0.5 * (z_plus - z_minus);
    // For Ry(theta)|0>, <Z> = cos(theta), d<Z>/dtheta = -sin(theta).
    assert!((grad - (-theta.sin())).abs() < 1e-12);
}

/// Adversarial & negative tests covering type errors, compile-time leaks, unbound simulation,
/// and invalid binding lengths/names.
#[test]
fn test_parametric_negative_cases_rejected_cleanly() {
    let semantic_rejects = [
        // Non-linear product theta[0] * theta[1]
        (
            "param theta[2]; let q = Qubit(); ry(q, theta[0] * theta[1]);",
            SemanticErrorKind::TypeMismatch,
        ),
        // Division by symbolic parameter
        (
            "param theta; let q = Qubit(); ry(q, 1.0 / theta);",
            SemanticErrorKind::TypeMismatch,
        ),
        // Parameter in for-loop bound
        (
            "param n; for i in 0..n { let q = Qubit(); }",
            SemanticErrorKind::TypeMismatch,
        ),
        // Parameter in QRegister allocation size
        (
            "param n; let q = QRegister(n);",
            SemanticErrorKind::TypeMismatch,
        ),
        // Parameter in if condition
        (
            "param flag; if (flag) { let q = Qubit(); }",
            SemanticErrorKind::TypeMismatch,
        ),
        // Parameter as array/register index
        (
            "param idx; let q = QRegister(2); h(q[idx]);",
            SemanticErrorKind::TypeMismatch,
        ),
        // Parameter leaking into explicit Float binding
        (
            "param theta; let x: Float = theta;",
            SemanticErrorKind::TypeMismatch,
        ),
        // Parameter comparison at compile time
        (
            "param a; param b; if (a == b) {}",
            SemanticErrorKind::TypeMismatch,
        ),
    ];

    for (src, expected_kind) in semantic_rejects {
        let err = check_source(src)
            .expect_err(&format!("Expected semantic error for source: {}", src));
        match err {
            CompileError::Semantic(errs) => {
                assert!(
                    errs.iter().any(|e| *e.get_kind() == expected_kind),
                    "Expected {:?} for '{}', got {:?}",
                    expected_kind,
                    src,
                    errs
                );
            }
            other => panic!("Expected CompileError::Semantic for '{}', got {:?}", src, other),
        }
    }

    // Unbound simulation fails cleanly on Statevector, DensityState, and run_simulation.
    let compiled = compile_source("unbound_test", "param theta[2]; let q = Qubit(); ry(q, theta[0]); rz(q, theta[1]);")
        .unwrap();
    let circuit = compiled.get_optimized_circuit();
    assert!(Statevector::simulate(circuit).is_err());
    assert!(DensityState::simulate(circuit).is_err());
    assert!(run_simulation(circuit, 64, 1).is_err());

    // Wrong binding vector length fails cleanly.
    assert!(circuit.bind(&[0.5]).is_err());
    assert!(circuit.bind(&[0.5, 1.0, 1.5]).is_err());
    assert!(circuit.bind(&[f64::INFINITY, 0.0]).is_err());

    // bind_named rejects missing, unknown, and duplicate parameter names, and succeeds when complete.
    assert!(circuit
        .bind_named(&[("theta_0".to_string(), 0.5)])
        .is_err());
    assert!(circuit
        .bind_named(&[
            ("theta_0".to_string(), 0.5),
            ("unknown".to_string(), 1.0)
        ])
        .is_err());
    assert!(circuit
        .bind_named(&[
            ("theta_0".to_string(), 0.5),
            ("theta_0".to_string(), 1.0)
        ])
        .is_err());
    let bound_named = circuit
        .bind_named(&[
            ("theta_1".to_string(), 1.2),
            ("theta_0".to_string(), 0.4),
        ])
        .expect("complete bind_named should succeed regardless of order");
    let bound_pos = circuit.bind(&[0.4, 1.2]).unwrap();
    assert_eq!(bound_named, bound_pos);

    // Resource estimator accurately counts parametric 1q and 2q gates.
    let res_src = "param theta[2]; let q = QRegister(2); ry(q[0], theta[0]); cphase(q[0], q[1], theta[1]);";
    let res_circuit = compile_source("res_param", res_src)
        .unwrap()
        .get_optimized_circuit()
        .clone();
    let est = estimate_resources(&res_circuit, &HardwareTarget::all_to_all(2).unwrap(), None);
    assert_eq!(est.get_single_qubit_gates(), 1);
    assert_eq!(est.get_two_qubit_gates(), 1);
    assert_eq!(est.get_total_gates(), 2);
}

/// Verifies OpenQASM 3.0 output, CLI `--bind`, `param-shift`, and full end-to-end execution
/// on `examples/parametric_vqe.ql`.
#[test]
fn test_openqasm3_cli_bind_param_shift_and_parametric_vqe_example() {
    // 1. OpenQASM 3.0 emission contains `input float[64]` and symbolic gate expressions.
    let qasm_src = r#"
        param theta[2];
        param gamma: Float;
        let q = QRegister(2);
        ry(q[0], theta[0]);
        rz(q[1], 2.0 * theta[0] + pi / 2.0);
        cphase(q[0], q[1], gamma - theta[1]);
        let m = q.measureAll();
    "#;
    let compiled = compile_source("qasm_param", qasm_src).unwrap();
    let qasm = emit_openqasm3(compiled.get_optimized_circuit());
    assert!(qasm.contains("OPENQASM 3.0;"));
    assert!(qasm.contains("input float[64] theta_0;"));
    assert!(qasm.contains("input float[64] theta_1;"));
    assert!(qasm.contains("input float[64] gamma;"));
    assert!(qasm.contains("ry(theta_0) q[0];"));
    assert!(
        qasm.contains("rz(2.0 * theta_0 + 1.570796326795) q[1];"),
        "Unexpected QASM output:\n{}",
        qasm
    );
    assert!(qasm.contains("cp(-theta_1 + gamma) q[0], q[1];"));

    // 2. In-memory dispatch_command: eval --bind, verify --bind, param-shift, and unbound eval rejection.
    let unbound_err = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        qasm_src.to_string(),
    ]);
    assert!(unbound_err.is_err());

    let eval_json = dispatch_command(&[
        "eval".to_string(),
        "--code".to_string(),
        qasm_src.to_string(),
        "--bind".to_string(),
        "0.5,0.2,0.9".to_string(),
        "--shots".to_string(),
        "256".to_string(),
        "--seed".to_string(),
        "7".to_string(),
        "--json".to_string(),
    ])
    .expect("eval --bind should succeed");
    assert!(eval_json.contains("\"numQubits\":2"));

    let verify_json = dispatch_command(&[
        "verify".to_string(),
        "--code".to_string(),
        qasm_src.to_string(),
        "--bind".to_string(),
        "0.5,0.2,0.9".to_string(),
        "--json".to_string(),
    ])
    .expect("verify --bind should succeed");
    assert!(verify_json.contains("\"verified\":true"));

    let shift_json = dispatch_command(&[
        "param-shift".to_string(),
        "--code".to_string(),
        qasm_src.to_string(),
        "--param".to_string(),
        "0".to_string(),
        "--values".to_string(),
        "0.5,0.2,0.9".to_string(),
        "--shots".to_string(),
        "128".to_string(),
        "--seed".to_string(),
        "7".to_string(),
    ])
    .expect("param-shift dispatch should succeed");
    assert!(shift_json.contains("\"paramName\":\"theta_0\""));
    // For ry(theta_0) on q[0] followed by diagonal gates on q[0], <Z_0> = cos(theta_0),
    // so d<Z_0>/dtheta_0 = -sin(0.5).
    let grad_z0 = extract_json_f64(&shift_json, "gradientExpectationZ0");
    assert!(
        (grad_z0 - (-0.5_f64.sin())).abs() < 1e-9,
        "Expected gradientExpectationZ0 = {:.12}, got {:.12} (json: {})",
        -0.5_f64.sin(),
        grad_z0,
        shift_json
    );

    // 3. End-to-end native CLI binary tests on `examples/parametric_vqe.ql`.
    let vqe_path = repo_root().join("examples/parametric_vqe.ql");
    assert!(vqe_path.exists(), "Missing examples/parametric_vqe.ql");
    let vqe_path_str = vqe_path.to_str().unwrap();

    // `qlang check examples/parametric_vqe.ql`
    let check_out = Command::new(qlang_bin())
        .args(["check", vqe_path_str])
        .output()
        .expect("spawn qlang check");
    assert!(
        check_out.status.success(),
        "qlang check failed: {}",
        String::from_utf8_lossy(&check_out.stderr)
    );

    // `qlang qasm examples/parametric_vqe.ql`
    let qasm_out = Command::new(qlang_bin())
        .args(["qasm", vqe_path_str])
        .output()
        .expect("spawn qlang qasm");
    assert!(qasm_out.status.success());
    let qasm_stdout = String::from_utf8_lossy(&qasm_out.stdout);
    assert!(qasm_stdout.contains("input float[64] theta_0;"));
    assert!(qasm_stdout.contains("input float[64] theta_3;"));

    // `qlang transpile examples/parametric_vqe.ql --target linear --basis ibm-eagle`
    let transpile_out = Command::new(qlang_bin())
        .args([
            "transpile",
            vqe_path_str,
            "--target",
            "linear",
            "--basis",
            "ibm-eagle",
        ])
        .output()
        .expect("spawn qlang transpile");
    assert!(
        transpile_out.status.success(),
        "qlang transpile failed: {}",
        String::from_utf8_lossy(&transpile_out.stderr)
    );
    let transpile_stdout = String::from_utf8_lossy(&transpile_out.stdout);
    assert!(transpile_stdout.contains("input float[64] theta_0;"));

    // `qlang run examples/parametric_vqe.ql --bind "0.2,0.5,0.8,1.1" --json`
    let run_out = Command::new(qlang_bin())
        .args([
            "run",
            vqe_path_str,
            "--bind",
            "0.2,0.5,0.8,1.1",
            "--shots",
            "256",
            "--seed",
            "42",
            "--json",
        ])
        .output()
        .expect("spawn qlang run --bind");
    assert!(
        run_out.status.success(),
        "qlang run --bind failed: {}",
        String::from_utf8_lossy(&run_out.stderr)
    );
    assert!(String::from_utf8_lossy(&run_out.stdout).contains("\"numQubits\":4"));

    // `qlang param-shift examples/parametric_vqe.ql --param 0 --values "0.2,0.5,0.8,1.1"`
    let ps_out = Command::new(qlang_bin())
        .args([
            "param-shift",
            vqe_path_str,
            "--param",
            "0",
            "--values",
            "0.2,0.5,0.8,1.1",
            "--shots",
            "128",
            "--seed",
            "42",
        ])
        .output()
        .expect("spawn qlang param-shift");
    assert!(
        ps_out.status.success(),
        "qlang param-shift failed: {}",
        String::from_utf8_lossy(&ps_out.stderr)
    );
    let ps_stdout = String::from_utf8_lossy(&ps_out.stdout);
    let cli_grad = extract_json_f64(&ps_stdout, "gradientExpectationZ0");

    // Cross-check CLI param-shift gradient against central finite difference on parametric_vqe.ql!
    let vqe_source = fs::read_to_string(&vqe_path).unwrap();
    let vqe_circuit = compile_source("parametric_vqe", &vqe_source)
        .unwrap()
        .get_optimized_circuit()
        .clone();
    let eps = 1e-6;
    let p_plus = Statevector::simulate(&vqe_circuit.bind(&[0.2 + eps, 0.5, 0.8, 1.1]).unwrap()).unwrap();
    let p_minus = Statevector::simulate(&vqe_circuit.bind(&[0.2 - eps, 0.5, 0.8, 1.1]).unwrap()).unwrap();
    let fd_grad = (z0_expectation_from_state(&p_plus) - z0_expectation_from_state(&p_minus))
        / (2.0 * eps);
    assert!(
        (cli_grad - fd_grad).abs() < 1e-7,
        "CLI param-shift gradient ({:.12}) disagreed with FD ({:.12})",
        cli_grad,
        fd_grad
    );
}
