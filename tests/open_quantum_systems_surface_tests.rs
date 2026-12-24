//! Integration and physics tests for first-class `.ql` Open Quantum Systems syntax.
//!
//! Verifies surface parsing, static typing, affine ownership, IR lowering,
//! optimizer channel barriers, OpenQASM 3.0 pragmas, and exact density-matrix
//! / POVM simulation for `DensityMatrix`, `Channel`, `POVM`, and noisy circuits.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::qit::channel::QuantumChannel;
use q_lang::qit::state::DensityMatrix;
use q_lang::semantics::types::SemanticErrorKind;
use q_lang::simulator::density::DensityState;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::{check_source, compile_and_run, compile_and_verify, compile_source, CompileError};
use std::f64::consts::FRAC_1_SQRT_2;

/// Tolerance for floating-point quantum probability and entropy assertions.
const EPS: f64 = 1e-8;

/// Verifies noisy Bell circuits with independent single-qubit channels and tensor-product
/// channels match exact QIT density-matrix evolution bit-for-bit.
#[test]
fn test_noisy_bell_circuit_depolarizing_and_amplitude_damping() {
    let source_separate = r#"
        let depol: Channel = Channel.depolarizing(0.15);
        let damp: Channel = Channel.amplitudeDamping(0.2);

        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        h(q0);
        cx(q0, q1);
        depol.apply(q0);
        damp.apply(q1);
        let bell_out: Measurement = measure(q0, q1);
    "#;

    let source_tensored = r#"
        let depol: Channel = Channel.depolarizing(0.15);
        let damp: Channel = Channel.amplitudeDamping(0.2);
        let joint: Channel = depol.tensor(damp);

        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        h(q0);
        cx(q0, q1);
        joint.apply(q0, q1);
        let bell_out: Measurement = measure(q0, q1);
    "#;

    let (compiled_sep, report_sep) =
        compile_and_run("noisy_bell_sep", source_separate, 1024, DEFAULT_SEED)
            .expect("separate channel circuit should run");
    let (compiled_ten, report_ten) =
        compile_and_run("noisy_bell_ten", source_tensored, 1024, DEFAULT_SEED)
            .expect("tensored channel circuit should run");

    assert!(report_sep.is_noisy());
    assert!(report_ten.is_noisy());
    assert!((report_sep.get_norm_squared() - 1.0).abs() < EPS);
    assert!((report_ten.get_norm_squared() - 1.0).abs() < EPS);

    // Exact analytical QIT reference: (depol \otimes damp)(|\Phi^+><\Phi^+|)
    let depol_ref = QuantumChannel::depolarizing(0.15).expect("depol");
    let damp_ref = QuantumChannel::amplitude_damping(0.2).expect("damp");
    let joint_ref = depol_ref.tensor(&damp_ref).expect("tensor");
    let ref_dm = joint_ref
        .apply(&DensityMatrix::bell_phi_plus())
        .expect("apply");

    assert!((report_sep.get_purity() - ref_dm.purity()).abs() < EPS);
    assert!((report_ten.get_purity() - ref_dm.purity()).abs() < EPS);
    let ref_entropy = ref_dm.von_neumann_entropy().expect("entropy");
    assert!(
        (report_sep.get_von_neumann_entropy().expect("entropy") - ref_entropy).abs() < 1e-6
    );
    assert!(
        (report_ten.get_von_neumann_entropy().expect("entropy") - ref_entropy).abs() < 1e-6
    );

    // Verify exact final density states of both programs agree to machine precision.
    let rho_sep = DensityState::simulate(compiled_sep.get_optimized_circuit()).expect("rho_sep");
    let rho_ten = DensityState::simulate(compiled_ten.get_optimized_circuit()).expect("rho_ten");
    assert!(rho_sep.frobenius_distance(&rho_ten).expect("frob") < EPS);

    // Verify marginal probabilities match between separate and tensored circuits.
    let p_sep = report_sep.get_outcomes()[0].get_probabilities();
    let p_ten = report_ten.get_outcomes()[0].get_probabilities();
    for (a, b) in p_sep.iter().zip(p_ten.iter()) {
        assert!((a - b).abs() < EPS);
    }
    // Note: Readout `measure(q0, q1)` uses little-endian bit0=q0, bit1=q1 while ref_dm uses big-endian q0=MSB, q1=LSB.
    // Diagonal |00> (idx 0) and |11> (idx 3) are invariant; |01> and |10> swap between endiannesses.
    assert!((p_sep[0] - ref_dm.get_matrix().get(0, 0).get_re()).abs() < EPS);
    assert!((p_sep[1] - ref_dm.get_matrix().get(2, 2).get_re()).abs() < EPS);
    assert!((p_sep[2] - ref_dm.get_matrix().get(1, 1).get_re()).abs() < EPS);
    assert!((p_sep[3] - ref_dm.get_matrix().get(3, 3).get_re()).abs() < EPS);
}

/// Verifies generalized POVM measurements (`POVM.usdZeroVsPlus()`, `POVM.pauliX()`, `POVM.fromEffects`)
/// on both pure statevector circuits and noisy density-matrix circuits.
#[test]
fn test_povm_usd_and_pauli_measurements_on_pure_and_noisy_circuits() {
    let pure_usd = r#"
        let usd: POVM = POVM.usdZeroVsPlus();
        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();
        h(q1);
        let on_zero: Measurement = q0.measurePovm(usd);
        let on_plus: Measurement = measurePovm(q1, usd);
    "#;

    let (_, pure_report) =
        compile_and_run("pure_usd", pure_usd, 1024, DEFAULT_SEED).expect("pure USD should run");
    // Pure unitary circuit with POVM readout stays on the fast Statevector backend!
    assert!(!pure_report.is_noisy());
    assert!((pure_report.get_purity() - 1.0).abs() < EPS);

    let p_zero = pure_report.get_outcomes()[0].get_probabilities();
    let p_plus = pure_report.get_outcomes()[1].get_probabilities();
    assert_eq!(p_zero.len(), 3);
    assert_eq!(p_plus.len(), 3);
    let expected_conclusive = 1.0 - FRAC_1_SQRT_2;
    assert!((p_zero[0] - expected_conclusive).abs() < EPS);
    assert!(p_zero[1].abs() < EPS);
    assert!((p_zero[2] - FRAC_1_SQRT_2).abs() < EPS);
    assert!(p_plus[0].abs() < EPS);
    assert!((p_plus[1] - expected_conclusive).abs() < EPS);
    assert!((p_plus[2] - FRAC_1_SQRT_2).abs() < EPS);

    // Noisy phase-damped |+> measured with Pauli-X POVM and custom real-matrix POVM.
    let noisy_povm = r#"
        let dephase: Channel = Channel.phaseDamping(0.36);
        let px: POVM = POVM.pauliX();
        let custom_x: POVM = POVM.fromEffects([
            [[0.5, 0.5], [0.5, 0.5]],
            [[0.5, -0.5], [-0.5, 0.5]]
        ]);

        let a: Qubit = Qubit();
        h(a);
        a.apply(dephase);
        let out_a: Measurement = px.measure(a);

        let b: Qubit = Qubit();
        h(b);
        dephase.apply(b);
        let out_b: Measurement = b.measurePovm(custom_x);
    "#;

    let (_, noisy_report) = compile_and_run("noisy_povm", noisy_povm, 1024, DEFAULT_SEED)
        .expect("noisy POVM should run");
    assert!(noisy_report.is_noisy());
    // Off-diagonal coherence of |+> under phaseDamping(0.36) is 0.5 * sqrt(1 - 0.36) = 0.4,
    // so p(+) = 0.5 + 0.4 = 0.9 and p(-) = 0.5 - 0.4 = 0.1.
    let pa = noisy_report.get_outcomes()[0].get_probabilities();
    let pb = noisy_report.get_outcomes()[1].get_probabilities();
    assert!((pa[0] - 0.9).abs() < EPS);
    assert!((pa[1] - 0.1).abs() < EPS);
    assert!((pb[0] - 0.9).abs() < EPS);
    assert!((pb[1] - 0.1).abs() < EPS);
}

/// Verifies first-class `DensityMatrix`, `Channel`, and `POVM` compile-time algebra,
/// Stinespring/complementary evolution, Lüders post-states, `toRegister()`, and QIT-driven `if` flow.
#[test]
fn test_density_matrix_algebra_stinespring_and_compile_time_qit_control_flow() {
    let source = r#"
        let zero: DensityMatrix = DensityMatrix.basis(2, 0);
        let plus: DensityMatrix = DensityMatrix.plus();
        let mixed: DensityMatrix = DensityMatrix.mix([0.75, 0.25], [zero, plus]);
        let bell: DensityMatrix = DensityMatrix.bellPhiPlus();
        let werner_ent: DensityMatrix = DensityMatrix.werner(0.7);
        let werner_sep: DensityMatrix = DensityMatrix.werner(0.25);

        let damp: Channel = Channel.amplitudeDamping(0.3);
        let flip: Channel = Channel.bitFlip(0.1);
        let composed: Channel = damp.compose(flip);
        let full_dephase: Channel = Channel.completelyDephasing(2);

        let kraus_out: DensityMatrix = damp.evolve(plus);
        let stine_out: DensityMatrix = damp.stinespringEvolve(plus);
        let env_out: DensityMatrix = damp.complementary(plus);
        let purified: DensityMatrix = mixed.purify();
        let reduced_bell: DensityMatrix = bell.partialTraceB(2, 2);

        let usd: POVM = POVM.usdZeroVsPlus();
        let usd_probs: Array<Float> = usd.probabilities(plus);
        let post_plus: DensityMatrix = usd.postState(plus, 1);
        let qc_chan: Channel = usd.asChannel();

        let checks_pass: Bool =
            composed.isCptp()
            && full_dephase.isEntanglementBreaking()
            && !damp.isEntanglementBreaking()
            && damp.krausRank() == 2
            && damp.envDim() == 2
            && kraus_out.traceDistance(stine_out) < 0.000001
            && (kraus_out.entropy() - env_out.entropy()) < 0.000001
            && purified.purity() > 0.999999
            && reduced_bell.purity() < 0.500001
            && !werner_ent.isPpt(2, 2)
            && werner_sep.isPpt(2, 2)
            && werner_ent.concurrence() > 0.5
            && bell.chshWinProbability() > 0.85
            && bell.mutualInformation(2, 2) > 1.99
            && bell.coherentInformation(2, 2) > 0.99
            && usd_probs[0] < 0.000001
            && usd_probs[1] > 0.29
            && post_plus.fidelity(DensityMatrix.basis(2, 1)) > 0.999999
            && qc_chan.isCptp()
            && qc_chan.outputDim() == 3;

        // Encode the compile-time QIT verification boolean into a measured qubit: |1> iff all passed!
        let flag: Qubit = Qubit();
        if (checks_pass) {
            x(flag);
        }
        let flag_out: Measurement = flag.measure();

        // Test DensityMatrix -> circuit preparation & big-endian tensor ordering: |1> \otimes |0> = index 2 ("10")
        let prod: DensityMatrix = DensityMatrix.basis(2, 1).tensor(DensityMatrix.basis(2, 0));
        let prod_meas: Measurement = prod.measure();
        let prod_povm: Measurement = prod.measurePovm(POVM.computational(4));
        let reg: QRegister = prod.toRegister();
        let reg_q0: Measurement = reg[0].measure();
    "#;

    let (_, report) = compile_and_run("qit_surface", source, 512, DEFAULT_SEED)
        .expect("open-system QIT surface program should compile and run");
    assert!(report.is_noisy());

    // Outcome 0: `flag_out` must be |1> with probability 1.0, proving every QIT assertion passed!
    let flag_outcome = &report.get_outcomes()[0];
    assert_eq!(flag_outcome.get_most_likely_state(), 1);
    assert!((flag_outcome.get_most_likely_probability() - 1.0).abs() < EPS);

    // Outcome 1: `prod.measure()` must be state 2 ("10") with probability 1.0.
    let prod_outcome = &report.get_outcomes()[1];
    assert_eq!(prod_outcome.get_most_likely_state(), 2);
    assert_eq!(prod_outcome.format_bitstring(2), "10");
    assert!((prod_outcome.get_most_likely_probability() - 1.0).abs() < EPS);

    // Outcome 2: `prod.measurePovm(POVM.computational(4))` must select effect 2 with probability 1.0.
    let povm_outcome = &report.get_outcomes()[2];
    assert_eq!(povm_outcome.get_most_likely_state(), 2);
    assert!((povm_outcome.get_most_likely_probability() - 1.0).abs() < EPS);

    // Outcome 3: `reg[0]` holds subsystem A (|1>) with probability 1.0.
    let reg0_outcome = &report.get_outcomes()[3];
    assert_eq!(reg0_outcome.get_most_likely_state(), 1);
    assert!((reg0_outcome.get_most_likely_probability() - 1.0).abs() < EPS);
}

/// Verifies static affine no-cloning, use-after-POVM-measure, and CPTP enforcement.
#[test]
fn test_open_system_affine_no_cloning_and_cptp_safety() {
    // 1. Use-after-measure after `q.measurePovm(usd)`
    let use_after_povm = r#"
        let usd: POVM = POVM.usdZeroVsPlus();
        let q: Qubit = Qubit();
        let m: Measurement = q.measurePovm(usd);
        h(q);
    "#;
    match check_source(use_after_povm) {
        Err(CompileError::Semantic(errs)) => {
            assert!(errs
                .iter()
                .any(|e| *e.get_kind() == SemanticErrorKind::UseAfterMeasure));
        }
        other => panic!("Expected UseAfterMeasure after q.measurePovm, got {:?}", other),
    }

    // 2. Use-after-measure after `measurePovm(q, usd)` followed by a channel
    let channel_after_povm = r#"
        let usd: POVM = POVM.usdZeroVsPlus();
        let depol: Channel = Channel.depolarizing(0.1);
        let q: Qubit = Qubit();
        let m: Measurement = measurePovm(q, usd);
        depol.apply(q);
    "#;
    match check_source(channel_after_povm) {
        Err(CompileError::Semantic(errs)) => {
            assert!(errs
                .iter()
                .any(|e| *e.get_kind() == SemanticErrorKind::UseAfterMeasure));
        }
        other => panic!("Expected UseAfterMeasure after measurePovm, got {:?}", other),
    }

    // 3. No-cloning violation when applying a 2-qubit channel to duplicate qubit `q0, q0`
    let duplicate_channel_target = r#"
        let ch: Channel = Channel.depolarizing(0.1).tensor(Channel.bitFlip(0.1));
        let q0: Qubit = Qubit();
        ch.apply(q0, q0);
    "#;
    match check_source(duplicate_channel_target) {
        Err(CompileError::Semantic(errs)) => {
            assert!(errs
                .iter()
                .any(|e| *e.get_kind() == SemanticErrorKind::NoCloningViolation));
        }
        other => panic!(
            "Expected NoCloningViolation on duplicate channel target, got {:?}",
            other
        ),
    }

    // 4. Non-CPTP channel rejected at lowering when applied in a circuit
    let non_cptp_in_circuit = r#"
        let bad: Channel = Channel.fromKraus([[[2, 0], [0, 2]]]);
        let q: Qubit = Qubit();
        bad.apply(q);
    "#;
    match compile_source("bad_channel", non_cptp_in_circuit) {
        Err(CompileError::Lower(err)) => {
            assert!(err.get_message().contains("CPTP"));
        }
        other => panic!("Expected LowerError rejecting non-CPTP channel, got {:?}", other),
    }
}

/// Verifies optimizer preserves non-unitary channel barriers while still optimizing
/// commuting gates before/around channels, passes noisy differential verification,
/// and emits OpenQASM 3.0 pragmas.
#[test]
fn test_optimizer_channel_barriers_differential_verify_and_qasm() {
    // H -> damp -> H must NOT cancel H·H, whereas H·H on q1 (disjoint from damp on q0) MUST cancel!
    let source = r#"
        let damp: Channel = Channel.amplitudeDamping(0.5);
        let q0: Qubit = Qubit();
        let q1: Qubit = Qubit();

        // Redundant H*H before channel on q0 -> cancels
        h(q0);
        h(q0);
        // X puts q0 in |1>, then H -> damp -> H (must NOT cancel across damp!)
        x(q0);
        h(q0);
        damp.apply(q0);
        h(q0);

        // Redundant H*H on disjoint q1 straddling damp(q0) -> cancels
        h(q1);
        h(q1);

        let out0: Measurement = q0.measure();
        let out1: Measurement = q1.measurePovm(POVM.pauliX());
    "#;

    let (compiled, fidelity) =
        compile_and_verify("noisy_opt_verify", source).expect("noisy verify should succeed");
    assert!(
        (fidelity - 1.0).abs() < 1e-8,
        "Expected unit Uhlmann fidelity between unoptimized and optimized noisy circuits, got {}",
        fidelity
    );

    let opt = compiled.get_optimization_report();
    // 4 redundant Hadamards (2 on q0 before x, 2 on q1) cancel, leaving 4 instructions: X, H, Channel, H.
    assert_eq!(opt.get_gates_before(), 8);
    assert_eq!(opt.get_gates_after(), 4);

    let qasm = compiled.get_openqasm3();
    assert!(qasm.starts_with("OPENQASM 3.0;"));
    assert!(qasm.contains("pragma qlang.channel"));
    assert!(qasm.contains("pragma qlang.povm"));
}
