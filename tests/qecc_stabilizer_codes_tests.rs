//! Verification tests for Quantum Error Correction Codes (`src/qecc/`).
//!
//! Validates Sorbonne QIT `QM5 QECC.pdf` across all 5 canonical stabilizer codes:
//! - Exact Knill–Laflamme conditions $P E_i^\dagger E_j P = \alpha_{ij} P$
//! - Exhaustive single-qubit Pauli recovery (`BitFlip3`, `PhaseFlip3`, `Perfect5`, `Steane7`, `Shor9`)
//! - Continuous-rotation error discretization via projective syndrome measurement (QM5 Slide 17)
//! - Break-even logical error suppression ($p_L < p$) under i.i.d. bit-flip, phase-flip, and depolarizing noise
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::mbqc::graph_state::PauliOp;
use q_lang::qecc::stabilizer::{CodeFamily, NoiseModel, StabilizerCode};
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::DEFAULT_SEED;

/// Proves Knill–Laflamme conditions hold for every pair of correctable single-qubit errors on all 5 codes.
#[test]
fn test_knill_laflamme_conditions_all_five_codes() {
    let cases = [
        (CodeFamily::BitFlip3, 16usize),
        (CodeFamily::PhaseFlip3, 16),
        (CodeFamily::Perfect5, 256),
        (CodeFamily::Steane7, 484),
        (CodeFamily::Shor9, 784),
    ];
    for (family, expected_pairs) in cases {
        let code = StabilizerCode::new(family);
        let checked = code
            .verify_knill_laflamme()
            .unwrap_or_else(|e| panic!("Knill-Laflamme failed for {:?}: {}", family, e));
        assert_eq!(checked, expected_pairs);
        assert!(code.emit_encoding_qasm().starts_with("OPENQASM 3.0;"));
    }
}

/// Exhaustively injects every correctable single-qubit Pauli error across all 5 codes and verifies fidelity 1.0.
#[test]
fn test_exhaustive_single_qubit_pauli_recovery_all_five_codes() {
    let alpha = Complex::new(0.6, 0.0);
    let beta = Complex::new(0.0, 0.8);

    // 3-qubit bit-flip corrects every X_q
    let bf = StabilizerCode::new(CodeFamily::BitFlip3);
    for q in 0..3 {
        let rep = bf.inject_and_recover_pauli(alpha, beta, q, PauliOp::X).unwrap();
        assert!((rep.get_recovered_fidelity() - 1.0).abs() < 1e-12);
    }

    // 3-qubit phase-flip corrects every Z_q
    let pf = StabilizerCode::new(CodeFamily::PhaseFlip3);
    for q in 0..3 {
        let rep = pf.inject_and_recover_pauli(alpha, beta, q, PauliOp::Z).unwrap();
        assert!((rep.get_recovered_fidelity() - 1.0).abs() < 1e-12);
    }

    // 5-qubit perfect, 7-qubit Steane, and 9-qubit Shor correct EVERY single-qubit X, Y, Z!
    for family in [CodeFamily::Perfect5, CodeFamily::Steane7, CodeFamily::Shor9] {
        let code = StabilizerCode::new(family);
        for q in 0..code.get_num_physical() {
            for op in [PauliOp::X, PauliOp::Y, PauliOp::Z] {
                let rep = code.inject_and_recover_pauli(alpha, beta, q, op).unwrap();
                assert!(
                    (rep.get_recovered_fidelity() - 1.0).abs() < 1e-11,
                    "{:?} failed to recover {:?} on qubit {}: fidelity = {:.12}",
                    family,
                    op,
                    q,
                    rep.get_recovered_fidelity()
                );
            }
        }
    }
}

/// Proves continuous single-qubit rotations discretize cleanly into syndrome branches with fidelity 1.0 (QM5 Slide 17).
#[test]
fn test_continuous_rotation_error_discretization() {
    let alpha = Complex::new(0.6, 0.0);
    let beta = Complex::new(0.0, 0.8);

    for (family, qubit) in [
        (CodeFamily::Perfect5, 2usize),
        (CodeFamily::Steane7, 4),
        (CodeFamily::Shor9, 5),
    ] {
        let code = StabilizerCode::new(family);
        let rep = code
            .correct_continuous_rotation(alpha, beta, qubit, 0.8, 1.1)
            .unwrap();
        assert!(rep.get_branches_observed() >= 2);
        assert!((rep.get_total_probability() - 1.0).abs() < 1e-10);
        assert!(
            (rep.get_min_branch_fidelity() - 1.0).abs() < 1e-10,
            "{:?} continuous discretization fidelity failed: {:.12}",
            family,
            rep.get_min_branch_fidelity()
        );
    }
}

/// Proves break-even logical error suppression (p_L < p) under bit-flip, phase-flip, and depolarizing noise.
#[test]
fn test_noisy_channel_break_even_advantage() {
    // 3-qubit bit-flip at p = 0.10: analytical p_L = 3p^2 - 2p^3 = 0.028 < 0.10.
    let bf = StabilizerCode::new(CodeFamily::BitFlip3);
    let bf_rep = bf
        .simulate_noisy_channel(NoiseModel::BitFlip, 0.10, 10_000, DEFAULT_SEED)
        .unwrap();
    assert!(bf_rep.has_qecc_advantage());
    assert!((bf_rep.get_logical_error_rate() - 0.028).abs() < 0.01);

    // 3-qubit phase-flip at p = 0.10: analytical p_L = 0.028 < 0.10.
    let pf = StabilizerCode::new(CodeFamily::PhaseFlip3);
    let pf_rep = pf
        .simulate_noisy_channel(NoiseModel::PhaseFlip, 0.10, 10_000, DEFAULT_SEED)
        .unwrap();
    assert!(pf_rep.has_qecc_advantage());
    assert!((pf_rep.get_logical_error_rate() - 0.028).abs() < 0.01);

    // Distance-3 codes under full depolarizing noise at p = 0.03: p_L < 0.03.
    for family in [CodeFamily::Perfect5, CodeFamily::Steane7, CodeFamily::Shor9] {
        let code = StabilizerCode::new(family);
        let rep = code
            .simulate_noisy_channel(NoiseModel::Depolarizing, 0.03, 6_000, DEFAULT_SEED)
            .unwrap();
        assert!(
            rep.has_qecc_advantage(),
            "{:?} should beat p=0.03 under depolarizing noise, got p_L={:.4}",
            family,
            rep.get_logical_error_rate()
        );
    }
}
