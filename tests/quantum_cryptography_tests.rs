//! Verification tests for Quantum Cryptography (`src/crypto/`).
//!
//! Validates Sorbonne QIT Note 04 and QCrypt Notes 02, 03, & 05:
//! - Quantum Teleportation: uniform 1/4 Bell-branch probabilities and exact fidelity 1.0
//! - Superdense Coding: exact 1.0 recovery for all four 2-bit messages (00, 01, 10, 11)
//! - BB84 QKD: honest key extraction via 2-universal Toeplitz privacy amplification,
//!   intercept-and-resend QBER ~= 25% abort detection, and finite-size key bounds
//! - Devetak–Winter / Shor–Preskill threshold (Q* ~= 11.00%) and intercept-resend rate
//! - Classical–Quantum (cq) state Holevo chi and trace-distance secrecy metric
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::crypto::bb84::{
    analyze_cq_state, binary_entropy, devetak_winter_bb84_rate, intercept_resend_rate, run_bb84,
    Bb84Config,
};
use q_lang::crypto::protocols::{run_superdense_coding, run_teleportation};
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::DEFAULT_SEED;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Proves Quantum Teleportation reconstructs arbitrary Bloch states with fidelity 1.0 across all 4 branches.
#[test]
fn test_quantum_teleportation_all_four_bell_branches() {
    for &(theta, phi) in &[(1.23, 2.41), (PI / 2.0, PI / 4.0), (0.0, 0.0), (PI, 1.0)] {
        let rep = run_teleportation(theta, phi).unwrap();
        assert_eq!(rep.get_branches().len(), 4);
        assert!((rep.get_min_fidelity() - 1.0).abs() < 1e-12);
        for branch in rep.get_branches() {
            assert!(
                (branch.get_probability() - 0.25).abs() < 1e-12,
                "Each Bell outcome must have exact probability 0.25"
            );
            assert!((branch.get_fidelity() - 1.0).abs() < 1e-12);
        }
        assert!(rep.get_circuit_qasm().starts_with("OPENQASM 3.0;"));
    }
}

/// Proves Superdense Coding transmits all four 2-bit classical messages with exact probability 1.0.
#[test]
fn test_superdense_coding_all_four_bit_pairs() {
    for b0 in 0u8..=1 {
        for b1 in 0u8..=1 {
            let rep = run_superdense_coding(b0, b1).unwrap();
            assert_eq!(rep.get_sent_bits(), (b0, b1));
            assert_eq!(rep.get_decoded_bits(), (b0, b1));
            assert!((rep.get_success_probability() - 1.0).abs() < 1e-12);
            assert!(rep.get_openqasm3().starts_with("OPENQASM 3.0;"));
        }
    }
}

/// Proves BB84 extracts a matching Toeplitz-hashed secret key on honest channels and aborts under Eve.
#[test]
fn test_bb84_honest_key_extraction_and_eavesdropper_abort() {
    // 1. Honest noiseless run: QBER = 0, positive finite key extracted and matching.
    let honest_cfg = Bb84Config::new(4000, 0.0, 0.0, 0.25, 1e-6, DEFAULT_SEED).unwrap();
    let honest = run_bb84(&honest_cfg);
    assert!(!honest.is_aborted());
    assert!(honest.get_observed_qber() < 1e-12);
    assert!((honest.get_devetak_winter_rate() - 1.0).abs() < 1e-12);
    assert!(honest.get_finite_key_length() > 500);
    assert!(honest.keys_match());
    assert!(!honest.get_extracted_key_hex().is_empty());

    // 2. Full intercept-and-resend Eve (r = 1.0): expected QBER = 25%, protocol must abort!
    let eve_cfg = Bb84Config::new(8000, 1.0, 0.0, 0.25, 1e-6, DEFAULT_SEED).unwrap();
    let eve = run_bb84(&eve_cfg);
    assert!((eve.get_expected_qber() - 0.25).abs() < 1e-12);
    assert!(
        (eve.get_observed_qber() - 0.25).abs() < 0.04,
        "Intercept-resend QBER should cluster near 0.25, got {:.4}",
        eve.get_observed_qber()
    );
    assert!(eve.is_aborted());
    assert_eq!(eve.get_finite_key_length(), 0);
    assert_eq!(eve.get_devetak_winter_rate(), 0.0);

    // 3. Low channel noise (2%): still yields positive Devetak-Winter rate and finite key.
    let noisy_cfg = Bb84Config::new(8000, 0.0, 0.02, 0.25, 1e-6, 42).unwrap();
    let noisy = run_bb84(&noisy_cfg);
    assert!(!noisy.is_aborted());
    assert!(noisy.get_devetak_winter_rate() > 0.65);
    assert!(noisy.get_finite_key_length() > 100);
}

/// Proves exact Devetak-Winter threshold (Q* ~= 11.00%) and QCrypt Lecture 3 intercept-resend rate.
#[test]
fn test_devetak_winter_and_intercept_resend_formulas() {
    assert!((binary_entropy(0.5) - 1.0).abs() < 1e-12);
    assert!((devetak_winter_bb84_rate(0.0) - 1.0).abs() < 1e-12);
    assert!(devetak_winter_bb84_rate(0.109) > 0.0);
    assert_eq!(devetak_winter_bb84_rate(0.111), 0.0);

    // QCrypt Note 03 worked rate: k(r) = 1 - h_2(r/4) - r/2.
    assert!((intercept_resend_rate(0.0) - 1.0).abs() < 1e-12);
    assert_eq!(intercept_resend_rate(1.0), 0.0);
    let expected_half = 1.0 - binary_entropy(0.125) - 0.25;
    assert!((intercept_resend_rate(0.5) - expected_half).abs() < 1e-12);
}

/// Proves CQ-state Holevo chi and trace-distance secrecy on perfect, leaked, and partial ensembles.
#[test]
fn test_cq_state_holevo_and_secrecy_trace_distance() {
    // Perfect secrecy: Eve's state is independent of X -> chi = 0, secrecy distance = 0.
    let mix = DensityMatrix::maximally_mixed(2).unwrap();
    let perfect = analyze_cq_state(&[(0.5, mix.clone()), (0.5, mix)]).unwrap();
    assert!(perfect.get_holevo_chi() < 1e-12);
    assert!(perfect.get_secrecy_trace_distance() < 1e-12);

    // Complete leak: orthogonal Eve states |0>, |1> -> chi = 1.0 bit, secrecy distance = 0.5.
    let leaked = analyze_cq_state(&[
        (0.5, DensityMatrix::basis(2, 0).unwrap()),
        (0.5, DensityMatrix::basis(2, 1).unwrap()),
    ])
    .unwrap();
    assert!((leaked.get_holevo_chi() - 1.0).abs() < 1e-10);
    assert!((leaked.get_secrecy_trace_distance() - 0.5).abs() < 1e-10);

    // Partial leak: non-orthogonal |0>, |+> -> chi = h_2((1 + 1/sqrt(2))/2), D = 1/(2*sqrt(2)).
    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();
    let partial = analyze_cq_state(&[
        (0.5, DensityMatrix::basis(2, 0).unwrap()),
        (0.5, plus),
    ])
    .unwrap();
    let expected_chi = binary_entropy(0.5 * (1.0 + FRAC_1_SQRT_2));
    assert!((partial.get_holevo_chi() - expected_chi).abs() < 1e-10);
    assert!((partial.get_secrecy_trace_distance() - 0.5 * FRAC_1_SQRT_2).abs() < 1e-10);
}
