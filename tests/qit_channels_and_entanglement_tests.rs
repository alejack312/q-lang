//! Verification tests for General Quantum Information Theory primitives (`src/qit/`).
//!
//! Validates exact mathematical theorems from Sorbonne QIT (QM1–QM2) and QIOv (Lectures 1–4, 7):
//! - Choi–Jamiołkowski isomorphism, CP/TP verification, and minimal Kraus reconstruction
//! - Stinespring dilation ($V^\dagger V = I$, $\operatorname{Tr}_E(V\rho V^\dagger) = \Lambda(\rho)$)
//!   and pure-input system/environment entropy equality $S(\Lambda(\rho)) = S(\Lambda^c(\rho))$
//! - Non-CP rejection of the transpose map ($J(T) = \text{SWAP}$ has eigenvalue $-1$)
//! - Horodecki–Shor–Ruskai entanglement-breaking channel threshold ($p = 1/2$ for depolarizing)
//! - Purification theorem, Peres–Horodecki PPT criterion, negativity, and Wootters concurrence
//! - Trace distance, Uhlmann–Jozsa fidelity, Fuchs–van de Graaf bounds, CHSH Tsirelson bound
//! - Optimal Unambiguous State Discrimination (USD) POVM, Lüders instrument, and QC channel view
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::qit::channel::{Povm, QuantumChannel};
use q_lang::qit::matrix::Matrix;
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use std::f64::consts::FRAC_1_SQRT_2;

/// Proves Choi–Jamiołkowski round-trip reconstructs minimal canonical Kraus operators identically.
#[test]
fn test_choi_isomorphism_and_kraus_reconstruction() {
    let amp = QuantumChannel::amplitude_damping(0.35).unwrap();
    assert!(amp.is_cptp().unwrap());
    assert_eq!(amp.kraus_rank().unwrap(), 2);

    let choi = amp.choi_matrix().unwrap();
    let reconstructed = QuantumChannel::from_choi(&choi, 2, 2).unwrap();
    assert!(reconstructed.is_cptp().unwrap());
    assert_eq!(reconstructed.get_kraus_operators().len(), 2);

    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();
    let out_orig = amp.apply(&plus).unwrap();
    let out_recon = reconstructed.apply(&plus).unwrap();
    assert!(out_orig
        .get_matrix()
        .approx_eq(out_recon.get_matrix(), 1e-11));

    // Verify amplitude damping on |1><1| gives (1-gamma)|1><1| + gamma|0><0| (QIT note 03).
    let one = DensityMatrix::basis(2, 1).unwrap();
    let damped = amp.apply(&one).unwrap();
    assert!((damped.get_matrix().get(0, 0).get_re() - 0.35).abs() < 1e-12);
    assert!((damped.get_matrix().get(1, 1).get_re() - 0.65).abs() < 1e-12);
}

/// Proves Stinespring dilation satisfies V^dag V = I, Tr_E(V rho V^dag) = Lambda(rho),
/// and S(Lambda(|psi><psi|)) = S(Lambda^c(|psi><psi|)) for pure inputs.
#[test]
fn test_stinespring_dilation_and_complementary_entropy_equality() {
    let channels = [
        QuantumChannel::amplitude_damping(0.3).unwrap(),
        QuantumChannel::phase_damping(0.6).unwrap(),
        QuantumChannel::depolarizing(0.25).unwrap(),
    ];
    let pure_input = DensityMatrix::from_ket(&[
        Complex::new(0.6, 0.0),
        Complex::new(0.0, 0.8),
    ])
    .unwrap();

    for channel in &channels {
        let dilation = channel.stinespring().unwrap();
        assert!(dilation.is_valid_isometry(), "V^dagger V must equal I");

        let via_kraus = channel.apply(&pure_input).unwrap();
        let via_stinespring = dilation.apply(&pure_input).unwrap();
        assert!(via_kraus
            .get_matrix()
            .approx_eq(via_stinespring.get_matrix(), 1e-11));

        // Pure input => joint output V|psi> is pure => S(rho_O) == S(rho_E).
        let env_state = dilation.apply_complementary(&pure_input).unwrap();
        let s_out = via_stinespring.von_neumann_entropy().unwrap();
        let s_env = env_state.von_neumann_entropy().unwrap();
        assert!(
            (s_out - s_env).abs() < 1e-10,
            "Pure-input system entropy {:.10} must equal complementary entropy {:.10}",
            s_out,
            s_env
        );
    }
}

/// Proves the transpose map has Choi operator SWAP with eigenvalue -1 and is rejected as non-CP.
#[test]
fn test_transpose_map_choi_is_swap_and_not_completely_positive() {
    // J(T) = sum_{ij} |i><j| \otimes |j><i| = SWAP on C^2 \otimes C^2.
    let swap = Matrix::from_entries(
        4,
        4,
        vec![
            Complex::ONE, Complex::ZERO, Complex::ZERO, Complex::ZERO,
            Complex::ZERO, Complex::ZERO, Complex::ONE, Complex::ZERO,
            Complex::ZERO, Complex::ONE, Complex::ZERO, Complex::ZERO,
            Complex::ZERO, Complex::ZERO, Complex::ZERO, Complex::ONE,
        ],
    )
    .unwrap();
    let spec = swap.hermitian_eigen().unwrap();
    let min_ev = *spec.get_eigenvalues().last().unwrap();
    assert!((min_ev - (-1.0)).abs() < 1e-12);

    let err = QuantumChannel::from_choi(&swap, 2, 2)
        .expect_err("Transpose map is positive but not completely positive");
    assert!(err.contains("not completely positive"));
}

/// Proves Horodecki–Shor–Ruskai entanglement-breaking criterion on depolarizing and dephasing channels.
#[test]
fn test_entanglement_breaking_channels() {
    let depol_low = QuantumChannel::depolarizing(0.25).unwrap();
    assert!(!depol_low.is_entanglement_breaking().unwrap());

    let depol_high = QuantumChannel::depolarizing(0.6).unwrap();
    assert!(depol_high.is_entanglement_breaking().unwrap());

    let dephasing = QuantumChannel::completely_dephasing(2).unwrap();
    assert!(dephasing.is_entanglement_breaking().unwrap());
}

/// Proves purification theorem: Tr_E(|Psi_AE><Psi_AE|) recovers any mixed density matrix rho.
#[test]
fn test_purification_recovers_mixed_state() {
    let zero = DensityMatrix::basis(2, 0).unwrap();
    let one = DensityMatrix::basis(2, 1).unwrap();
    let mixed = DensityMatrix::mixture(&[(0.7, zero), (0.3, one)]).unwrap();

    let (purified_ket, env_dim) = mixed.purify().unwrap();
    assert_eq!(env_dim, 2);
    let joint = DensityMatrix::from_ket(&purified_ket).unwrap();
    assert!((joint.purity() - 1.0).abs() < 1e-12);

    let recovered = joint.partial_trace_b(2, env_dim).unwrap();
    assert!(recovered.get_matrix().approx_eq(mixed.get_matrix(), 1e-12));
}

/// Proves exact PPT, negativity, concurrence, entropy, and CHSH Tsirelson bound on Bell and Werner states.
#[test]
fn test_bell_and_werner_entanglement_and_chsh() {
    let phi_plus = DensityMatrix::bell_phi_plus();
    assert!(!phi_plus.is_ppt(2, 2).unwrap());
    assert!((phi_plus.negativity(2, 2).unwrap() - 0.5).abs() < 1e-10);
    assert!((phi_plus.concurrence().unwrap() - 1.0).abs() < 1e-10);
    assert!((phi_plus.mutual_information(2, 2).unwrap() - 2.0).abs() < 1e-10);
    assert!((phi_plus.coherent_information(2, 2).unwrap() - 1.0).abs() < 1e-10);

    let reduced_a = phi_plus.partial_trace_b(2, 2).unwrap();
    assert!((reduced_a.von_neumann_entropy().unwrap() - 1.0).abs() < 1e-10);

    let tsirelson = (2.0 + 2.0f64.sqrt()) / 4.0;
    assert!((phi_plus.chsh_win_probability().unwrap() - tsirelson).abs() < 1e-10);

    // Werner states: separable for p <= 1/3, entangled for p > 1/3 with C(W(p)) = (3p - 1)/2.
    let werner_sep = DensityMatrix::werner(0.25).unwrap();
    assert!(werner_sep.is_ppt(2, 2).unwrap());
    assert!(werner_sep.negativity(2, 2).unwrap() < 1e-12);
    assert!(werner_sep.concurrence().unwrap() < 1e-12);

    let werner_ent = DensityMatrix::werner(0.7).unwrap();
    assert!(!werner_ent.is_ppt(2, 2).unwrap());
    assert!((werner_ent.negativity(2, 2).unwrap() - 0.275).abs() < 1e-10);
    assert!((werner_ent.concurrence().unwrap() - 0.55).abs() < 1e-10);
}

/// Proves trace distance, Uhlmann–Jozsa fidelity, and Fuchs–van de Graaf bounds.
#[test]
fn test_trace_distance_fidelity_and_fuchs_van_de_graaf() {
    let zero = DensityMatrix::basis(2, 0).unwrap();
    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();

    // Sorbonne QIT note 05 worked example: D(|0>, |+>) = F(|0>, |+>) = 1/sqrt(2).
    assert!((zero.trace_distance(&plus).unwrap() - FRAC_1_SQRT_2).abs() < 1e-12);
    assert!((zero.fidelity(&plus).unwrap() - FRAC_1_SQRT_2).abs() < 1e-12);

    // Mixed states satisfy 1 - F <= D <= sqrt(1 - F^2).
    let rho = QuantumChannel::amplitude_damping(0.2).unwrap().apply(&plus).unwrap();
    let sigma = QuantumChannel::depolarizing(0.3).unwrap().apply(&zero).unwrap();
    let d = rho.trace_distance(&sigma).unwrap();
    let f = rho.fidelity(&sigma).unwrap();
    assert!(1.0 - f <= d + 1e-10);
    assert!(d <= (1.0 - f * f).sqrt() + 1e-10);
}

/// Proves optimal USD POVM achieves zero false positives, p(?) = 1/sqrt(2), and lifts to a QC channel.
#[test]
fn test_usd_povm_luders_instrument_and_qc_channel() {
    let povm = Povm::usd_zero_vs_plus().unwrap();
    let zero = DensityMatrix::basis(2, 0).unwrap();
    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();

    let p_zero = povm.probabilities(&zero).unwrap();
    assert!((p_zero[0] - (1.0 - FRAC_1_SQRT_2)).abs() < 1e-12);
    assert!(p_zero[1].abs() < 1e-12, "USD must never misidentify |0> as |+>");
    assert!((p_zero[2] - FRAC_1_SQRT_2).abs() < 1e-12);

    let p_plus = povm.probabilities(&plus).unwrap();
    assert!(p_plus[0].abs() < 1e-12, "USD must never misidentify |+> as |0>");
    assert!((p_plus[1] - (1.0 - FRAC_1_SQRT_2)).abs() < 1e-12);
    assert!((p_plus[2] - FRAC_1_SQRT_2).abs() < 1e-12);

    // Lüders instrument probabilities match POVM and yield valid post-measurement states.
    let luders = povm.luders_instrument(&zero).unwrap();
    let total_p: f64 = luders.iter().map(|o| o.get_probability()).sum();
    assert!((total_p - 1.0).abs() < 1e-12);
    assert!(luders[0].get_post_state().is_some());
    assert!(luders[1].get_post_state().is_none());

    // "Everything is a channel": POVM -> QC channel matches probabilities on its diagonal.
    let qc_channel = povm.as_quantum_channel().unwrap();
    assert!(qc_channel.is_cptp().unwrap());
    let classical_out = qc_channel.apply(&zero).unwrap();
    for (idx, &expected) in p_zero.iter().enumerate() {
        assert!((classical_out.get_matrix().get(idx, idx).get_re() - expected).abs() < 1e-11);
    }
}
