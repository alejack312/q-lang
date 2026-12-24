//! Verification tests for Quantum Metrology (`src/metrology/`).
//!
//! Validates Sorbonne MU4PY223 (`FisherSummary.pdf` & `QuantumMetrologyTheory.pdf`):
//! - SLD equation $\frac{1}{2}(\rho L + L\rho) = \partial_\theta \rho$ and CFI saturation $I(\phi) = F_Q$
//! - Standard Quantum Limit ($F_Q = n$) vs. Heisenberg Limit ($F_Q = n^2$)
//! - QFI properties: Additivity, Convexity, and CPTP Monotonicity under dephasing
//! - Multi-parameter Bloch-sphere QFIM $\operatorname{diag}(1, \sin^2\theta)$ and depolarizing scaling
//! - Frequentist MLE & Bayesian posterior convergence to the Quantum Cramér–Rao Bound
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::metrology::fisher::{
    classical_fisher_information, collective_phase_generator, compare_sql_vs_heisenberg,
    quantum_fisher_information_matrix, run_phase_estimation_inference, unitary_qfi,
};
use q_lang::qit::channel::QuantumChannel;
use q_lang::qit::matrix::Matrix;
use q_lang::qit::state::DensityMatrix;
use q_lang::simulator::complex::Complex;
use q_lang::simulator::sampler::DEFAULT_SEED;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Proves SLD solves (rho L + L rho)/2 = d_rho, QFI = 1 for P(phi)|+>, and X-basis CFI saturates QFI.
#[test]
fn test_sld_equation_and_cfi_saturation() {
    let phi = 0.7f64;
    let state = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::from_phase(phi).scale(FRAC_1_SQRT_2),
    ])
    .unwrap();
    let gen = collective_phase_generator(1); // |1><1|
    let qfi_rep = unitary_qfi(&state, &gen).unwrap();
    assert!((qfi_rep.get_qfi() - 1.0).abs() < 1e-11);
    assert!((qfi_rep.get_qcrb_std(100) - 0.1).abs() < 1e-11);

    // Check SLD Lyapunov identity: 0.5 * (rho L + L rho) == d_rho = -i [G, rho].
    let rho = state.get_matrix();
    let d_rho = gen
        .mul(rho)
        .unwrap()
        .sub(&rho.mul(&gen).unwrap())
        .unwrap()
        .scale(Complex::new(0.0, -1.0));
    let lhs = rho
        .mul(qfi_rep.get_sld())
        .unwrap()
        .add(&qfi_rep.get_sld().mul(rho).unwrap())
        .unwrap()
        .scale(Complex::new(0.5, 0.0));
    assert!(lhs.approx_eq(&d_rho, 1e-11));

    // X-basis measurement {|+><+|, |-><-|} saturates QFI: I(phi) == 1.0 == F_Q.
    let plus = [
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ];
    let minus = [
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(-FRAC_1_SQRT_2, 0.0),
    ];
    let x_povm = vec![
        Matrix::outer_product(&plus, &plus),
        Matrix::outer_product(&minus, &minus),
    ];
    let cfi_x = classical_fisher_information(&state, &d_rho, &x_povm).unwrap();
    assert!((cfi_x - 1.0).abs() < 1e-10);

    // Z-basis measurement carries zero phase information: I(phi) == 0.0 <= F_Q.
    let z_povm = vec![
        DensityMatrix::basis(2, 0).unwrap().get_matrix().clone(),
        DensityMatrix::basis(2, 1).unwrap().get_matrix().clone(),
    ];
    let cfi_z = classical_fisher_information(&state, &d_rho, &z_povm).unwrap();
    assert!(cfi_z < 1e-12);
}

/// Proves SQL (n) vs. Heisenberg (n^2) scaling, additivity, convexity, and CPTP monotonicity under dephasing.
#[test]
fn test_sql_heisenberg_scaling_and_qfi_properties() {
    for n in [1usize, 2, 3, 6] {
        let rep = compare_sql_vs_heisenberg(n, 0.0).unwrap();
        assert!((rep.get_sql_qfi() - (n as f64)).abs() < 1e-10);
        assert!((rep.get_ghz_qfi() - ((n * n) as f64)).abs() < 1e-10);
        assert!((rep.get_quantum_advantage_ratio() - (n as f64)).abs() < 1e-10);
    }

    // CPTP Monotonicity (Property 7): dephasing lambda=0.2 strictly lowers QFI for n=3.
    let noisy = compare_sql_vs_heisenberg(3, 0.2).unwrap();
    assert!((noisy.get_sql_qfi() - 3.0 * 0.8).abs() < 1e-10);
    assert!((noisy.get_ghz_qfi() - 9.0 * 0.8f64.powi(3)).abs() < 1e-10);
    assert!(noisy.get_ghz_qfi() < 9.0);

    // Convexity (Property 6): F_Q(0.5*rho1 + 0.5*rho2) <= 0.5*F_Q(rho1) + 0.5*F_Q(rho2).
    let plus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();
    let minus = DensityMatrix::from_ket(&[
        Complex::new(FRAC_1_SQRT_2, 0.0),
        Complex::new(-FRAC_1_SQRT_2, 0.0),
    ])
    .unwrap();
    let gen = collective_phase_generator(1);
    let mix = DensityMatrix::mixture(&[(0.5, plus.clone()), (0.5, minus.clone())]).unwrap();
    let f_mix = unitary_qfi(&mix, &gen).unwrap().get_qfi();
    let f_avg = 0.5 * unitary_qfi(&plus, &gen).unwrap().get_qfi()
        + 0.5 * unitary_qfi(&minus, &gen).unwrap().get_qfi();
    assert!(f_mix <= f_avg + 1e-12);
    assert!(f_mix < 1e-12, "50/50 |+>/|-> mixture is I/2 with QFI = 0");
}

/// Proves multi-parameter Bloch QFIM equals diag(1, sin^2(theta)) and scales by (1 - 4p/3)^2 under depolarizing noise.
#[test]
fn test_multiparameter_qfim_bloch_sphere_and_depolarizing() {
    let theta = PI / 3.0;
    let (sin_h, cos_h) = (theta / 2.0).sin_cos();
    let pure = DensityMatrix::from_ket(&[Complex::new(cos_h, 0.0), Complex::new(sin_h, 0.0)]).unwrap();

    let gy_half = Matrix::from_entries(
        2,
        2,
        vec![
            Complex::ZERO,
            Complex::new(0.0, -0.5),
            Complex::new(0.0, 0.5),
            Complex::ZERO,
        ],
    )
    .unwrap();
    let g_phi = collective_phase_generator(1);

    let compute_qfim_for = |st: &DensityMatrix| -> Vec<Vec<f64>> {
        let rho = st.get_matrix();
        let d_th = gy_half
            .mul(rho)
            .unwrap()
            .sub(&rho.mul(&gy_half).unwrap())
            .unwrap()
            .scale(Complex::new(0.0, -1.0));
        let d_ph = g_phi
            .mul(rho)
            .unwrap()
            .sub(&rho.mul(&g_phi).unwrap())
            .unwrap()
            .scale(Complex::new(0.0, -1.0));
        quantum_fisher_information_matrix(st, &[d_th, d_ph]).unwrap()
    };

    let qfim_pure = compute_qfim_for(&pure);
    assert!((qfim_pure[0][0] - 1.0).abs() < 1e-10);
    assert!((qfim_pure[1][1] - theta.sin().powi(2)).abs() < 1e-10);
    assert!(qfim_pure[0][1].abs() < 1e-10);

    let p = 0.3;
    let noisy = QuantumChannel::depolarizing(p).unwrap().apply(&pure).unwrap();
    let qfim_noisy = compute_qfim_for(&noisy);
    let vis_sq = (1.0 - (4.0 / 3.0) * p).powi(2);
    assert!((qfim_noisy[0][0] - vis_sq).abs() < 1e-10);
    assert!((qfim_noisy[1][1] - vis_sq * theta.sin().powi(2)).abs() < 1e-10);
}

/// Proves Frequentist MLE and Bayesian posterior approach the 4-qubit GHZ Heisenberg QCRB.
#[test]
fn test_frequentist_mle_bayesian_inference_and_qcrb() {
    let true_phi = 0.30; // inside (0, pi/4)
    let rep = run_phase_estimation_inference(true_phi, 4, 2000, DEFAULT_SEED).unwrap();
    assert!((rep.get_classical_fisher_info() - 16.0).abs() < 1e-10);
    assert!((rep.get_quantum_fisher_info() - 16.0).abs() < 1e-10);

    let expected_qcrb = 1.0 / (2000.0f64 * 16.0).sqrt();
    assert!((rep.get_qcrb_std() - expected_qcrb).abs() < 1e-12);
    assert!((rep.get_mle_estimate() - true_phi).abs() < 4.0 * expected_qcrb);
    assert!((rep.get_bayesian_mean() - true_phi).abs() < 4.0 * expected_qcrb);
    assert!((rep.get_bayesian_std() - expected_qcrb).abs() < 0.002);
}
