//! Comprehensive test suite for Milestone 10: 1D Many-Body MPS Theory, Transfer Matrix,
//! Condition C1 Injectivity, Parent Hamiltonians, SPT Phase Diagnostics ($H^2(G, U(1))$),
//! and Two-Site Variational DMRG.
//!
//! Validates:
//! - General non-Hermitian complex Hessenberg QR eigensolver accuracy (including complex conjugate
//!   and cyclic permutation matrices)
//! - Transfer matrix eigenvalues, spectral gap, and correlation length $\xi$ for AKLT, GHZ,
//!   1D Cluster, and spin-1 Product states
//! - Condition C1 injectivity ranks $\operatorname{rank}(\Gamma_L)$ for AKLT, GHZ, Cluster, and Product
//! - Exact equivalence $\|h_{\text{parent}}(\text{AKLT}, L=2) - P^{(2)}\|_F < 10^{-11}$
//! - Finite-chain periodic uniqueness & Haldane gap vs. open-chain 4-fold spin-1/2 edge modes
//!   for AKLT, and 2-fold ferromagnetic Ising ground degeneracy for GHZ
//! - Fundamental Theorem of MPS symmetry verification, gauge-invariant 2-cocycle $\chi \in \{+1, -1\}$
//!   (including under arbitrary virtual unitary gauge transformation $A^s \mapsto U A^s U^\dagger$),
//!   AKLT string order $O^z_{\text{string}}(r) = 4/9$ vs. exponentially decaying $\langle S^z_0 S^z_r \rangle = \frac{4}{3}(-1/3)^r$,
//!   and entanglement-spectrum degeneracy for AKLT/Cluster vs. Product
//! - Exact MPO-to-dense equivalence for TFIM, Heisenberg XXZ, and AKLT spin-1 chain
//! - Two-site DMRG exact-ED parity ($< 10^{-8}$) for TFIM ($N=6$) and Heisenberg XXX ($N=6$)
//! - Spin-1 AKLT DMRG ($N=6, 10, d=3$): frustration-free $E_0 < 10^{-9}$, degenerate Schmidt pair,
//!   and entanglement entropy $S \approx \ln 2$
//! - Scaling runs for TFIM ($N=16, \chi=16$) and Heisenberg ($N=12, \chi=16$) with monotonic convergence
//! - All 4 `qlang manybody <inspect|parent|spt|dmrg>` CLI dispatch commands
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::dispatch::dispatch_command;
use q_lang::manybody::dmrg::{run_two_site_dmrg, solve_two_site_dmrg, Mpo};
use q_lang::manybody::mps_theory::{
    aklt_spin2_projector, analyze_spt_phase, build_chain_hamiltonian, complex_eigenvalues,
    TranslationInvariantMps,
};
use q_lang::qit::matrix::Matrix;
use q_lang::simulator::complex::Complex;
use std::f64::consts::FRAC_1_SQRT_2;

/// Helper running a CLI dispatch command from `&str` slices.
///
/// @param tokens Command token slices.
/// @return Dispatch `Result<String, String>`.
fn run_cli(tokens: &[&str]) -> Result<String, String> {
    let args: Vec<String> = tokens.iter().map(|s| (*s).to_string()).collect();
    dispatch_command(&args)
}

#[test]
fn complex_hessenberg_qr_handles_non_hermitian_and_cyclic_matrices() {
    // 1. 4x4 cyclic permutation matrix: eigenvalues are exact 4th roots of unity {1, -1, i, -i}.
    let mut perm = Matrix::zeros(4, 4);
    perm.set(0, 1, Complex::ONE);
    perm.set(1, 2, Complex::ONE);
    perm.set(2, 3, Complex::ONE);
    perm.set(3, 0, Complex::ONE);

    let evals = complex_eigenvalues(&perm).expect("cyclic permutation eigenvalues");
    assert_eq!(evals.len(), 4);
    let expected = [
        Complex::new(1.0, 0.0),
        Complex::new(-1.0, 0.0),
        Complex::new(0.0, 1.0),
        Complex::new(0.0, -1.0),
    ];
    for &target in &expected {
        let min_dist = evals
            .iter()
            .map(|&e| (e - target).norm_sq().sqrt())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_dist < 1e-11,
            "missing eigenvalue {:?} in {:?}",
            target,
            evals
        );
    }

    // 2. Non-normal upper-triangular matrix rotated by a non-trivial similarity transform.
    // Diagonal entries {3 + 2i, -1 + 4i, 0.5 - 0.5i} must be recovered accurately.
    let mut t = Matrix::zeros(3, 3);
    t.set(0, 0, Complex::new(3.0, 2.0));
    t.set(0, 1, Complex::new(1.5, -0.7));
    t.set(0, 2, Complex::new(-0.4, 2.1));
    t.set(1, 1, Complex::new(-1.0, 4.0));
    t.set(1, 2, Complex::new(0.8, 0.9));
    t.set(2, 2, Complex::new(0.5, -0.5));

    // Similarity matrix S = I + 0.3 * N (invertible non-unitary).
    let mut s = Matrix::identity(3);
    s.set(0, 1, Complex::new(0.3, 0.1));
    s.set(1, 2, Complex::new(-0.2, 0.4));
    s.set(2, 0, Complex::new(0.25, -0.15));
    // Invert via explicit small 3x3 check: use unitary Householder instead for exact S^{-1} = S^dag.
    let v = [
        Complex::new(0.6, 0.2),
        Complex::new(-0.5, 0.3),
        Complex::new(0.4, -0.3),
    ];
    let v_norm_sq: f64 = v.iter().map(|z| z.norm_sq()).sum();
    let mut u = Matrix::identity(3);
    for r in 0..3 {
        for c in 0..3 {
            let cur = u.get(r, c);
            u.set(r, c, cur - (v[r] * v[c].conj()).scale(2.0 / v_norm_sq));
        }
    }
    let rotated = u.mul(&t).unwrap().mul(&u.dagger()).unwrap();
    let rot_evals = complex_eigenvalues(&rotated).expect("rotated non-normal eigenvalues");
    for target in [
        Complex::new(3.0, 2.0),
        Complex::new(-1.0, 4.0),
        Complex::new(0.5, -0.5),
    ] {
        let min_dist = rot_evals
            .iter()
            .map(|&e| (e - target).norm_sq().sqrt())
            .fold(f64::INFINITY, f64::min);
        assert!(
            min_dist < 1e-11,
            "missing non-normal eigenvalue {:?} in {:?}",
            target,
            rot_evals
        );
    }
}

#[test]
fn transfer_matrix_and_injectivity_match_exact_aklt_ghz_cluster_product_theory() {
    // 1. AKLT: eigenvalues {1, -1/3, -1/3, -1/3}, xi = 1 / ln(3), injective at L_0 = 2.
    let aklt = TranslationInvariantMps::aklt();
    let tm_aklt = aklt.analyze_transfer_matrix().expect("AKLT transfer matrix");
    let evals = tm_aklt.get_eigenvalues();
    assert_eq!(evals.len(), 4);
    assert!((evals[0].get_re() - 1.0).abs() < 1e-11);
    assert!(evals[0].get_im().abs() < 1e-11);
    for &e in &evals[1..] {
        assert!((e.get_re() + 1.0 / 3.0).abs() < 1e-11, "unexpected eval {:?}", e);
        assert!(e.get_im().abs() < 1e-11);
    }
    assert!(tm_aklt.has_unique_dominant());
    assert!((tm_aklt.get_spectral_gap() - 2.0 / 3.0).abs() < 1e-11);
    let xi_aklt = tm_aklt
        .get_correlation_length()
        .expect("AKLT has finite correlation length");
    let expected_xi = 1.0 / 3.0f64.ln();
    assert!(
        (xi_aklt - expected_xi).abs() < 1e-10,
        "AKLT xi = {}, expected {}",
        xi_aklt,
        expected_xi
    );

    let inj_aklt = aklt.check_injectivity(3).expect("AKLT injectivity");
    assert!(inj_aklt.is_injective());
    assert_eq!(inj_aklt.get_injectivity_length(), Some(2));
    assert_eq!(inj_aklt.get_target_rank(), 4);
    assert_eq!(
        inj_aklt.get_rank_by_block_length(),
        &[(1, 3), (2, 4), (3, 4)]
    );

    // 2. GHZ: eigenvalues {1, 1, 0, 0}, non-unique dominant, correlation_length = None, non-injective.
    let ghz = TranslationInvariantMps::ghz(2);
    let tm_ghz = ghz.analyze_transfer_matrix().expect("GHZ transfer matrix");
    assert!(!tm_ghz.has_unique_dominant());
    assert_eq!(tm_ghz.get_correlation_length(), None);
    assert!((tm_ghz.get_dominant_modulus() - 1.0).abs() < 1e-11);
    assert!((tm_ghz.get_second_modulus() - 1.0).abs() < 1e-11);
    assert!(tm_ghz.get_spectral_gap() < 1e-11);

    let inj_ghz = ghz.check_injectivity(3).expect("GHZ injectivity");
    assert!(!inj_ghz.is_injective());
    assert_eq!(inj_ghz.get_injectivity_length(), None);
    assert_eq!(
        inj_ghz.get_rank_by_block_length(),
        &[(1, 2), (2, 2), (3, 2)]
    );

    // 3. 1D Cluster: eigenvalues {1, 0, 0, 0}, zero correlation length, injective at L_0 = 2.
    let cluster = TranslationInvariantMps::cluster_1d();
    let tm_cluster = cluster
        .analyze_transfer_matrix()
        .expect("Cluster transfer matrix");
    assert!(tm_cluster.has_unique_dominant());
    assert!((tm_cluster.get_spectral_gap() - 1.0).abs() < 1e-11);
    assert_eq!(tm_cluster.get_correlation_length(), Some(0.0));

    let inj_cluster = cluster.check_injectivity(3).expect("Cluster injectivity");
    assert!(inj_cluster.is_injective());
    assert_eq!(inj_cluster.get_injectivity_length(), Some(2));
    assert_eq!(
        inj_cluster.get_rank_by_block_length(),
        &[(1, 2), (2, 4), (3, 4)]
    );

    // 4. Spin-1 Product: D=1, unique dominant 1, xi = 0, injective at L_0 = 1.
    let prod = TranslationInvariantMps::product_spin1();
    let tm_prod = prod.analyze_transfer_matrix().expect("Product transfer matrix");
    assert!(tm_prod.has_unique_dominant());
    assert_eq!(tm_prod.get_correlation_length(), Some(0.0));
    let inj_prod = prod.check_injectivity(2).expect("Product injectivity");
    assert!(inj_prod.is_injective());
    assert_eq!(inj_prod.get_injectivity_length(), Some(1));
}

#[test]
fn aklt_parent_hamiltonian_equals_exact_spin2_projector_and_shows_edge_modes() {
    let aklt = TranslationInvariantMps::aklt();
    let h_parent = aklt
        .build_parent_hamiltonian(2)
        .expect("AKLT parent Hamiltonian L=2");
    let p2 = aklt_spin2_projector();

    let diff = h_parent.sub(&p2).unwrap().frobenius_norm();
    assert!(
        diff < 1e-11,
        "||h_parent(AKLT, L=2) - P^(2)||_F = {:.3e} >= 1e-11",
        diff
    );

    // Finite-chain N=4 diagnostics: periodic uniqueness + Haldane gap vs. open 4-fold edge modes.
    let rep_aklt = aklt
        .analyze_parent_hamiltonian(2, 4)
        .expect("AKLT N=4 parent report");
    assert!(rep_aklt.is_hermitian());
    assert!(rep_aklt.is_projector());
    assert!(rep_aklt.is_frustration_free());
    assert_eq!(rep_aklt.get_local_hilbert_dim(), 9);
    assert_eq!(rep_aklt.get_support_dim(), 4);
    assert_eq!(rep_aklt.get_kernel_projector_rank(), 5);
    assert!(rep_aklt.get_periodic_ground_energy().abs() < 1e-10);
    assert_eq!(rep_aklt.get_periodic_ground_degeneracy(), 1);
    assert!(
        rep_aklt.get_periodic_spectral_gap() > 0.3,
        "expected non-zero Haldane gap on N=4 ring, got {}",
        rep_aklt.get_periodic_spectral_gap()
    );
    assert_eq!(
        rep_aklt.get_open_ground_degeneracy(),
        4,
        "expected exact 4-fold free spin-1/2 edge degeneracy on open AKLT chain"
    );

    // GHZ N=4 parent Hamiltonian: 2-fold ferromagnetic Ising ground space on periodic and open chains.
    let ghz = TranslationInvariantMps::ghz(2);
    let rep_ghz = ghz
        .analyze_parent_hamiltonian(2, 4)
        .expect("GHZ N=4 parent report");
    assert!(rep_ghz.is_hermitian());
    assert!(rep_ghz.is_projector());
    assert!(rep_ghz.is_frustration_free());
    assert_eq!(rep_ghz.get_periodic_ground_degeneracy(), 2);
    assert_eq!(rep_ghz.get_open_ground_degeneracy(), 2);

    // 1D Cluster N=4, L=3 parent Hamiltonian: unique periodic ground state vs. 4-fold open edge modes.
    let cluster = TranslationInvariantMps::cluster_1d();
    let rep_cluster = cluster
        .analyze_parent_hamiltonian(3, 4)
        .expect("Cluster N=4 L=3 parent report");
    assert!(rep_cluster.is_hermitian());
    assert!(rep_cluster.is_projector());
    assert!(rep_cluster.is_frustration_free());
    assert_eq!(rep_cluster.get_periodic_ground_degeneracy(), 1);
    assert!(rep_cluster.get_periodic_spectral_gap() > 0.5);
    assert_eq!(rep_cluster.get_open_ground_degeneracy(), 4);
}

#[test]
fn spt_phase_diagnostics_classify_aklt_cluster_vs_product_and_verify_string_order() {
    // 1. AKLT: nontrivial H^2(Z2 x Z2, U(1)) class 1 (chi = -1), exact string order 4/9, degenerate Schmidt pair.
    let aklt = TranslationInvariantMps::aklt();
    let spt_aklt = analyze_spt_phase(&aklt, 6).expect("AKLT SPT analysis");
    assert!(spt_aklt.is_symmetry_verified());
    assert!(spt_aklt.get_max_gauge_residual() < 1e-10);
    assert!((spt_aklt.get_cocycle_invariant() + 1.0).abs() < 1e-10);
    assert_eq!(spt_aklt.get_cohomology_class(), 1);
    assert!(spt_aklt.is_nontrivial_spt());
    assert!(spt_aklt.is_entanglement_spectrum_degenerate());
    assert!((spt_aklt.get_entanglement_entropy() - 2.0f64.ln()).abs() < 1e-10);
    let spec = spt_aklt.get_entanglement_spectrum();
    assert_eq!(spec.len(), 2);
    assert!((spec[0] - FRAC_1_SQRT_2).abs() < 1e-10);
    assert!((spec[1] - FRAC_1_SQRT_2).abs() < 1e-10);

    // Exact analytical check: <S^z_0 S^z_r> = (4/3) (-1/3)^r, O^z_string(r) = 4/9 for all r >= 1.
    for &(r, val) in spt_aklt.get_local_correlator() {
        let exact_local = (4.0 / 3.0) * (-1.0f64 / 3.0).powi(r as i32);
        assert!(
            (val - exact_local).abs() < 1e-11,
            "AKLT local correlator at r={}: got {}, expected {}",
            r,
            val,
            exact_local
        );
    }
    for &(r, val) in spt_aklt.get_string_order() {
        assert!(
            (val - 4.0 / 9.0).abs() < 1e-11,
            "AKLT string order at r={}: got {}, expected 4/9",
            r,
            val
        );
    }

    // 2. Gauge-invariance check: apply an arbitrary SU(2) virtual gauge transform A^s -> U A^s U^dag.
    let mut u_gauge = Matrix::zeros(2, 2);
    let theta = 0.73f64;
    u_gauge.set(0, 0, Complex::new(theta.cos(), 0.0));
    u_gauge.set(0, 1, Complex::new(0.0, theta.sin()));
    u_gauge.set(1, 0, Complex::new(0.0, theta.sin()));
    u_gauge.set(1, 1, Complex::new(theta.cos(), 0.0));
    let u_dag = u_gauge.dagger();
    let gauged_tensors: Vec<Matrix> = aklt
        .get_tensors()
        .iter()
        .map(|a| u_gauge.mul(a).unwrap().mul(&u_dag).unwrap())
        .collect();
    let aklt_gauged = TranslationInvariantMps::from_tensors("aklt_gauged", gauged_tensors)
        .expect("gauged AKLT");
    let spt_gauged = analyze_spt_phase(&aklt_gauged, 3).expect("gauged AKLT SPT");
    assert!(spt_gauged.is_symmetry_verified());
    assert!((spt_gauged.get_cocycle_invariant() + 1.0).abs() < 1e-10);
    assert_eq!(spt_gauged.get_cohomology_class(), 1);

    // 3. Spin-1 product paramagnet: trivial class 0 (chi = +1), zero string order, non-degenerate spectrum.
    let prod = TranslationInvariantMps::product_spin1();
    let spt_prod = analyze_spt_phase(&prod, 6).expect("Product SPT analysis");
    assert!(spt_prod.is_symmetry_verified());
    assert!((spt_prod.get_cocycle_invariant() - 1.0).abs() < 1e-10);
    assert_eq!(spt_prod.get_cohomology_class(), 0);
    assert!(!spt_prod.is_nontrivial_spt());
    assert!(!spt_prod.is_entanglement_spectrum_degenerate());
    assert!(spt_prod.get_entanglement_entropy().abs() < 1e-12);
    for &(_, val) in spt_prod.get_string_order() {
        assert!(val.abs() < 1e-12);
    }

    // 4. 1D Cluster state: nontrivial Z2 x Z2 SPT class 1 (chi = -1), string order = 1, degenerate Schmidt pair.
    let cluster = TranslationInvariantMps::cluster_1d();
    let spt_cluster = analyze_spt_phase(&cluster, 4).expect("Cluster SPT analysis");
    assert!(spt_cluster.is_symmetry_verified());
    assert!((spt_cluster.get_cocycle_invariant() + 1.0).abs() < 1e-10);
    assert_eq!(spt_cluster.get_cohomology_class(), 1);
    assert!(spt_cluster.is_nontrivial_spt());
    assert!(spt_cluster.is_entanglement_spectrum_degenerate());
    for &(_, val) in spt_cluster.get_string_order() {
        assert!((val - 1.0).abs() < 1e-10);
    }
}

#[test]
fn mpo_dense_expansions_match_exact_chain_hamiltonians() {
    // 1. AKLT N=4 spin-1 MPO (81x81) vs exact build_chain_hamiltonian(P^(2), d=3, L=2, N=4, open).
    let aklt_mpo = Mpo::aklt_chain(4).expect("AKLT N=4 MPO");
    let aklt_dense = aklt_mpo.to_dense_matrix().expect("AKLT dense 81x81");
    let aklt_ref = build_chain_hamiltonian(&aklt_spin2_projector(), 3, 2, 4, false)
        .expect("AKLT reference chain");
    let err_aklt = aklt_dense.sub(&aklt_ref).unwrap().frobenius_norm();
    assert!(
        err_aklt < 1e-12,
        "AKLT MPO dense mismatch: {:.3e}",
        err_aklt
    );

    // 2. TFIM N=6 (64x64) Hermitian verification.
    let tfim_mpo = Mpo::transverse_field_ising(6, 1.0, 1.0).expect("TFIM N=6 MPO");
    assert_eq!(tfim_mpo.get_max_bond_dim(), 3);
    let tfim_dense = tfim_mpo.to_dense_matrix().expect("TFIM dense 64x64");
    assert!(tfim_dense.is_hermitian(1e-12));

    // 3. Heisenberg XXX N=6 (64x64) Hermitian verification.
    let heis_mpo = Mpo::heisenberg_xxz(6, 1.0, 1.0).expect("Heisenberg N=6 MPO");
    assert_eq!(heis_mpo.get_max_bond_dim(), 5);
    let heis_dense = heis_mpo.to_dense_matrix().expect("Heisenberg dense 64x64");
    assert!(heis_dense.is_hermitian(1e-12));
}

#[test]
fn two_site_dmrg_matches_exact_diagonalization_for_tfim_and_heisenberg() {
    // 1. Critical TFIM (N=6, J=1.0, h=1.0).
    let tfim = Mpo::transverse_field_ising(6, 1.0, 1.0).expect("TFIM N=6");
    let tfim_ed = tfim.to_dense_matrix().unwrap().hermitian_eigen().unwrap();
    let e0_tfim_ed = *tfim_ed.get_eigenvalues().last().unwrap();

    let (mps_tfim, rep_tfim) =
        solve_two_site_dmrg(&tfim, 16, 6, 1e-12, 42).expect("TFIM DMRG");
    assert!((mps_tfim.norm_squared() - 1.0).abs() < 1e-10);
    assert!(
        (rep_tfim.get_ground_energy() - e0_tfim_ed).abs() < 1e-8,
        "TFIM N=6 DMRG E0={:.12} vs ED={:.12}",
        rep_tfim.get_ground_energy(),
        e0_tfim_ed
    );
    // Verify statevector overlap fidelity with exact ED ground state.
    let psi_dmrg = mps_tfim.to_statevector().unwrap();
    let psi_ed = tfim_ed.get_eigenvector_column(tfim_ed.get_eigenvalues().len() - 1);
    let overlap_sq = psi_dmrg
        .iter()
        .zip(psi_ed.iter())
        .fold(Complex::ZERO, |acc, (&a, &b)| acc + a.conj() * b)
        .norm_sq();
    assert!(
        (overlap_sq - 1.0).abs() < 1e-8,
        "TFIM ground-state fidelity {:.12} < 1 - 1e-8",
        overlap_sq
    );

    // 2. Antiferromagnetic Heisenberg XXX (N=6, Jxy=1.0, Jz=1.0).
    let heis = Mpo::heisenberg_xxz(6, 1.0, 1.0).expect("Heisenberg N=6");
    let heis_ed = heis.to_dense_matrix().unwrap().hermitian_eigen().unwrap();
    let e0_heis_ed = *heis_ed.get_eigenvalues().last().unwrap();

    let (mps_heis, rep_heis) =
        solve_two_site_dmrg(&heis, 16, 6, 1e-12, 7).expect("Heisenberg DMRG");
    assert!((mps_heis.norm_squared() - 1.0).abs() < 1e-10);
    assert!(
        (rep_heis.get_ground_energy() - e0_heis_ed).abs() < 1e-8,
        "Heisenberg N=6 DMRG E0={:.12} vs ED={:.12}",
        rep_heis.get_ground_energy(),
        e0_heis_ed
    );
}

#[test]
fn two_site_dmrg_recovers_frustration_free_aklt_ground_state_and_degenerate_schmidt_spectrum() {
    for &n_sites in &[6usize, 10usize] {
        let aklt = Mpo::aklt_chain(n_sites).expect("AKLT MPO");
        let rep = run_two_site_dmrg(&aklt, 8, 6, 1e-12, 42).expect("AKLT DMRG");

        assert_eq!(rep.get_local_dim(), 3);
        assert!(
            rep.get_ground_energy().abs() < 1e-9,
            "AKLT N={} expected E0=0, got {:.12e}",
            n_sites,
            rep.get_ground_energy()
        );
        assert!(
            rep.is_entanglement_spectrum_degenerate(),
            "AKLT N={} mid-cut Schmidt spectrum {:?} must be degenerate",
            n_sites,
            rep.get_mid_cut_schmidt_values()
        );
        let schmidt = rep.get_mid_cut_schmidt_values();
        assert!(
            schmidt.len() >= 2,
            "AKLT N={} expected at least 2 Schmidt values, got {:?}",
            n_sites,
            schmidt
        );
        assert!(
            rep.get_max_entanglement_entropy() >= 2.0f64.ln() - 0.05,
            "AKLT N={} expected entropy >= ln(2) - 0.05, got {:.6} (schmidt={:?})",
            n_sites,
            rep.get_max_entanglement_entropy(),
            schmidt
        );
    }

    // With bond dimension cap chi = 2 (exact AKLT MPS manifold), verify exact Schmidt pair (1/sqrt(2), 1/sqrt(2)) and S ~ ln(2).
    let aklt10 = Mpo::aklt_chain(10).expect("AKLT N=10 MPO");
    let rep10_b2 = run_two_site_dmrg(&aklt10, 2, 6, 1e-12, 42).expect("AKLT N=10 chi=2 DMRG");
    assert!(
        rep10_b2.get_ground_energy().abs() < 1e-9,
        "AKLT N=10 chi=2 expected E0=0, got {:.12e}",
        rep10_b2.get_ground_energy()
    );
    let s2 = rep10_b2.get_mid_cut_schmidt_values();
    assert_eq!(s2.len(), 2);
    assert!(
        (s2[0] - FRAC_1_SQRT_2).abs() < 0.02 && (s2[1] - FRAC_1_SQRT_2).abs() < 0.02,
        "AKLT N=10 chi=2 Schmidt pair {:?} not near (1/sqrt(2), 1/sqrt(2))",
        s2
    );
    assert!(
        (rep10_b2.get_max_entanglement_entropy() - 2.0f64.ln()).abs() < 0.02,
        "AKLT N=10 chi=2 entropy {:.6} not near ln(2)",
        rep10_b2.get_max_entanglement_entropy()
    );
    assert!(rep10_b2.is_entanglement_spectrum_degenerate());
}

#[test]
fn two_site_dmrg_scales_cleanly_to_tfim_16_and_heisenberg_12_with_monotonic_sweeps() {
    // 1. TFIM N=16, chi=16.
    let tfim16 = Mpo::transverse_field_ising(16, 1.0, 1.0).expect("TFIM N=16");
    let rep16 = run_two_site_dmrg(&tfim16, 16, 5, 1e-12, 42).expect("TFIM N=16 DMRG");
    let sweeps = rep16.get_sweep_energies();
    assert_eq!(sweeps.len(), 5);
    for w in sweeps.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-8,
            "TFIM N=16 sweep energies not monotonically non-increasing: {:?}",
            sweeps
        );
    }
    // Critical TFIM open chain N=16 energy per site is ~ -1.258 (exact thermodynamic limit -4/pi ~ -1.2732).
    assert!(
        rep16.get_energy_per_site() < -1.20 && rep16.get_energy_per_site() > -1.30,
        "TFIM N=16 energy/site out of expected range: {}",
        rep16.get_energy_per_site()
    );

    // 2. Heisenberg XXX N=12, chi=16.
    let heis12 = Mpo::heisenberg_xxz(12, 1.0, 1.0).expect("Heisenberg N=12");
    let rep12 = run_two_site_dmrg(&heis12, 16, 5, 1e-12, 99).expect("Heisenberg N=12 DMRG");
    let h_sweeps = rep12.get_sweep_energies();
    assert_eq!(h_sweeps.len(), 5);
    for w in h_sweeps.windows(2) {
        assert!(
            w[1] <= w[0] + 1e-8,
            "Heisenberg N=12 sweep energies not monotonically non-increasing: {:?}",
            h_sweeps
        );
    }
    // Bethe ansatz thermodynamic limit is 1/4 - ln(2) ~ -0.4431; open N=12 is ~ -0.4285.
    assert!(
        rep12.get_energy_per_site() < -0.41 && rep12.get_energy_per_site() > -0.46,
        "Heisenberg N=12 energy/site out of expected range: {}",
        rep12.get_energy_per_site()
    );
}

#[test]
fn cli_dispatch_manybody_subcommands_emit_valid_json() {
    // 1. qlang manybody inspect --model aklt --max-block 3
    let inspect_out = run_cli(&["manybody", "inspect", "--model", "aklt", "--max-block", "3"])
        .expect("manybody inspect aklt");
    assert!(inspect_out.contains("\"model\":\"aklt\""));
    assert!(inspect_out.contains("\"hasUniqueDominant\":true"));
    assert!(inspect_out.contains("\"isInjective\":true"));
    assert!(inspect_out.contains("\"injectivityLength\":2"));

    // 2. qlang manybody parent --model aklt --block 2 --sites 4
    let parent_out = run_cli(&[
        "manybody", "parent", "--model", "aklt", "--block", "2", "--sites", "4",
    ])
    .expect("manybody parent aklt");
    assert!(parent_out.contains("\"isHermitian\":true"));
    assert!(parent_out.contains("\"isProjector\":true"));
    assert!(parent_out.contains("\"isFrustrationFree\":true"));
    assert!(parent_out.contains("\"periodicGroundDegeneracy\":1"));
    assert!(parent_out.contains("\"openGroundDegeneracy\":4"));

    // 3. qlang manybody spt --model aklt --max-r 6  vs  product
    let spt_aklt = run_cli(&["manybody", "spt", "--model", "aklt", "--max-r", "6"])
        .expect("manybody spt aklt");
    assert!(spt_aklt.contains("\"symmetryVerified\":true"));
    assert!(spt_aklt.contains("\"cohomologyClass\":1"));
    assert!(spt_aklt.contains("\"isNontrivialSpt\":true"));
    assert!(spt_aklt.contains("\"isEntanglementSpectrumDegenerate\":true"));

    let spt_prod = run_cli(&["manybody", "spt", "--model", "product", "--max-r", "4"])
        .expect("manybody spt product");
    assert!(spt_prod.contains("\"cohomologyClass\":0"));
    assert!(spt_prod.contains("\"isNontrivialSpt\":false"));

    // 4. qlang manybody dmrg --model aklt --sites 6 --max-bond 8 --sweeps 5 --seed 42
    let dmrg_out = run_cli(&[
        "manybody",
        "dmrg",
        "--model",
        "aklt",
        "--sites",
        "6",
        "--max-bond",
        "8",
        "--sweeps",
        "5",
        "--seed",
        "42",
    ])
    .expect("manybody dmrg aklt");
    assert!(dmrg_out.contains("\"model\":\"aklt\""));
    assert!(dmrg_out.contains("\"localDim\":3"));
    assert!(dmrg_out.contains("\"isEntanglementSpectrumDegenerate\":true"));
}
