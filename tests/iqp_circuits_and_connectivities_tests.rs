//! Integration, differential oracle, and barren-plateau tests for IQP circuits,
//! graph/hypergraph connectivity families, and initialization schemes (`I1`–`I3`).
//!
//! Verifies exact parity with the `iqp-mmd-barren-plateau` specification:
//! - SMART Four (`product_state`, `lattice_2d`, `erdos_renyi`, `complete_graph`) and
//!   legacy hypergraph invariants (`bounded_degree`, `dense`, `community`, `symmetric`).
//! - Two-implementation differential oracle proving elementary-gate `Statevector`
//!   IQP simulation matches `iqp_expectation_exact` to $< 10^{-10}$ and `iqp_expectation_mc`.
//! - Initialization schemes `I1` (Uniform), `I2` (Small-Angle), `I3` (Data-Dependent).
//! - Locked Gaussian MMD² ($\tau = \tanh(1/(4\sigma^2))$) and large-$n$ ($n = 25$)
//!   gradient variance diagnostics without exponential statevector allocation.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends q_lang

use q_lang::iqp::circuit::{
    build_iqp_circuit, estimate_mmd_gradient_variance, gaussian_mmd_squared_mc,
    iqp_expectation_exact, iqp_expectation_mc, locked_gaussian_params,
};
use q_lang::iqp::hypergraph::Hypergraph;
use q_lang::iqp::init::InitScheme;
use q_lang::ir::graph::Graph;
use q_lang::simulator::sampler::DEFAULT_SEED;
use q_lang::simulator::statevector::Statevector;
use q_lang::{compile_and_run, compile_and_verify, compile_source, CompileError};
use std::f64::consts::PI;

/// Numerical tolerance for exact quantum expectation and identity assertions.
const EPS: f64 = 1e-10;

/// Computes exact Pauli-Z expectation $\langle \psi | Z_a | \psi \rangle$ directly from a `Statevector`.
///
/// @param state Simulated pure `Statevector`.
/// @param z_word Qubit indices where $a_i = 1$.
/// @return Exact expectation value in $[-1, 1]$.
fn statevector_z_expectation(state: &Statevector, z_word: &[usize]) -> f64 {
    let mut mask = 0usize;
    for &q in z_word {
        mask ^= 1usize << q;
    }
    let mut acc = 0.0;
    for (basis_idx, amp) in state.get_amplitudes().iter().enumerate() {
        let parity = (basis_idx & mask).count_ones() & 1;
        let sign = if parity == 0 { 1.0 } else { -1.0 };
        acc += sign * amp.norm_sq();
    }
    acc
}

/// Verifies SMART Four and legacy hypergraph structural invariants and fail-fast boundary checks.
#[test]
fn test_smart_four_and_legacy_hypergraph_invariants() {
    // SMART 1: Product state G = I_n
    let prod = Hypergraph::product_state(5).expect("product_state(5)");
    assert_eq!(prod.get_num_qubits(), 5);
    assert_eq!(prod.get_num_generators(), 5);
    assert_eq!(prod.max_generator_weight(), 1);
    assert!(Hypergraph::product_state(0).is_err());

    // SMART 2: Strict square-only 2D ZZ lattice (m = 2 * L * (L - 1))
    assert!(Graph::lattice_2d(6).is_err()); // non-square rejected
    assert!(Graph::lattice_2d(1).is_err()); // L < 2 rejected
    let lat9 = Hypergraph::lattice_2d(9).expect("3x3 lattice");
    assert_eq!(lat9.get_num_qubits(), 9);
    assert_eq!(lat9.get_num_generators(), 12);
    assert!(lat9.get_generators().iter().all(|row| row.len() == 2));

    // SMART 3: Calibrated sparse Erdos-Renyi p = min(1, c / n)
    let er1 = Hypergraph::erdos_renyi(25, 2.0, 42).expect("er(25, 2.0)");
    let er2 = Hypergraph::erdos_renyi(25, 2.0, 42).expect("deterministic seed");
    assert_eq!(er1, er2);
    assert!(er1.get_generators().iter().all(|row| row.len() == 2));
    assert!(Graph::erdos_renyi(1, 2.0, 42).is_err());
    assert!(Graph::erdos_renyi(5, -1.0, 42).is_err());

    // SMART 4: Complete graph m = n(n-1)/2
    let comp = Hypergraph::complete_graph(6).expect("K_6");
    assert_eq!(comp.get_num_generators(), 15);
    assert!((comp.average_qubit_degree() - 5.0).abs() < EPS);

    // Legacy families: bounded_degree, dense, community, symmetric
    let bd = Hypergraph::bounded_degree(8, 10, 3, 4, 7).expect("bounded_degree");
    assert!(bd.max_generator_weight() <= 3);

    let dense = Hypergraph::dense(8, 12, 4.0, 7).expect("dense");
    assert_eq!(dense.get_num_generators(), 12);

    let comm = Hypergraph::community(8, 10, 2, 0.7, 0.1, 7).expect("community");
    assert_eq!(comm.get_num_generators(), 10);

    let sym_even = Hypergraph::symmetric(8, 10, "even", 7).expect("symmetric even");
    assert!(sym_even.get_generators().iter().all(|r| r.len() % 2 == 0));
    let sym_odd = Hypergraph::symmetric(8, 10, "odd", 7).expect("symmetric odd");
    assert!(sym_odd.get_generators().iter().all(|r| r.len() % 2 == 1));
    assert!(Hypergraph::symmetric(8, 10, "bogus", 7).is_err());
}

/// Two-implementation differential oracle: verifies pure elementary-gate `Statevector` IQP
/// simulation matches `iqp_expectation_exact` to $< 10^{-10}$ and agrees with the den Nest
/// Monte Carlo estimator across product, 2D lattice, complete, and weight-3 hypergraph families.
#[test]
fn test_differential_oracle_iqp_statevector_vs_den_nest_exact_and_mc() {
    let families = vec![
        Hypergraph::product_state(4).expect("product"),
        Hypergraph::lattice_2d(4).expect("2x2 lattice"),
        Hypergraph::complete_graph(4).expect("K_4"),
        Hypergraph::from_generators(4, &[vec![0, 1, 2], vec![1, 2, 3], vec![0, 3]], "weight3")
            .expect("weight3"),
    ];
    let z_words: &[&[usize]] = &[&[0], &[1, 2], &[0, 1, 3], &[0, 1, 2, 3]];

    for (idx, hg) in families.iter().enumerate() {
        let theta = InitScheme::uniform(-PI, PI, 100 + idx as u64)
            .expect("uniform")
            .sample_theta(hg)
            .expect("theta");
        let circuit = build_iqp_circuit("iqp_oracle", hg, &theta).expect("build circuit");
        let sv = Statevector::simulate(&circuit).expect("simulate");

        for &z_word in z_words {
            let sv_exp = statevector_z_expectation(&sv, z_word);
            let exact_exp = iqp_expectation_exact(hg, &theta, z_word).expect("exact");
            assert!(
                (sv_exp - exact_exp).abs() < EPS,
                "Family '{}' z_word {:?}: Statevector ({}) != den Nest exact ({})",
                hg.get_family_name(),
                z_word,
                sv_exp,
                exact_exp
            );

            let mc = iqp_expectation_mc(hg, &theta, z_word, 4096, 999 + idx as u64).expect("mc");
            let tol = (4.5 * mc.get_std_error()).max(0.05);
            assert!(
                (mc.get_value() - exact_exp).abs() <= tol,
                "Family '{}' z_word {:?}: MC ({} +/- {}) outside tolerance of exact ({})",
                hg.get_family_name(),
                z_word,
                mc.get_value(),
                mc.get_std_error(),
                exact_exp
            );
        }
    }
}

/// Verifies `I1`/`I2`/`I3` initialization semantics and first-class `.ql` IQP syntax,
/// including pure elementary OpenQASM 3.0 export and noisy open-system IQP composition.
#[test]
fn test_initialization_schemes_i1_i2_i3_and_ql_surface_syntax() {
    // Exact analytical check for I3 Data-Dependent: theta_j = scale * <Z_{g_j}>_data
    let hg = Hypergraph::from_generators(2, &[vec![0], vec![0, 1]], "pair").expect("hg");
    // Data: [0,0], [0,1], [0,1] -> <Z_0> = +1.0, <Z_0 Z_1> = (1 - 1 - 1)/3 = -1/3
    let data = vec![vec![0, 0], vec![0, 1], vec![0, 1]];
    let i3 = InitScheme::data_dependent(data, 0.3).expect("i3");
    let theta_i3 = i3.sample_theta(&hg).expect("sample i3");
    assert!((theta_i3[0] - 0.3).abs() < EPS);
    assert!((theta_i3[1] - (-0.1)).abs() < EPS);

    // Zero init yields exact |0...0> with probability 1.0 in `.ql`!
    let zero_iqp_ql = r#"
        let lat: Graph = Graph.lattice2d(4);
        let init: Init = Init.zeros();
        let m: Measurement = lat.iqp(init: init);
    "#;
    let (compiled_zero, rep_zero) =
        compile_and_run("zero_iqp", zero_iqp_ql, 256, DEFAULT_SEED).expect("zero iqp");
    assert_eq!(rep_zero.get_outcomes()[0].get_most_likely_state(), 0);
    assert!((rep_zero.get_outcomes()[0].get_most_likely_probability() - 1.0).abs() < EPS);
    // Optimizer cancels H*H on every qubit when theta = 0!
    assert_eq!(compiled_zero.get_optimization_report().get_gates_after(), 0);

    // Full `.ql` IQP program with all connectivities, initializations, den Nest compile-time
    // expectation, elementary OpenQASM 3.0, and noisy IQP density-matrix simulation.
    let full_ql = r#"
        let lat: Graph = Graph.lattice2d(4);
        let er: Graph = Graph.erdosRenyi(4, avgDegree: 2.0, seed: 42);
        let prod: Graph = Graph.productState(3);
        let hg: Hypergraph = Hypergraph.fromGenerators(4, [[0, 1, 2], [1, 3]]);

        let i1: Init = Init.uniform(low: -pi, high: pi, seed: 11);
        let i2: Init = Init.smallAngle(std: 0.1, seed: 22);
        let i3: Init = Init.dataDependent(samples: [[0, 0, 0, 0], [0, 1, 1, 0]], scale: 0.2);

        let exp_val: Float = hg.expectation(init: i2, zWord: [0, 3], samples: 1024, seed: 5);
        let er_exp: Float = er.toHypergraph().expectation(init: i3, zWord: [0, 1], samples: 1024, seed: 6);
        let ok_dims: Bool = lat.numEdges() == 4 && prod.numVertices() == 3 && hg.numGenerators() == 2 && er_exp >= -1.0;

        let m_lat: Measurement = lat.iqp(init: i1);
        let reg: QRegister = hg.toIqpState(init: i2);
        if (ok_dims && exp_val > 0.0) {
            reg.applyChannelAll(Channel.depolarizing(0.05));
        }
        let m_noisy: Measurement = reg.measureAll();
    "#;

    let (compiled, fidelity) =
        compile_and_verify("full_iqp_ql", full_ql).expect("full IQP .ql should verify");
    assert!((fidelity - 1.0).abs() < 1e-7);
    assert!(compiled.get_openqasm3().starts_with("OPENQASM 3.0;"));
    assert!(compiled.get_openqasm3().contains("rz("));

    let (_, rep) = compile_and_run("full_iqp_ql", full_ql, 256, DEFAULT_SEED).expect("runs");
    assert!(rep.is_noisy());
    assert!((rep.get_norm_squared() - 1.0).abs() < 1e-7);

    // Non-square lattice2d rejected cleanly at lowering.
    assert!(matches!(
        compile_source("bad_lat", "let g: Graph = Graph.lattice2d(6);"),
        Err(CompileError::Lower(_))
    ));
}

/// Verifies locked Gaussian MMD² Walsh constant identity, zero loss at $\theta = 0$,
/// and large-$n$ ($n = 25$) barren-plateau gradient variance diagnostics in $O(B \cdot m \cdot n)$.
#[test]
fn test_locked_gaussian_mmd_and_barren_plateau_gradient_variance() {
    // Verify locked tau <-> p_sigma dictionary from Locked MMD² Derivation.md
    let sigma = 1.5;
    let (tau, p_sigma) = locked_gaussian_params(sigma).expect("locked params");
    let expected_tau = (1.0 / (4.0 * sigma * sigma)).tanh();
    let expected_p = (1.0 - (-1.0 / (2.0 * sigma * sigma)).exp()) / 2.0;
    assert!((tau - expected_tau).abs() < EPS);
    assert!((p_sigma - expected_p).abs() < EPS);
    assert!(locked_gaussian_params(0.0).is_err());
    assert!(locked_gaussian_params(-1.0).is_err());

    // Zero parameters match delta target |0...0> with exact MMD² = 0.0 even at n = 25 qubits!
    let lat25 = Hypergraph::lattice_2d(25).expect("5x5 lattice (40 edges)");
    assert_eq!(lat25.get_num_generators(), 40);
    let zeros = InitScheme::Zeros.sample_theta(&lat25).expect("zeros");
    let mmd_zero =
        gaussian_mmd_squared_mc(&lat25, &zeros, &[], 1.0, 64, 64, 42).expect("mmd zero");
    assert!(mmd_zero.get_mmd_squared().abs() < EPS);

    // Non-zero uniform initialization on 25-qubit 2D lattice produces positive MMD² & gradient variance
    let uniform_init = InitScheme::uniform_pi(42);
    let gv_lat25 = estimate_mmd_gradient_variance(
        &lat25,
        &uniform_init,
        &[],
        1.5,
        0,
        24,
        48,
        64,
        42,
    )
    .expect("25-qubit gradient variance");
    assert_eq!(gv_lat25.get_num_qubits(), 25);
    assert_eq!(gv_lat25.get_num_generators(), 40);
    assert!(gv_lat25.get_gradient_variance() > 0.0);
    assert!(gv_lat25.get_mean_mmd_squared() > 0.0);
    assert!(gv_lat25.get_active_observable_fraction() > 0.0);

    // Complete graph K_10 under uniform vs small-angle initialization
    let comp10 = Hypergraph::complete_graph(10).expect("K_10");
    let small_init = InitScheme::small_angle(0.1, 42).expect("small_angle");
    let gv_small = estimate_mmd_gradient_variance(
        &comp10,
        &small_init,
        &[],
        1.5,
        0,
        24,
        48,
        64,
        42,
    )
    .expect("K_10 small_angle grad var");
    assert!(gv_small.get_gradient_variance().is_finite());
    assert!(gv_small.get_gradient_variance() >= 0.0);
}
