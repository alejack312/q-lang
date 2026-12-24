//! IQP circuit synthesis, den Nest classical expectation estimator, locked Gaussian MMD²,
//! and barren-plateau gradient variance diagnostics.
//!
//! Implements the exact locked conventions from `IQP Circuits.md`, `IQP Expectation.md`,
//! and `Locked MMD² Derivation.md`:
//! - IQP state: $|\psi(\theta)\rangle = H^{\otimes n}\exp(i \sum_{j=1}^m \theta_j Z^{g_j}) H^{\otimes n}|0\rangle^{\otimes n}$
//! - Pure elementary gate synthesis: `H` + CNOT parity ladders + `Rz(-2\theta_j)` + `H`
//! - den Nest classical estimator: $\langle Z_a \rangle_{q_\theta} = \mathbb{E}_{z \sim U}[\cos\Phi(\theta, z, a; G)]$
//!   with $\Phi(\theta, z, a; G) = 2 \sum_j \theta_j (a \cdot g_j \bmod 2)(-1)^{z \cdot g_j}$
//! - Locked Gaussian kernel Walsh decay: $\tau = \tanh(1 / (4\sigma^2))$, $p_\sigma = \tau / (1 + \tau)$
//! - Analytic per-parameter gradient $\partial_{\theta_i}\mathrm{MMD}^2_\sigma$ and gradient variance $\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]$
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, iqp::hypergraph, iqp::init, simulator::sampler

use crate::iqp::hypergraph::Hypergraph;
use crate::iqp::init::{empirical_z_expectation, InitScheme};
use crate::ir::circuit::{Circuit, Gate, QubitId, Readout, ReadoutKind};
use crate::simulator::sampler::Sampler;

/// Maximum qubit count permitted for brute-force exact $2^n$ IQP expectation enumeration.
pub const MAX_EXACT_IQP_QUBITS: usize = 20;

/// Monte Carlo estimate of a Pauli-Z observable $\langle Z_a \rangle_{q_\theta}$ with standard error.
#[derive(Debug, Clone)]
pub struct ExpectationEstimate {
    value: f64,
    std_error: f64,
    num_z_samples: usize,
    active_generators: usize,
}

impl ExpectationEstimate {
    /// Returns the estimated expectation $\widehat{\langle Z_a \rangle}_{q_\theta} \in [-1, 1]$.
    ///
    /// @return Expectation scalar.
    pub fn get_value(&self) -> f64 {
        self.value
    }

    /// Returns the Monte Carlo standard error $\hat{\sigma} / \sqrt{B}$.
    ///
    /// @return Non-negative standard error.
    pub fn get_std_error(&self) -> f64 {
        self.std_error
    }

    /// Returns the number of uniform bitstring samples $B$ used.
    ///
    /// @return Sample count $B$.
    pub fn get_num_z_samples(&self) -> usize {
        self.num_z_samples
    }

    /// Returns $|S_a(G)| = |\{j : a \cdot g_j \equiv 1 \pmod 2\}|$, the count of active generators.
    ///
    /// @return Active generator count.
    pub fn get_active_generators(&self) -> usize {
        self.active_generators
    }
}

/// Locked Gaussian MMD² loss estimate $\widehat{\mathrm{MMD}}^2_\sigma(p, q_\theta; G)$.
#[derive(Debug, Clone)]
pub struct MmdEstimate {
    mmd_squared: f64,
    sigma: f64,
    tau: f64,
    p_sigma: f64,
    num_a_samples: usize,
    num_z_samples: usize,
}

impl MmdEstimate {
    /// Returns the estimated squared MMD loss $\widehat{\mathrm{MMD}}^2_\sigma \ge 0$.
    ///
    /// @return Squared MMD value.
    pub fn get_mmd_squared(&self) -> f64 {
        self.mmd_squared
    }

    /// Returns the Gaussian bandwidth $\sigma$.
    ///
    /// @return Bandwidth $\sigma > 0$.
    pub fn get_sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns the locked Walsh decay constant $\tau = \tanh(1 / (4\sigma^2))$.
    ///
    /// @return Walsh constant $\tau \in (0, 1)$.
    pub fn get_tau(&self) -> f64 {
        self.tau
    }

    /// Returns the Z-word Bernoulli bit probability $p_\sigma = \tau / (1 + \tau)$.
    ///
    /// @return Bit probability $p_\sigma \in (0, 0.5)$.
    pub fn get_p_sigma(&self) -> f64 {
        self.p_sigma
    }

    /// Returns the number of sampled Z-word observables $a \sim P_k$.
    ///
    /// @return Observable sample count.
    pub fn get_num_a_samples(&self) -> usize {
        self.num_a_samples
    }

    /// Returns the number of uniform bitstrings $z$ used per observable.
    ///
    /// @return $z$-sample count.
    pub fn get_num_z_samples(&self) -> usize {
        self.num_z_samples
    }
}

/// Barren-plateau gradient variance diagnostic across random parameter initializations.
#[derive(Debug, Clone)]
pub struct GradientVarianceReport {
    family: String,
    init_scheme: String,
    num_qubits: usize,
    num_generators: usize,
    param_index: usize,
    sigma: f64,
    tau: f64,
    num_trials: usize,
    mean_gradient: f64,
    gradient_variance: f64,
    gradient_std: f64,
    mean_mmd_squared: f64,
    active_observable_fraction: f64,
}

impl GradientVarianceReport {
    /// Returns the connectivity family name.
    ///
    /// @return Family name slice.
    pub fn get_family(&self) -> &str {
        &self.family
    }

    /// Returns the initialization scheme name.
    ///
    /// @return Initialization scheme slice.
    pub fn get_init_scheme(&self) -> &str {
        &self.init_scheme
    }

    /// Returns the qubit count $n$.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the generator count $m$.
    ///
    /// @return Generator count.
    pub fn get_num_generators(&self) -> usize {
        self.num_generators
    }

    /// Returns the differentiated parameter index $i$.
    ///
    /// @return Parameter index $i$.
    pub fn get_param_index(&self) -> usize {
        self.param_index
    }

    /// Returns the Gaussian bandwidth $\sigma$.
    ///
    /// @return Bandwidth $\sigma$.
    pub fn get_sigma(&self) -> f64 {
        self.sigma
    }

    /// Returns the locked Walsh decay constant $\tau = \tanh(1 / (4\sigma^2))$.
    ///
    /// @return Walsh constant $\tau$.
    pub fn get_tau(&self) -> f64 {
        self.tau
    }

    /// Returns the number of random $\theta$ trials averaged over.
    ///
    /// @return Trial count.
    pub fn get_num_trials(&self) -> usize {
        self.num_trials
    }

    /// Returns $\mathbb{E}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]$.
    ///
    /// @return Mean gradient.
    pub fn get_mean_gradient(&self) -> f64 {
        self.mean_gradient
    }

    /// Returns the barren-plateau metric $\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]$.
    ///
    /// @return Gradient variance $\ge 0$.
    pub fn get_gradient_variance(&self) -> f64 {
        self.gradient_variance
    }

    /// Returns $\sqrt{\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma]}$.
    ///
    /// @return Gradient standard deviation.
    pub fn get_gradient_std(&self) -> f64 {
        self.gradient_std
    }

    /// Returns mean MMD² loss across all initialization trials.
    ///
    /// @return Mean squared MMD.
    pub fn get_mean_mmd_squared(&self) -> f64 {
        self.mean_mmd_squared
    }

    /// Returns fraction of sampled Z-words satisfying the parity gate $a \cdot g_i \equiv 1 \pmod 2$.
    ///
    /// @return Active observable fraction in $[0, 1]$.
    pub fn get_active_observable_fraction(&self) -> f64 {
        self.active_observable_fraction
    }
}

/// Computes the locked Gaussian Walsh decay constant $\tau = \tanh(1 / (4\sigma^2))$
/// and Bernoulli bit probability $p_\sigma = \tau / (1 + \tau)$.
///
/// @param sigma Gaussian kernel bandwidth $\sigma > 0$.
/// @return `Ok((tau, p_sigma))` or `Err(String)` if `sigma <= 0` or non-finite.
pub fn locked_gaussian_params(sigma: f64) -> Result<(f64, f64), String> {
    if !sigma.is_finite() || sigma <= 0.0 {
        return Err(format!("Gaussian bandwidth sigma must be finite and > 0, got {}", sigma));
    }
    let tau = (1.0 / (4.0 * sigma * sigma)).tanh();
    let p_sigma = tau / (1.0 + tau);
    Ok((tau, p_sigma))
}

/// Emits an IQP circuit $H^{\otimes n}\exp(i \sum_{j=1}^m \theta_j Z^{g_j}) H^{\otimes n}$
/// onto `qubits` inside `circuit` using pure elementary gates (`H`, `CX`, `Rz`).
///
/// @param circuit Mutable Core Quantum IR `Circuit`.
/// @param qubits Target qubits of length `hypergraph.get_num_qubits()`.
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @return `Ok(())` or `Err(String)` on dimension mismatch.
pub fn emit_iqp_into(
    circuit: &mut Circuit,
    qubits: &[QubitId],
    hypergraph: &Hypergraph,
    theta: &[f64],
) -> Result<(), String> {
    let n = hypergraph.get_num_qubits();
    if qubits.len() != n {
        return Err(format!(
            "IQP synthesis requires {} qubits, got {}",
            n,
            qubits.len()
        ));
    }
    if theta.len() != hypergraph.get_num_generators() {
        return Err(format!(
            "IQP synthesis requires {} parameters, got {}",
            hypergraph.get_num_generators(),
            theta.len()
        ));
    }

    // Opening Hadamard layer: |0...0> -> |+...+>
    for &q in qubits {
        circuit.push_gate(Gate::H(q));
    }

    // Commuting diagonal Z-word phase rotations exp(i * theta_j * Z^{g_j})
    for (gen, &angle) in hypergraph.get_generators().iter().zip(theta.iter()) {
        if angle.abs() < 1e-15 || gen.is_empty() {
            continue;
        }
        let target = qubits[*gen.last().expect("non-empty generator")];
        if gen.len() == 1 {
            // Rz(-2*theta) = exp(+i*theta*Z)
            circuit.push_gate(Gate::Rz(target, -2.0 * angle));
        } else {
            for pair in gen.windows(2) {
                circuit.push_gate(Gate::Cx {
                    control: qubits[pair[0]],
                    target: qubits[pair[1]],
                });
            }
            circuit.push_gate(Gate::Rz(target, -2.0 * angle));
            for pair in gen.windows(2).rev() {
                circuit.push_gate(Gate::Cx {
                    control: qubits[pair[0]],
                    target: qubits[pair[1]],
                });
            }
        }
    }

    // Closing Hadamard layer mapping X-basis diagonal evolution to computational Z-basis measurement
    for &q in qubits {
        circuit.push_gate(Gate::H(q));
    }
    Ok(())
}

/// Builds a standalone IQP `Circuit` with computational-basis readout over all $n$ qubits.
///
/// @param name Logical circuit name.
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @return Compiled `Circuit` or `Err(String)`.
pub fn build_iqp_circuit(
    name: impl Into<String>,
    hypergraph: &Hypergraph,
    theta: &[f64],
) -> Result<Circuit, String> {
    let mut circuit = Circuit::new(name);
    let qubits = circuit.allocate_register(hypergraph.get_num_qubits());
    emit_iqp_into(&mut circuit, &qubits, hypergraph, theta)?;
    circuit.push_readout(Readout::new("iqp_out", qubits, ReadoutKind::Bitstring));
    Ok(circuit)
}

/// Computes the exact IQP Pauli-Z expectation $\langle Z_a \rangle_{q_\theta}$ by summing
/// over all $2^n$ bitstrings $z \in \{0,1\}^n$ (exact validation oracle for $n \le 20$).
///
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @param z_word Qubit indices where Z-word mask $a_i = 1$.
/// @return Exact $\langle Z_a \rangle_{q_\theta} \in [-1, 1]$ or `Err(String)`.
pub fn iqp_expectation_exact(
    hypergraph: &Hypergraph,
    theta: &[f64],
    z_word: &[usize],
) -> Result<f64, String> {
    let n = hypergraph.get_num_qubits();
    if n > MAX_EXACT_IQP_QUBITS {
        return Err(format!(
            "Exact IQP expectation cap is {} qubits, got {}",
            MAX_EXACT_IQP_QUBITS, n
        ));
    }
    let active = collect_active_generators(hypergraph, theta, z_word)?;
    if active.is_empty() {
        return Ok(1.0);
    }

    // Precompute generator bitmasks in u32 (safe since n <= 20).
    let active_masks: Vec<(u32, f64)> = active
        .iter()
        .map(|&(gen_idx, weight)| {
            let mut mask = 0u32;
            for &q in &hypergraph.get_generators()[gen_idx] {
                mask |= 1u32 << q;
            }
            (mask, weight)
        })
        .collect();

    let total_states = 1usize << n;
    let mut sum = 0.0;
    for z in 0..total_states {
        let z_bits = z as u32;
        let mut phi = 0.0;
        for &(g_mask, w) in &active_masks {
            let parity = (z_bits & g_mask).count_ones() & 1;
            phi += if parity == 0 { w } else { -w };
        }
        sum += (2.0 * phi).cos();
    }
    Ok(sum / (total_states as f64))
}

/// Estimates $\langle Z_a \rangle_{q_\theta} = \mathbb{E}_{z \sim U}[\cos \Phi(\theta, z, a; G)]$
/// via the classical den Nest Monte Carlo estimator in $O(B \cdot m \cdot n)$ time (arbitrary $n$).
///
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @param z_word Qubit indices where Z-word mask $a_i = 1$.
/// @param num_z_samples Number of uniform bitstring samples $B \ge 1$.
/// @param seed Deterministic RNG seed.
/// @return `ExpectationEstimate` with mean, standard error, and active generator count.
pub fn iqp_expectation_mc(
    hypergraph: &Hypergraph,
    theta: &[f64],
    z_word: &[usize],
    num_z_samples: usize,
    seed: u64,
) -> Result<ExpectationEstimate, String> {
    if num_z_samples == 0 {
        return Err("num_z_samples must be at least 1".to_string());
    }
    let active = collect_active_generators(hypergraph, theta, z_word)?;
    if active.is_empty() {
        return Ok(ExpectationEstimate {
            value: 1.0,
            std_error: 0.0,
            num_z_samples,
            active_generators: 0,
        });
    }

    let n = hypergraph.get_num_qubits();
    let mut sampler = Sampler::from_seed(seed);
    let mut z_bits = vec![0u8; n];
    let mut sum = 0.0;
    let mut sum_sq = 0.0;

    for _ in 0..num_z_samples {
        sample_uniform_bitstring(&mut sampler, &mut z_bits);
        let phi = evaluate_phase(&z_bits, hypergraph, &active);
        let c = phi.cos();
        sum += c;
        sum_sq += c * c;
    }

    let mean = sum / (num_z_samples as f64);
    let var = ((sum_sq / (num_z_samples as f64)) - mean * mean).max(0.0);
    let std_error = (var / (num_z_samples as f64)).sqrt();

    Ok(ExpectationEstimate {
        value: mean,
        std_error,
        num_z_samples,
        active_generators: active.len(),
    })
}

/// Estimates both $\langle Z_a \rangle_{q_\theta}$ and $\partial_{\theta_i}\langle Z_a \rangle_{q_\theta}$
/// simultaneously on shared $z$ samples using the locked gradient formula.
///
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @param z_word Z-word support indices.
/// @param param_idx Target parameter index $i \in [0, m)$.
/// @param num_z_samples Number of uniform bitstring samples $B \ge 1$.
/// @param sampler Mutable deterministic PRNG.
/// @return `(expectation, gradient, is_active)` tuple.
fn estimate_z_and_grad(
    hypergraph: &Hypergraph,
    theta: &[f64],
    z_word: &[usize],
    param_idx: usize,
    num_z_samples: usize,
    sampler: &mut Sampler,
) -> Result<(f64, f64, bool), String> {
    let active = collect_active_generators(hypergraph, theta, z_word)?;
    let param_is_active = active.iter().any(|&(idx, _)| idx == param_idx);
    if active.is_empty() {
        return Ok((1.0, 0.0, false));
    }

    let n = hypergraph.get_num_qubits();
    let mut z_bits = vec![0u8; n];
    let mut sum_cos = 0.0;
    let mut sum_grad = 0.0;
    let target_gen = &hypergraph.get_generators()[param_idx];

    for _ in 0..num_z_samples {
        sample_uniform_bitstring(sampler, &mut z_bits);
        let phi = evaluate_phase(&z_bits, hypergraph, &active);
        sum_cos += phi.cos();
        if param_is_active {
            let sign = generator_parity_sign(&z_bits, target_gen);
            sum_grad += phi.sin() * sign;
        }
    }

    let inv_b = 1.0 / (num_z_samples as f64);
    let exp_val = sum_cos * inv_b;
    let grad_val = if param_is_active {
        -2.0 * sum_grad * inv_b
    } else {
        0.0
    };
    Ok((exp_val, grad_val, param_is_active))
}

/// Estimates the locked Gaussian squared MMD loss $\mathrm{MMD}^2_\sigma(p, q_\theta; G)$
/// by sampling Z-words $a \sim P_k(a) \propto \tau^{|a|}$ ($\tau = \tanh(1 / (4\sigma^2))$).
///
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @param data_samples Empirical target dataset of binary bitstrings (if empty, uses $|0\dots 0\rangle$ delta target).
/// @param sigma Gaussian kernel bandwidth $\sigma > 0$.
/// @param num_a_samples Number of Z-word observable samples.
/// @param num_z_samples Number of uniform bitstring samples per observable.
/// @param seed Deterministic RNG seed.
/// @return `Ok(MmdEstimate)` or `Err(String)`.
pub fn gaussian_mmd_squared_mc(
    hypergraph: &Hypergraph,
    theta: &[f64],
    data_samples: &[Vec<u8>],
    sigma: f64,
    num_a_samples: usize,
    num_z_samples: usize,
    seed: u64,
) -> Result<MmdEstimate, String> {
    if num_a_samples == 0 || num_z_samples == 0 {
        return Err("num_a_samples and num_z_samples must both be >= 1".to_string());
    }
    if theta.len() != hypergraph.get_num_generators() {
        return Err("theta length does not match hypergraph generator count".to_string());
    }
    let (tau, p_sigma) = locked_gaussian_params(sigma)?;
    let n = hypergraph.get_num_qubits();
    let mut sampler = Sampler::from_seed(seed);
    let mut sum_sq_err = 0.0;

    for _ in 0..num_a_samples {
        let z_word = sample_gaussian_z_word(n, p_sigma, &mut sampler);
        let p_exp = if data_samples.is_empty() {
            1.0
        } else {
            empirical_z_expectation(data_samples, &z_word)
        };
        let (q_exp, _, _) =
            estimate_z_and_grad(hypergraph, theta, &z_word, 0.min(theta.len().saturating_sub(1)), num_z_samples, &mut sampler)?;
        let diff = p_exp - q_exp;
        sum_sq_err += diff * diff;
    }

    Ok(MmdEstimate {
        mmd_squared: sum_sq_err / (num_a_samples as f64),
        sigma,
        tau,
        p_sigma,
        num_a_samples,
        num_z_samples,
    })
}

/// Estimates the barren-plateau gradient variance $\mathrm{Var}_\theta[\partial_{\theta_i}\mathrm{MMD}^2_\sigma(p, q_\theta; G)]$
/// across `num_trials` independent parameter draws from `init_scheme`.
///
/// @param hypergraph Connectivity generator matrix $G$.
/// @param init_scheme Parameter initialization scheme (`I1` uniform, `I2` small-angle, `I3` data-dependent).
/// @param data_samples Target dataset bitstrings (empty defaults to delta target $|0\dots 0\rangle$, $\langle Z_a \rangle_p = 1$).
/// @param sigma Gaussian bandwidth $\sigma > 0$.
/// @param param_idx Target parameter index $i \in [0, m)$.
/// @param num_trials Number of independent $\theta$ draws ($\ge 2$).
/// @param num_a_samples Z-word observable samples per trial.
/// @param num_z_samples Uniform bitstring samples per observable.
/// @param seed Master deterministic RNG seed.
/// @return `Ok(GradientVarianceReport)` or `Err(String)`.
#[allow(clippy::too_many_arguments)]
pub fn estimate_mmd_gradient_variance(
    hypergraph: &Hypergraph,
    init_scheme: &InitScheme,
    data_samples: &[Vec<u8>],
    sigma: f64,
    param_idx: usize,
    num_trials: usize,
    num_a_samples: usize,
    num_z_samples: usize,
    seed: u64,
) -> Result<GradientVarianceReport, String> {
    let m = hypergraph.get_num_generators();
    if m == 0 {
        return Err("Cannot evaluate gradient variance on an empty hypergraph (m = 0)".to_string());
    }
    if param_idx >= m {
        return Err(format!(
            "param_idx {} out of bounds for hypergraph with {} generators",
            param_idx, m
        ));
    }
    if num_trials < 2 {
        return Err("num_trials must be at least 2 to estimate variance".to_string());
    }
    if num_a_samples == 0 || num_z_samples == 0 {
        return Err("num_a_samples and num_z_samples must both be >= 1".to_string());
    }
    let (tau, p_sigma) = locked_gaussian_params(sigma)?;
    let n = hypergraph.get_num_qubits();

    let mut grads = Vec::with_capacity(num_trials);
    let mut mmds = Vec::with_capacity(num_trials);
    let mut total_active = 0usize;
    let total_observables = num_trials * num_a_samples;

    for trial in 0..num_trials {
        let trial_seed = seed.wrapping_add((trial as u64).wrapping_mul(0x9E37_79B9));
        let theta = init_scheme.with_seed(trial_seed).sample_theta(hypergraph)?;
        let mut sampler = Sampler::from_seed(trial_seed ^ 0xA5A5_5A5A_1234_5678);

        let mut grad_acc = 0.0;
        let mut mmd_acc = 0.0;
        for _ in 0..num_a_samples {
            let z_word = sample_gaussian_z_word(n, p_sigma, &mut sampler);
            let p_exp = if data_samples.is_empty() {
                1.0
            } else {
                empirical_z_expectation(data_samples, &z_word)
            };
            let (q_exp, dq, active) = estimate_z_and_grad(
                hypergraph,
                &theta,
                &z_word,
                param_idx,
                num_z_samples,
                &mut sampler,
            )?;
            if active {
                total_active += 1;
            }
            let diff = p_exp - q_exp;
            mmd_acc += diff * diff;
            // d/dtheta_i (p - q)^2 = -2 * (p - q) * dq/dtheta_i
            grad_acc += -2.0 * diff * dq;
        }
        grads.push(grad_acc / (num_a_samples as f64));
        mmds.push(mmd_acc / (num_a_samples as f64));
    }

    let mean_grad = grads.iter().sum::<f64>() / (num_trials as f64);
    let var_grad = grads
        .iter()
        .map(|&g| (g - mean_grad) * (g - mean_grad))
        .sum::<f64>()
        / (num_trials as f64);
    let mean_mmd = mmds.iter().sum::<f64>() / (num_trials as f64);

    Ok(GradientVarianceReport {
        family: hypergraph.get_family_name().to_string(),
        init_scheme: init_scheme.get_name().to_string(),
        num_qubits: n,
        num_generators: m,
        param_index: param_idx,
        sigma,
        tau,
        num_trials,
        mean_gradient: mean_grad,
        gradient_variance: var_grad,
        gradient_std: var_grad.sqrt(),
        mean_mmd_squared: mean_mmd,
        active_observable_fraction: (total_active as f64) / (total_observables as f64),
    })
}

/// Validates `z_word` and `theta`, returning `(gen_index, theta_j)` for all active generators
/// satisfying the odd-overlap parity gate $a \cdot g_j \equiv 1 \pmod 2$.
///
/// @param hypergraph Generator matrix $G$.
/// @param theta Parameter vector $\theta \in \mathbb{R}^m$.
/// @param z_word Qubit indices where $a_i = 1$.
/// @return Vector of `(generator_index, theta_j)` pairs or `Err(String)`.
fn collect_active_generators(
    hypergraph: &Hypergraph,
    theta: &[f64],
    z_word: &[usize],
) -> Result<Vec<(usize, f64)>, String> {
    let n = hypergraph.get_num_qubits();
    if theta.len() != hypergraph.get_num_generators() {
        return Err(format!(
            "Parameter vector length ({}) does not match generator count ({})",
            theta.len(),
            hypergraph.get_num_generators()
        ));
    }
    let mut a_mask = vec![false; n];
    for &q in z_word {
        if q >= n {
            return Err(format!("Z-word index {} out of bounds for n={}", q, n));
        }
        a_mask[q] = !a_mask[q];
    }

    let mut active = Vec::new();
    for (idx, (gen, &w)) in hypergraph
        .get_generators()
        .iter()
        .zip(theta.iter())
        .enumerate()
    {
        let mut overlap = 0usize;
        for &q in gen {
            if a_mask[q] {
                overlap ^= 1;
            }
        }
        if overlap == 1 {
            active.push((idx, w));
        }
    }
    Ok(active)
}

/// Evaluates $\Phi(\theta, z, a; G) = 2 \sum_{j \in S_a(G)} \theta_j (-1)^{z \cdot g_j}$.
///
/// @param z_bits Sampled bitstring $z \in \{0,1\}^n$.
/// @param hypergraph Generator matrix $G$.
/// @param active Pre-filtered active generators `(index, theta_j)`.
/// @return Real phase $\Phi$.
fn evaluate_phase(z_bits: &[u8], hypergraph: &Hypergraph, active: &[(usize, f64)]) -> f64 {
    let mut sum = 0.0;
    for &(gen_idx, weight) in active {
        let sign = generator_parity_sign(z_bits, &hypergraph.get_generators()[gen_idx]);
        sum += weight * sign;
    }
    2.0 * sum
}

/// Computes $(-1)^{z \cdot g_j} \in \{-1.0, +1.0\}$ for a single generator support.
///
/// @param z_bits Bitstring $z \in \{0,1\}^n$.
/// @param gen Sorted qubit indices in generator $g_j$.
/// @return `+1.0` if even overlap, `-1.0` if odd overlap.
#[inline]
fn generator_parity_sign(z_bits: &[u8], gen: &[usize]) -> f64 {
    let mut parity = 0u8;
    for &q in gen {
        parity ^= z_bits[q];
    }
    if parity == 0 { 1.0 } else { -1.0 }
}

/// Fills `z_bits` with independent unbiased Bernoulli(0.5) bits.
///
/// @param sampler Deterministic PRNG.
/// @param z_bits Mutable bitstring buffer of length $n$.
fn sample_uniform_bitstring(sampler: &mut Sampler, z_bits: &mut [u8]) {
    for bit in z_bits.iter_mut() {
        *bit = if sampler.next_unit_f64() < 0.5 { 1 } else { 0 };
    }
}

/// Draws a Z-word support $a \sim P_k(a) \propto \tau^{|a|}$ as independent $\text{Bernoulli}(p_\sigma)$ bits.
///
/// @param num_qubits Qubit count $n$.
/// @param p_sigma Per-qubit inclusion probability $p_\sigma = \tau / (1 + \tau)$.
/// @param sampler Deterministic PRNG.
/// @return Sorted vector of qubit indices where $a_i = 1$.
fn sample_gaussian_z_word(num_qubits: usize, p_sigma: f64, sampler: &mut Sampler) -> Vec<usize> {
    let mut z_word = Vec::new();
    for q in 0..num_qubits {
        if sampler.next_unit_f64() < p_sigma {
            z_word.push(q);
        }
    }
    z_word
}
