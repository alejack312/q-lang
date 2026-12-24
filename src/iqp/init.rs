//! Parameter initialization schemes (`I1` Uniform, `I2` Small-Angle Gaussian, `I3` Data-Dependent)
//! for parameterized IQP circuits.
//!
//! Directly implements the three experimental initialization axes from
//! `Initialization Schemes.md` using deterministic SplitMix64/Xoshiro256++ sampling
//! and Box–Muller Gaussian draws:
//! - **I1 Uniform:** $\theta_j \sim U[\text{low}, \text{high}]$ (default $[-\pi, \pi]$)
//! - **I2 Small-Angle:** $\theta_j \sim \mathcal{N}(0, \sigma_\theta^2)$
//! - **I3 Data-Dependent:** $\theta_j = \text{scale} \cdot \langle Z_{g_j} \rangle_{\text{data}}$
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends iqp::hypergraph, simulator::sampler, std::f64::consts::PI

use crate::iqp::hypergraph::Hypergraph;
use crate::simulator::sampler::{Sampler, DEFAULT_SEED};
use std::f64::consts::PI;

/// Parameter initialization specification for an IQP generator matrix $G \in \{0,1\}^{m \times n}$.
#[derive(Debug, Clone, PartialEq)]
pub enum InitScheme {
    /// I1: Independent uniform draws $\theta_j \sim U[\text{low}, \text{high}]$.
    Uniform { low: f64, high: f64, seed: u64 },
    /// I2: Independent zero-mean Gaussian draws $\theta_j \sim \mathcal{N}(0, \sigma_\theta^2)$.
    SmallAngle { std: f64, seed: u64 },
    /// I3: Data-dependent warm start $\theta_j = \text{scale} \cdot \langle Z_{g_j} \rangle_{\text{data}}$.
    DataDependent { samples: Vec<Vec<u8>>, scale: f64 },
    /// All-zero initialization $\theta_j = 0$ (identity IQP circuit).
    Zeros,
    /// Constant angle $\theta_j = c$ across all generators.
    Constant(f64),
    /// Explicit caller-supplied parameter vector $\theta \in \mathbb{R}^m$.
    Explicit(Vec<f64>),
}

impl InitScheme {
    /// Constructs the canonical I1 uniform scheme $\theta_j \sim U[-\pi, \pi]$.
    ///
    /// @param low Lower bound of uniform interval.
    /// @param high Upper bound of uniform interval (must satisfy `high >= low`).
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(InitScheme)` or `Err(String)` if bounds are non-finite or inverted.
    pub fn uniform(low: f64, high: f64, seed: u64) -> Result<Self, String> {
        if !low.is_finite() || !high.is_finite() || high < low {
            return Err(format!(
                "Init.uniform requires finite low <= high, got [{}, {}]",
                low, high
            ));
        }
        Ok(Self::Uniform { low, high, seed })
    }

    /// Constructs the default I1 uniform scheme on $[-\pi, \pi]$ with `seed`.
    ///
    /// @param seed Deterministic RNG seed.
    /// @return Canonical I1 `InitScheme`.
    pub fn uniform_pi(seed: u64) -> Self {
        Self::Uniform {
            low: -PI,
            high: PI,
            seed,
        }
    }

    /// Constructs the I2 small-angle Gaussian scheme $\theta_j \sim \mathcal{N}(0, \sigma_\theta^2)$.
    ///
    /// @param std Standard deviation $\sigma_\theta \ge 0$.
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(InitScheme)` or `Err(String)` if `std` is negative or non-finite.
    pub fn small_angle(std: f64, seed: u64) -> Result<Self, String> {
        if !std.is_finite() || std < 0.0 {
            return Err(format!(
                "Init.smallAngle requires finite std >= 0, got {}",
                std
            ));
        }
        Ok(Self::SmallAngle { std, seed })
    }

    /// Constructs the I3 data-dependent warm-start scheme $\theta_j = \text{scale} \cdot \langle Z_{g_j}\rangle_{\text{data}}$.
    ///
    /// @param samples Non-empty dataset of binary bitstrings (`0`/`1`) of identical length $n$.
    /// @param scale Scaling multiplier (default `0.1` in vault spec).
    /// @return `Ok(InitScheme)` or `Err(String)` on empty/ragged/non-binary dataset or non-finite scale.
    pub fn data_dependent(samples: Vec<Vec<u8>>, scale: f64) -> Result<Self, String> {
        if samples.is_empty() {
            return Err("Init.dataDependent requires at least one training bitstring".to_string());
        }
        if !scale.is_finite() {
            return Err(format!("Init.dataDependent scale must be finite, got {}", scale));
        }
        let width = samples[0].len();
        if width == 0 {
            return Err("Training bitstrings cannot be empty".to_string());
        }
        for (idx, row) in samples.iter().enumerate() {
            if row.len() != width {
                return Err(format!(
                    "Training sample {} has length {}, expected {}",
                    idx,
                    row.len(),
                    width
                ));
            }
            if row.iter().any(|&b| b > 1) {
                return Err(format!(
                    "Training sample {} contains non-binary value (expected 0 or 1)",
                    idx
                ));
            }
        }
        Ok(Self::DataDependent { samples, scale })
    }

    /// Constructs an explicit parameter vector initialization.
    ///
    /// @param values Parameter angles $\theta \in \mathbb{R}^m$.
    /// @return `Ok(InitScheme)` or `Err(String)` if any entry is non-finite.
    pub fn explicit(values: Vec<f64>) -> Result<Self, String> {
        if values.iter().any(|v| !v.is_finite()) {
            return Err("Init.fromValues entries must all be finite".to_string());
        }
        Ok(Self::Explicit(values))
    }

    /// Returns a copy of this scheme with its RNG seed replaced (used across multi-trial BP sweeps).
    ///
    /// @param new_seed New deterministic RNG seed.
    /// @return Updated `InitScheme`.
    pub fn with_seed(&self, new_seed: u64) -> Self {
        match self {
            Self::Uniform { low, high, .. } => Self::Uniform {
                low: *low,
                high: *high,
                seed: new_seed,
            },
            Self::SmallAngle { std, .. } => Self::SmallAngle {
                std: *std,
                seed: new_seed,
            },
            other => other.clone(),
        }
    }

    /// Materializes a concrete parameter vector $\theta \in \mathbb{R}^m$ for `hypergraph`.
    ///
    /// @param hypergraph Target IQP `Hypergraph` defining $m$ generator rows.
    /// @return Vector of length $m$, or `Err(String)` on width/length mismatch.
    pub fn sample_theta(&self, hypergraph: &Hypergraph) -> Result<Vec<f64>, String> {
        let m = hypergraph.get_num_generators();
        match self {
            Self::Uniform { low, high, seed } => {
                let mut sampler = Sampler::from_seed(*seed);
                let span = high - low;
                Ok((0..m).map(|_| low + sampler.next_unit_f64() * span).collect())
            }
            Self::SmallAngle { std, seed } => {
                let mut sampler = Sampler::from_seed(*seed);
                let mut theta = Vec::with_capacity(m);
                while theta.len() < m {
                    let (z0, z1) = box_muller_pair(&mut sampler);
                    theta.push(z0 * std);
                    if theta.len() < m {
                        theta.push(z1 * std);
                    }
                }
                Ok(theta)
            }
            Self::DataDependent { samples, scale } => {
                if samples[0].len() != hypergraph.get_num_qubits() {
                    return Err(format!(
                        "Init.dataDependent sample width ({}) does not match hypergraph qubits ({})",
                        samples[0].len(),
                        hypergraph.get_num_qubits()
                    ));
                }
                let expectations = empirical_generator_expectations(samples, hypergraph);
                Ok(expectations.into_iter().map(|e| scale * e).collect())
            }
            Self::Zeros => Ok(vec![0.0; m]),
            Self::Constant(val) => {
                if !val.is_finite() {
                    return Err("Init.constant value must be finite".to_string());
                }
                Ok(vec![*val; m])
            }
            Self::Explicit(vals) => {
                if vals.len() != m {
                    return Err(format!(
                        "Init.fromValues provided {} parameters, but hypergraph has {} generators",
                        vals.len(),
                        m
                    ));
                }
                Ok(vals.clone())
            }
        }
    }

    /// Returns a concise scheme identifier (`"uniform"`, `"small_angle"`, `"data_dependent"`, etc.).
    ///
    /// @return Scheme label slice.
    pub fn get_name(&self) -> &'static str {
        match self {
            Self::Uniform { .. } => "uniform",
            Self::SmallAngle { .. } => "small_angle",
            Self::DataDependent { .. } => "data_dependent",
            Self::Zeros => "zeros",
            Self::Constant(_) => "constant",
            Self::Explicit(_) => "explicit",
        }
    }
}

/// Computes empirical parity expectations $\langle Z_{g_j} \rangle_{\text{data}} = \frac{1}{N} \sum_{x} (-1)^{x \cdot g_j}$
/// for every generator row $g_j$ of `hypergraph`.
///
/// @param samples Dataset of binary bitstrings (`0`/`1`) of length $n$.
/// @param hypergraph IQP generator matrix $G$.
/// @return Vector of length $m$ with values in $[-1, 1]$.
pub fn empirical_generator_expectations(samples: &[Vec<u8>], hypergraph: &Hypergraph) -> Vec<f64> {
    let inv_n = 1.0 / (samples.len().max(1) as f64);
    hypergraph
        .get_generators()
        .iter()
        .map(|gen| {
            let mut sum = 0.0;
            for x in samples {
                let mut parity = 0u8;
                for &q in gen {
                    parity ^= x[q] & 1;
                }
                sum += if parity == 0 { 1.0 } else { -1.0 };
            }
            sum * inv_n
        })
        .collect()
}

/// Computes empirical Pauli-Z expectation $\langle Z_a \rangle_{\text{data}} = \frac{1}{N} \sum_x (-1)^{x \cdot a}$
/// for an arbitrary Z-word support `z_word`.
///
/// @param samples Dataset of binary bitstrings (`0`/`1`).
/// @param z_word Qubit indices where $a_i = 1$.
/// @return Empirical expectation in $[-1, 1]$.
pub fn empirical_z_expectation(samples: &[Vec<u8>], z_word: &[usize]) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let mut sum = 0.0;
    for x in samples {
        let mut parity = 0u8;
        for &q in z_word {
            parity ^= x[q] & 1;
        }
        sum += if parity == 0 { 1.0 } else { -1.0 };
    }
    sum / (samples.len() as f64)
}

/// Generates two independent standard normal $\mathcal{N}(0, 1)$ variates using Box–Muller.
///
/// @param sampler Deterministic PRNG.
/// @return Pair `(z0, z1)` of independent $\mathcal{N}(0, 1)$ draws.
fn box_muller_pair(sampler: &mut Sampler) -> (f64, f64) {
    let u1 = sampler.next_unit_f64().max(1e-15);
    let u2 = sampler.next_unit_f64();
    let r = (-2.0 * u1.ln()).sqrt();
    let angle = 2.0 * PI * u2;
    (r * angle.cos(), r * angle.sin())
}

/// Returns the default seed used when a `.ql` user omits `seed:` on an `Init` or `Graph` factory.
///
/// @return Default deterministic `u64` seed.
pub fn default_iqp_seed() -> u64 {
    DEFAULT_SEED
}
