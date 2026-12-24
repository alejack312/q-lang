//! Shor's Quantum Order-Finding and Integer Factoring Algorithm.
//!
//! Directly implements Sorbonne QAlg Lecture 1 (Note 04):
//! 1. Builds the quantum period-finding `Circuit`: uniform counting register $H^{\otimes t}$,
//!    controlled modular-multiplication unitaries $U_{a^{2^k} \bmod N}$ acting on a work
//!    register initialized to $|1\rangle$, and exact Inverse QFT (`emit_inverse_qft`).
//! 2. Simulates the circuit on the contiguous `Statevector` simulator to obtain exact
//!    Fourier peak probabilities $b / 2^t \approx c / r$.
//! 3. Extracts the exact multiplicative order $r$ via classical **continued fractions**
//!    and performs the classical factoring reduction $\gcd(a^{r/2} \pm 1, N)$.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends desugar::algorithms, ir::circuit, simulator::sampler, simulator::statevector

use crate::desugar::algorithms::{emit_inverse_qft, qubits_for_states};
use crate::ir::circuit::{Amplitude, Circuit, Gate, Readout, ReadoutKind};
use crate::simulator::sampler::Sampler;
use crate::simulator::statevector::Statevector;

/// Maximum integer $N$ supported by the local exact statevector Shor simulator ($m \le 5 \implies N \le 31$).
const MAX_SHOR_N: usize = 31;

/// Complete outcome of executing Shor's quantum order-finding and factoring pipeline.
#[derive(Debug, Clone)]
pub struct ShorReport {
    target_n: usize,
    base_a: usize,
    counting_qubits: usize,
    work_qubits: usize,
    found_order: usize,
    factors: Option<(usize, usize)>,
    measured_peak: usize,
    peak_probability: f64,
    circuit_qubits: usize,
}

impl ShorReport {
    /// Returns the composite integer $N$ being factored.
    ///
    /// @return Target integer $N$.
    pub fn get_target_n(&self) -> usize {
        self.target_n
    }

    /// Returns the coprime base $a$ used in $f(x) = a^x \bmod N$.
    ///
    /// @return Coprime base $a$.
    pub fn get_base_a(&self) -> usize {
        self.base_a
    }

    /// Returns the counting register width $t$.
    ///
    /// @return Counting qubits $t$.
    pub fn get_counting_qubits(&self) -> usize {
        self.counting_qubits
    }

    /// Returns the modular arithmetic work register width $m = \lceil \log_2 N \rceil$.
    ///
    /// @return Work qubits $m$.
    pub fn get_work_qubits(&self) -> usize {
        self.work_qubits
    }

    /// Returns the multiplicative order $r$ recovered by continued fractions ($a^r \equiv 1 \pmod N$).
    ///
    /// @return Recovered period $r$.
    pub fn get_found_order(&self) -> usize {
        self.found_order
    }

    /// Returns non-trivial factor pair `(p, q)` with $p \cdot q = N$, if the base yields factors.
    ///
    /// @return `Some((p, q))` with `p <= q`, or `None` if order $r$ is odd or $a^{r/2} \equiv -1 \pmod N$.
    pub fn get_factors(&self) -> Option<(usize, usize)> {
        self.factors
    }

    /// Returns the measured Fourier peak integer $b \in [0, 2^t)$ used to extract $r$.
    ///
    /// @return Measured peak $b$.
    pub fn get_measured_peak(&self) -> usize {
        self.measured_peak
    }

    /// Returns the Born-rule probability of measuring `measured_peak`.
    ///
    /// @return Peak probability.
    pub fn get_peak_probability(&self) -> f64 {
        self.peak_probability
    }

    /// Returns total qubits in the compiled Shor circuit ($t + m$).
    ///
    /// @return Total qubit count.
    pub fn get_circuit_qubits(&self) -> usize {
        self.circuit_qubits
    }
}

/// Computes the greatest common divisor $\gcd(a, b)$ using Euclid's algorithm.
///
/// @param a First non-negative integer.
/// @param b Second non-negative integer.
/// @return Greatest common divisor.
pub fn gcd(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}

/// Computes modular exponentiation $\text{base}^{\text{exp}} \bmod \text{modulus}$ via binary squaring.
///
/// @param base Base integer.
/// @param exp Non-negative exponent.
/// @param modulus Positive modulus $N$.
/// @return Remainder in `0..modulus`.
pub fn mod_pow(mut base: usize, mut exp: usize, modulus: usize) -> usize {
    if modulus == 1 {
        return 0;
    }
    let mut acc = 1usize;
    base %= modulus;
    while exp > 0 {
        if (exp & 1) == 1 {
            acc = (acc * base) % modulus;
        }
        base = (base * base) % modulus;
        exp >>= 1;
    }
    acc
}

/// Computes all continued-fraction convergents $p_k / q_k$ of `numerator / denominator` with $q_k \le \text{max\_denom}$.
///
/// Used in Shor's classical post-processing to recover hidden period $r$ from measured $b / 2^t \approx c / r$.
///
/// @param numerator Measured Fourier peak $b$.
/// @param denominator Fourier modulus $Q = 2^t > 0$.
/// @param max_denom Upper bound on denominator $q_k$ (typically $N$).
/// @return Ordered vector of `(p_k, q_k)` convergents.
pub fn continued_fraction_convergents(
    mut numerator: usize,
    mut denominator: usize,
    max_denom: usize,
) -> Vec<(usize, usize)> {
    let mut convergents = Vec::new();
    let (mut p_prev2, mut p_prev1) = (0usize, 1usize);
    let (mut q_prev2, mut q_prev1) = (1usize, 0usize);

    while denominator != 0 {
        let quotient = numerator / denominator;
        let remainder = numerator % denominator;
        let p_cur = quotient * p_prev1 + p_prev2;
        let q_cur = quotient * q_prev1 + q_prev2;
        if q_cur > max_denom {
            break;
        }
        convergents.push((p_cur, q_cur));
        p_prev2 = p_prev1;
        p_prev1 = p_cur;
        q_prev2 = q_prev1;
        q_prev1 = q_cur;
        numerator = denominator;
        denominator = remainder;
    }
    convergents
}

/// Synthesizes Shor's quantum order-finding circuit for $f(x) = a^x \bmod N$.
///
/// Allocates `counting_qubits` counting qubits ($H^{\otimes t}$) and $m = \lceil \log_2 N \rceil$
/// work qubits initialized to $|1\rangle$, applies controlled modular multiplication unitaries
/// $C\text{-}U_{a^{2^k} \bmod N}$ for $k = 0 \dots t-1$, and finishes with exact Inverse QFT.
///
/// @param n Positive integer modulus $N \in [3, 31]$.
/// @param base_a Coprime base $1 < a < N$ with $\gcd(a, N) = 1$.
/// @param counting_qubits Number of counting qubits $t$ (defaults to `2 * m`, capped for fast simulation).
/// @return `Ok((Circuit, counting_qubits, work_qubits))` or `Err(String)` on invalid inputs.
pub fn build_shor_order_circuit(
    n: usize,
    base_a: usize,
    counting_qubits: usize,
) -> Result<(Circuit, usize, usize), String> {
    if n < 3 || n > MAX_SHOR_N {
        return Err(format!(
            "Local Shor simulator supports modulus N in 3..={}, got {}",
            MAX_SHOR_N, n
        ));
    }
    if base_a <= 1 || base_a >= n || gcd(base_a, n) != 1 {
        return Err(format!(
            "Base a={} must satisfy 1 < a < {} and gcd(a, N) = 1",
            base_a, n
        ));
    }
    if counting_qubits == 0 {
        return Err("counting_qubits must be at least 1".to_string());
    }

    let work_qubits = qubits_for_states(n);
    let mut circuit = Circuit::new(format!("shor_n{}_a{}", n, base_a));
    let count_reg = circuit.allocate_register(counting_qubits);
    let work_reg = circuit.allocate_register(work_qubits);

    // Prepare work register in |1> and counting register in uniform superposition.
    circuit.push_gate(Gate::X(work_reg[0]));
    for &q in &count_reg {
        circuit.push_gate(Gate::H(q));
    }

    // Apply controlled-U^{2^k}: |c>|y> -> |c>|y * a^{2^k} mod N> when c = 1 and y < N.
    for (k, &ctrl) in count_reg.iter().enumerate() {
        let multiplier = mod_pow(base_a, 1usize << k, n);
        if multiplier == 1 {
            continue;
        }
        let mut block_qubits = Vec::with_capacity(work_qubits + 1);
        block_qubits.extend_from_slice(&work_reg);
        block_qubits.push(ctrl);
        let mat = build_controlled_mod_mul_matrix(work_qubits, n, multiplier);
        circuit.push_gate(Gate::UnitaryMatrix {
            label: format!("cmul_{}_mod_{}", multiplier, n),
            qubits: block_qubits,
            dimension: 1usize << (work_qubits + 1),
            entries: mat,
        });
    }

    // Inverse QFT concentrates amplitudes onto peaks b ~ c * 2^t / r.
    emit_inverse_qft(&mut circuit, &count_reg);
    circuit.push_readout(Readout::new("shor_phase", count_reg, ReadoutKind::Bitstring));

    Ok((circuit, counting_qubits, work_qubits))
}

/// Runs the complete quantum order-finding + continued-fractions factoring algorithm for `n`.
///
/// Simulates the exact quantum circuit, samples Fourier peaks with `seed`, extracts the
/// multiplicative order $r$ via continued fractions, and computes non-trivial factors
/// $\gcd(a^{r/2} \pm 1, N)$ when $r$ is even and $a^{r/2} \not\equiv -1 \pmod N$.
///
/// @param n Composite odd integer in `3..=31` (e.g., `15` or `21`).
/// @param base_a Coprime base $1 < a < n$.
/// @param counting_qubits Counting register width $t$ (e.g., `8` for $N=15$ or $N=21$).
/// @param seed Deterministic RNG seed for peak sampling.
/// @return `Ok(ShorReport)` with recovered order $r$, factors, and measured Fourier peak.
pub fn run_shor_order_finding(
    n: usize,
    base_a: usize,
    counting_qubits: usize,
    seed: u64,
) -> Result<ShorReport, String> {
    let (circuit, t_qubits, m_qubits) = build_shor_order_circuit(n, base_a, counting_qubits)?;
    let state = Statevector::simulate(&circuit)?;
    let probs = state.get_marginal_probabilities(circuit.get_readouts()[0].get_qubits());
    let q_mod = 1usize << t_qubits;

    // Sample non-zero Fourier peaks from the exact Born-rule distribution until continued fractions recover r.
    let mut sampler = Sampler::from_seed(seed);
    let mut found_order = None;
    let mut chosen_peak = 0usize;
    let mut chosen_prob = 0.0f64;

    for _ in 0..64 {
        let counts = sampler.sample_counts(&probs, 1);
        let (&peak, _) = counts.iter().next().unwrap();
        if peak == 0 {
            continue;
        }
        if let Some(r) = extract_order_from_peak(peak, q_mod, base_a, n) {
            found_order = Some(r);
            chosen_peak = peak;
            chosen_prob = probs[peak];
            break;
        }
    }

    // Fallback: inspect highest-probability non-zero peaks deterministically if random rolls hit trivial peaks.
    if found_order.is_none() {
        let mut ranked: Vec<(usize, f64)> = probs
            .iter()
            .enumerate()
            .filter(|&(idx, _)| idx > 0)
            .map(|(idx, &p)| (idx, p))
            .collect();
        ranked.sort_by(|(_, a), (_, b)| b.total_cmp(a));
        for (peak, prob) in ranked {
            if let Some(r) = extract_order_from_peak(peak, q_mod, base_a, n) {
                found_order = Some(r);
                chosen_peak = peak;
                chosen_prob = prob;
                break;
            }
        }
    }

    let order = found_order.ok_or_else(|| {
        format!(
            "Could not extract order of {} mod {} from {}-qubit Fourier peaks",
            base_a, n, t_qubits
        )
    })?;

    let factors = if order % 2 == 0 {
        let half_pow = mod_pow(base_a, order / 2, n);
        if half_pow != 1 && half_pow != n - 1 {
            let f1 = gcd(half_pow.saturating_sub(1), n);
            let f2 = gcd(half_pow + 1, n);
            if f1 > 1 && f1 < n {
                Some((f1.min(n / f1), f1.max(n / f1)))
            } else if f2 > 1 && f2 < n {
                Some((f2.min(n / f2), f2.max(n / f2)))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };

    Ok(ShorReport {
        target_n: n,
        base_a,
        counting_qubits: t_qubits,
        work_qubits: m_qubits,
        found_order: order,
        factors,
        measured_peak: chosen_peak,
        peak_probability: chosen_prob,
        circuit_qubits: circuit.get_num_qubits(),
    })
}

/// Extracts the exact multiplicative order $r$ from a measured Fourier peak `peak / q_mod` via continued fractions.
///
/// Also checks small integer multiples $k \cdot q$ in case $\gcd(c, r) > 1$ reduced the fraction.
///
/// @param peak Non-zero measured counting register value $b$.
/// @param q_mod Counting register modulus $2^t$.
/// @param base_a Coprime base $a$.
/// @param n Modulus $N$.
/// @return `Some(r)` where $r$ is the true smallest positive order with $a^r \equiv 1 \pmod N$.
fn extract_order_from_peak(peak: usize, q_mod: usize, base_a: usize, n: usize) -> Option<usize> {
    let convergents = continued_fraction_convergents(peak, q_mod, n);
    let mut best: Option<usize> = None;
    for (_, q_cand) in convergents {
        if q_cand == 0 {
            continue;
        }
        for mult in 1..=4 {
            let r_try = q_cand * mult;
            if r_try > 0 && r_try < n && mod_pow(base_a, r_try, n) == 1 {
                best = Some(best.map_or(r_try, |cur| cur.min(r_try)));
            }
        }
    }
    best
}

/// Builds the exact permutation unitary matrix for controlled modular multiplication on `[work_0..work_{m-1}, ctrl]`.
///
/// Acts as identity when `ctrl == 0` or `y >= n`, and maps `|y, 1> -> |(y * multiplier) % n, 1>`
/// when `y < n`. Because `gcd(multiplier, n) == 1`, this is an exact permutation matrix (unitary).
///
/// @param work_qubits Width $m$ of work register.
/// @param n Modulus $N$.
/// @param multiplier Modular factor $a^{2^k} \bmod N$.
/// @return Row-major `Amplitude` vector of size $2^{m+1} \times 2^{m+1}$.
fn build_controlled_mod_mul_matrix(
    work_qubits: usize,
    n: usize,
    multiplier: usize,
) -> Vec<Amplitude> {
    let work_dim = 1usize << work_qubits;
    let total_dim = work_dim * 2;
    let mut entries = vec![Amplitude::new(0.0, 0.0); total_dim * total_dim];

    // Control bit is MSB (index work_qubits): states [0..work_dim) have ctrl=0, [work_dim..2*work_dim) have ctrl=1.
    for y in 0..work_dim {
        // ctrl == 0: identity
        entries[y * total_dim + y] = Amplitude::new(1.0, 0.0);
        // ctrl == 1: modular multiplication on 0..n, identity on n..work_dim
        let col = work_dim + y;
        let out_y = if y < n { (y * multiplier) % n } else { y };
        let row = work_dim + out_y;
        entries[row * total_dim + col] = Amplitude::new(1.0, 0.0);
    }
    entries
}
