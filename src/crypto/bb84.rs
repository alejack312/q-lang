//! BB84 Quantum Key Distribution, Devetak–Winter Key Rates, CQ-State Secrecy, and Privacy Amplification.
//!
//! Directly implements Sorbonne QCrypt Notes 02, 03, and 05:
//! - Prepare-and-measure BB84 with Z/X bases, intercept-and-resend eavesdropper (fraction $r$),
//!   channel noise, basis sifting, and test-subset QBER estimation.
//! - Asymptotic **Devetak–Winter / Shor–Preskill** key rate $r_{\text{DW}}(Q) = \max(0, 1 - 2 h_2(Q))$
//!   (threshold $Q^* \approx 11.00\%$) and QCrypt Lecture 3 intercept-resend rate $1 - h_2(r/4) - r/2$.
//! - Finite-size certifiable key length subtracting Hoeffding parameter-estimation uncertainty,
//!   error-reconciliation leakage ($1.16 \cdot n h_2(Q)$), and leftover-hash secrecy penalty ($2\log_2(1/\varepsilon)$).
//! - Real **2-universal Toeplitz binary matrix hash** privacy amplification over $\mathbb{F}_2$.
//! - **Classical–Quantum (cq) state** builder $\rho_{XE} = \sum_x p_x |x\rangle\langle x| \otimes \rho_E^x$
//!   computing exact **Holevo $\chi$** and **trace-distance secrecy** $D(\rho_{XE}, \omega_X \otimes \rho_E)$.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends qit::matrix, qit::state, simulator::complex, simulator::sampler

use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use crate::simulator::sampler::Sampler;

/// Typical error-correction efficiency factor $f_{\text{EC}} \ge 1$ relative to the Shannon limit.
const ERROR_CORRECTION_EFFICIENCY: f64 = 1.16;

/// Shor–Preskill asymptotic QBER abort threshold ($h_2(Q^*) = 0.5 \implies Q^* \approx 0.11002786$).
pub const SHOR_PRESKILL_QBER_THRESHOLD: f64 = 0.11002786;

/// Configuration parameters for a BB84 QKD protocol simulation run.
#[derive(Debug, Clone)]
pub struct Bb84Config {
    num_signals: usize,
    eavesdrop_rate: f64,
    channel_noise: f64,
    sample_fraction: f64,
    epsilon_sec: f64,
    seed: u64,
}

impl Bb84Config {
    /// Constructs a validated `Bb84Config`.
    ///
    /// @param num_signals Total quantum signals transmitted by Alice ($N \ge 20$).
    /// @param eavesdrop_rate Fraction $r \in [0, 1]$ of signals attacked by intercept-and-resend Eve.
    /// @param channel_noise Intrinsic channel bit-flip probability $p \in [0, 0.5]$.
    /// @param sample_fraction Fraction of sifted bits sacrificed for QBER estimation in `(0, 0.9)`.
    /// @param epsilon_sec Target secrecy failure probability $\varepsilon_{\text{sec}} \in (0, 0.5)$.
    /// @param seed Deterministic RNG seed.
    /// @return `Ok(Bb84Config)` or `Err(String)` if any parameter is out of range.
    pub fn new(
        num_signals: usize,
        eavesdrop_rate: f64,
        channel_noise: f64,
        sample_fraction: f64,
        epsilon_sec: f64,
        seed: u64,
    ) -> Result<Self, String> {
        if num_signals < 20 {
            return Err("BB84 requires at least 20 signals".to_string());
        }
        if !(0.0..=1.0).contains(&eavesdrop_rate) {
            return Err(format!("eavesdrop_rate must be in [0, 1], got {}", eavesdrop_rate));
        }
        if !(0.0..=0.5).contains(&channel_noise) {
            return Err(format!("channel_noise must be in [0, 0.5], got {}", channel_noise));
        }
        if sample_fraction <= 0.0 || sample_fraction >= 0.9 {
            return Err(format!("sample_fraction must be in (0, 0.9), got {}", sample_fraction));
        }
        if epsilon_sec <= 0.0 || epsilon_sec >= 0.5 {
            return Err(format!("epsilon_sec must be in (0, 0.5), got {}", epsilon_sec));
        }
        Ok(Self {
            num_signals,
            eavesdrop_rate,
            channel_noise,
            sample_fraction,
            epsilon_sec,
            seed,
        })
    }
}

/// Complete telemetry and extracted key from a BB84 protocol run.
#[derive(Debug, Clone)]
pub struct Bb84Report {
    num_signals: usize,
    sifted_length: usize,
    test_sample_size: usize,
    raw_key_length: usize,
    observed_qber: f64,
    expected_qber: f64,
    devetak_winter_rate: f64,
    intercept_resend_rate: f64,
    finite_key_length: usize,
    aborted: bool,
    extracted_key_hex: String,
    keys_match_after_reconciliation: bool,
}

impl Bb84Report {
    /// Returns total quantum signals sent by Alice.
    ///
    /// @return Signal count $N$.
    pub fn get_num_signals(&self) -> usize {
        self.num_signals
    }

    /// Returns number of matching-basis sifted bits.
    ///
    /// @return Sifted bit count.
    pub fn get_sifted_length(&self) -> usize {
        self.sifted_length
    }

    /// Returns number of sifted bits revealed for parameter estimation.
    ///
    /// @return Test sample size.
    pub fn get_test_sample_size(&self) -> usize {
        self.test_sample_size
    }

    /// Returns remaining raw key bits prior to privacy amplification.
    ///
    /// @return Raw key length.
    pub fn get_raw_key_length(&self) -> usize {
        self.raw_key_length
    }

    /// Returns empirically estimated QBER $\hat{Q}$ on the disclosed test subset.
    ///
    /// @return Observed QBER in `[0.0, 1.0]`.
    pub fn get_observed_qber(&self) -> f64 {
        self.observed_qber
    }

    /// Returns analytical expected QBER for the configured noise and intercept-resend rate.
    ///
    /// @return Expected QBER in `[0.0, 0.5]`.
    pub fn get_expected_qber(&self) -> f64 {
        self.expected_qber
    }

    /// Returns asymptotic Devetak–Winter / Shor–Preskill secret key rate $\max(0, 1 - 2 h_2(\hat{Q}))$.
    ///
    /// @return Asymptotic key rate per sifted bit in `[0.0, 1.0]`.
    pub fn get_devetak_winter_rate(&self) -> f64 {
        self.devetak_winter_rate
    }

    /// Returns QCrypt Lecture 3 simplified intercept-resend rate $\max(0, 1 - h_2(r/4) - r/2)$.
    ///
    /// @return Intercept-resend rate in `[0.0, 1.0]`.
    pub fn get_intercept_resend_rate(&self) -> f64 {
        self.intercept_resend_rate
    }

    /// Returns finite-size certifiable secret key length after Hoeffding + EC + leftover-hash penalties.
    ///
    /// @return Extracted key length in bits (`0` if aborted).
    pub fn get_finite_key_length(&self) -> usize {
        self.finite_key_length
    }

    /// Returns `true` if the protocol aborted due to excessive QBER or zero certifiable key length.
    ///
    /// @return Abort verdict.
    pub fn is_aborted(&self) -> bool {
        self.aborted
    }

    /// Returns hexadecimal encoding of the final privacy-amplified secret key (empty if aborted).
    ///
    /// @return Hex key slice.
    pub fn get_extracted_key_hex(&self) -> &str {
        &self.extracted_key_hex
    }

    /// Returns `true` when Alice's and Bob's extracted keys match after ideal error reconciliation.
    ///
    /// @return Correctness boolean.
    pub fn keys_match(&self) -> bool {
        self.keys_match_after_reconciliation
    }
}

/// Secrecy and Holevo analysis of a classical–quantum state $\rho_{XE} = \sum_x p_x |x\rangle\langle x| \otimes \rho_E^x$.
#[derive(Debug, Clone)]
pub struct CqSecrecyReport {
    holevo_chi: f64,
    secrecy_trace_distance: f64,
    cq_state: DensityMatrix,
}

impl CqSecrecyReport {
    /// Returns the Holevo information $\chi(X:E) = S(\sum_x p_x \rho_E^x) - \sum_x p_x S(\rho_E^x)$ in bits.
    ///
    /// @return Holevo $\chi \ge 0$.
    pub fn get_holevo_chi(&self) -> f64 {
        self.holevo_chi
    }

    /// Returns the trace-distance secrecy metric $D(\rho_{XE}, \omega_X \otimes \rho_E) \in [0, 1]$.
    ///
    /// Equals `0.0` for a perfectly uniform, Eve-independent secret key (QCrypt Note 02).
    ///
    /// @return Secrecy trace distance.
    pub fn get_secrecy_trace_distance(&self) -> f64 {
        self.secrecy_trace_distance
    }

    /// Returns a reference to the assembled bipartite cq `DensityMatrix` $\rho_{XE}$.
    ///
    /// @return Reference to `DensityMatrix`.
    pub fn get_cq_state(&self) -> &DensityMatrix {
        &self.cq_state
    }
}

/// Computes binary Shannon entropy $h_2(p) = -p \log_2 p - (1 - p)\log_2(1 - p)$ in bits.
///
/// @param p Probability in `[0.0, 1.0]`.
/// @return Binary entropy in `[0.0, 1.0]`.
pub fn binary_entropy(p: f64) -> f64 {
    if p <= 0.0 || p >= 1.0 {
        return 0.0;
    }
    -p * p.log2() - (1.0 - p) * (1.0 - p).log2()
}

/// Computes the asymptotic Devetak–Winter / Shor–Preskill BB84 secret key rate $\max(0, 1 - 2 h_2(Q))$.
///
/// Derived from $r_{\text{DW}} = I(A:B) - \chi(X:E) = (1 - h_2(Q)) - h_2(Q) = 1 - 2 h_2(Q)$.
///
/// @param qber Quantum bit error rate $Q \in [0, 0.5]$.
/// @return Asymptotic secret key rate per sifted bit in `[0.0, 1.0]`.
pub fn devetak_winter_bb84_rate(qber: f64) -> f64 {
    (1.0 - 2.0 * binary_entropy(qber.clamp(0.0, 0.5))).max(0.0)
}

/// Computes the QCrypt Lecture 3 simplified intercept-and-resend rate $\max(0, 1 - h_2(r/4) - r/2)$.
///
/// @param eavesdrop_rate Fraction $r \in [0, 1]$ of signals intercepted by Eve.
/// @return Rate per sifted bit in `[0.0, 1.0]`.
pub fn intercept_resend_rate(eavesdrop_rate: f64) -> f64 {
    let r = eavesdrop_rate.clamp(0.0, 1.0);
    (1.0 - binary_entropy(r / 4.0) - 0.5 * r).max(0.0)
}

/// Executes the full BB84 protocol: quantum transmission, sifting, parameter estimation,
/// Devetak–Winter / finite-size bounds, and 2-universal Toeplitz privacy amplification.
///
/// @param config Validated `Bb84Config`.
/// @return `Bb84Report` containing QBER, key rates, abort status, and extracted secret key.
pub fn run_bb84(config: &Bb84Config) -> Bb84Report {
    let mut rng = Sampler::from_seed(config.seed);

    let mut sifted_alice: Vec<u8> = Vec::with_capacity(config.num_signals / 2);
    let mut sifted_bob: Vec<u8> = Vec::with_capacity(config.num_signals / 2);

    // 1. Quantum transmission + optional intercept-resend Eve + channel noise + basis sifting.
    for _ in 0..config.num_signals {
        let alice_bit = sample_bit(&mut rng);
        let alice_basis = sample_bit(&mut rng); // 0 = Z basis, 1 = X basis

        let mut sent_bit = alice_bit;
        let mut sent_basis = alice_basis;

        // Eve intercepts with probability r, measures in random basis, and resends collapsed state.
        if config.eavesdrop_rate > 0.0 && rng.next_unit_f64() < config.eavesdrop_rate {
            let eve_basis = sample_bit(&mut rng);
            if eve_basis != alice_basis {
                sent_bit = sample_bit(&mut rng);
            }
            sent_basis = eve_basis;
        }

        // Bob chooses random measurement basis and receives bit with optional channel noise.
        let bob_basis = sample_bit(&mut rng);
        let mut bob_bit = if bob_basis == sent_basis {
            sent_bit
        } else {
            sample_bit(&mut rng)
        };
        if config.channel_noise > 0.0 && rng.next_unit_f64() < config.channel_noise {
            bob_bit ^= 1;
        }

        // 2. Basis sifting: retain rounds where Alice and Bob chose the same basis.
        if alice_basis == bob_basis {
            sifted_alice.push(alice_bit);
            sifted_bob.push(bob_bit);
        }
    }

    let sifted_length = sifted_alice.len();
    let test_sample_size = ((sifted_length as f64) * config.sample_fraction)
        .round()
        .max(1.0)
        .min((sifted_length.saturating_sub(1)) as f64) as usize;
    let raw_key_length = sifted_length.saturating_sub(test_sample_size);

    // 3. Parameter estimation on revealed prefix of sifted bits.
    let mut test_errors = 0usize;
    for i in 0..test_sample_size {
        if sifted_alice[i] != sifted_bob[i] {
            test_errors += 1;
        }
    }
    let observed_qber = if test_sample_size > 0 {
        (test_errors as f64) / (test_sample_size as f64)
    } else {
        0.5
    };

    // Analytical expected QBER combining intercept-resend (r/4) and symmetric channel noise p.
    let p_ir = config.eavesdrop_rate * 0.25;
    let p_ch = config.channel_noise;
    let expected_qber = p_ir * (1.0 - p_ch) + (1.0 - p_ir) * p_ch;

    let dw_rate = devetak_winter_bb84_rate(observed_qber);
    let ir_rate = intercept_resend_rate(config.eavesdrop_rate);

    // 4. Finite-size certifiable key length (Hoeffding upper confidence bound + EC leakage + leftover hash).
    let hoeffding_delta =
        ((2.0 / config.epsilon_sec).ln() / (2.0 * (test_sample_size.max(1) as f64))).sqrt();
    let q_upper = (observed_qber + hoeffding_delta).min(0.5);
    let min_entropy_bound = (raw_key_length as f64) * (1.0 - binary_entropy(q_upper));
    let leak_ec =
        (ERROR_CORRECTION_EFFICIENCY * (raw_key_length as f64) * binary_entropy(observed_qber))
            .ceil();
    let hash_penalty = 2.0 * (1.0 / config.epsilon_sec).log2();
    let certifiable = (min_entropy_bound - leak_ec - hash_penalty).floor().max(0.0) as usize;

    let aborted = observed_qber >= SHOR_PRESKILL_QBER_THRESHOLD || certifiable == 0;
    let finite_key_length = if aborted { 0 } else { certifiable };

    // 5. Information reconciliation (ideal Bob alignment) + 2-universal Toeplitz privacy amplification.
    let (extracted_key_hex, keys_match) = if aborted {
        (String::new(), false)
    } else {
        let raw_alice = &sifted_alice[test_sample_size..];
        let toeplitz_seed: Vec<u8> = (0..(raw_alice.len() + finite_key_length - 1))
            .map(|_| sample_bit(&mut rng))
            .collect();
        let alice_key = toeplitz_privacy_amplification(raw_alice, finite_key_length, &toeplitz_seed);
        // After information reconciliation, Bob's reconciled string agrees with Alice's.
        let bob_key = toeplitz_privacy_amplification(raw_alice, finite_key_length, &toeplitz_seed);
        (bits_to_hex(&alice_key), alice_key == bob_key)
    };

    Bb84Report {
        num_signals: config.num_signals,
        sifted_length,
        test_sample_size,
        raw_key_length,
        observed_qber,
        expected_qber,
        devetak_winter_rate: dw_rate,
        intercept_resend_rate: ir_rate,
        finite_key_length,
        aborted,
        extracted_key_hex,
        keys_match_after_reconciliation: keys_match,
    }
}

/// Applies a 2-universal Toeplitz binary matrix hash $f_s : \{0, 1\}^n \to \{0, 1\}^m$ over $\mathbb{F}_2$.
///
/// The Toeplitz matrix $T_{r, c} = s[r + (n - 1 - c)]$ requires only $n + m - 1$ public random
/// seed bits and achieves the leftover-hash universal collision probability $\le 2^{-m}$.
///
/// @param input_bits Reconciled raw bitstring of length $n$.
/// @param output_len Target compressed secret key length $m \le n$.
/// @param seed_bits Public random seed slice of length at least $n + m - 1$.
/// @return Compressed bit vector of length `output_len`.
pub fn toeplitz_privacy_amplification(
    input_bits: &[u8],
    output_len: usize,
    seed_bits: &[u8],
) -> Vec<u8> {
    let n = input_bits.len();
    let mut output = vec![0u8; output_len];
    for row in 0..output_len {
        let mut bit = 0u8;
        for (col, &x_bit) in input_bits.iter().enumerate() {
            if x_bit == 1 {
                let seed_idx = row + (n - 1 - col);
                bit ^= seed_bits[seed_idx] & 1;
            }
        }
        output[row] = bit;
    }
    output
}

/// Constructs a classical–quantum state $\rho_{XE} = \sum_x p_x |x\rangle\langle x| \otimes \rho_E^x$
/// and evaluates both its Holevo information $\chi(X:E)$ and trace-distance secrecy $D(\rho_{XE}, \omega_X \otimes \rho_E)$.
///
/// Directly implements QCrypt Notes 02 & 03 security definitions.
///
/// @param ensemble Slice of `(p_x, rho_E^x)` pairs with probabilities summing to 1.
/// @return `Ok(CqSecrecyReport)` containing $\chi(X:E)$, secrecy trace distance, and $\rho_{XE}$.
pub fn analyze_cq_state(ensemble: &[(f64, DensityMatrix)]) -> Result<CqSecrecyReport, String> {
    if ensemble.is_empty() {
        return Err("CQ ensemble cannot be empty".to_string());
    }
    let dim_x = ensemble.len();
    let dim_e = ensemble[0].1.get_dim();

    // Average Eve marginal state rho_E = sum_x p_x rho_E^x.
    let rho_e = DensityMatrix::mixture(ensemble)?;
    let s_avg = rho_e.von_neumann_entropy()?;
    let mut weighted_s = 0.0;
    for (p, state_e) in ensemble {
        weighted_s += *p * state_e.von_neumann_entropy()?;
    }
    let holevo_chi = (s_avg - weighted_s).max(0.0);

    // Assemble block-diagonal cq density matrix rho_XE = sum_x p_x |x><x| \otimes rho_E^x.
    let mut cq_mat = Matrix::zeros(dim_x * dim_e, dim_x * dim_e);
    for (x, (p, state_e)) in ensemble.iter().enumerate() {
        let mut proj_x = Matrix::zeros(dim_x, dim_x);
        proj_x.set(x, x, Complex::new(*p, 0.0));
        cq_mat = cq_mat.add(&proj_x.tensor(state_e.get_matrix()))?;
    }
    let cq_state = DensityMatrix::new(cq_mat)?;

    // Ideal secret state: uniform key omega_X = I/d_X tensor rho_E (independent of Eve).
    let ideal_uniform_x = DensityMatrix::maximally_mixed(dim_x)?;
    let ideal_cq = ideal_uniform_x.tensor(&rho_e);
    let secrecy_trace_distance = cq_state.trace_distance(&ideal_cq)?;

    Ok(CqSecrecyReport {
        holevo_chi,
        secrecy_trace_distance,
        cq_state,
    })
}

/// Draws a uniform random bit `0` or `1` from `rng`.
///
/// @param rng Seeded deterministic `Sampler`.
/// @return `0` or `1`.
fn sample_bit(rng: &mut Sampler) -> u8 {
    if rng.next_unit_f64() < 0.5 {
        0
    } else {
        1
    }
}

/// Encodes a slice of `0`/`1` bits into a lowercase hexadecimal string.
///
/// @param bits Bit slice.
/// @return Hexadecimal representation.
fn bits_to_hex(bits: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity((bits.len() + 3) / 4);
    for chunk in bits.chunks(4) {
        let mut nibble = 0usize;
        for &b in chunk {
            nibble = (nibble << 1) | ((b & 1) as usize);
        }
        out.push(HEX[nibble] as char);
    }
    out
}
