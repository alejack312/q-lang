//! Deterministic seeded measurement sampler and structured simulation summaries.
//!
//! Uses a zero-dependency SplitMix64 + Xoshiro256++ PRNG to draw reproducible
//! Born-rule measurement shots from exact marginal probability distributions,
//! producing typed summaries for bitstrings, quantum walks, Grover search, and QPE.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::statevector, std::collections::BTreeMap

use crate::ir::circuit::{Circuit, Readout, ReadoutKind};
use crate::simulator::density::{
    DensityState, MAX_AUTO_ENTROPY_DIM, MAX_DENSITY_SIMULATION_QUBITS,
};
use crate::simulator::statevector::Statevector;
use std::collections::BTreeMap;

/// Default seed used when the caller does not request a custom RNG seed.
pub const DEFAULT_SEED: u64 = 0x5155_414E_5455_4D31;

/// Deterministic Xoshiro256++ pseudo-random number generator seeded via SplitMix64.
pub struct Sampler {
    state: [u64; 4],
}

impl Sampler {
    /// Constructs a new `Sampler` from a 64-bit seed.
    ///
    /// @param seed Deterministic RNG seed.
    /// @return Seeded `Sampler`.
    pub fn from_seed(seed: u64) -> Self {
        let mut sm = seed;
        let mut state = [0u64; 4];
        for slot in &mut state {
            *slot = Self::splitmix64(&mut sm);
        }
        Self { state }
    }

    /// Generates the next uniform `f64` in $[0, 1)$.
    ///
    /// @return Uniform random float in `[0.0, 1.0)`.
    pub fn next_unit_f64(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    /// Samples `shots` discrete outcomes from `probabilities` using inverse-CDF binary search.
    ///
    /// @param probabilities Slice of non-negative probabilities summing to ~1.0.
    /// @param shots Number of independent measurement shots to sample.
    /// @return Sorted map from outcome index to observed shot count.
    pub fn sample_counts(&mut self, probabilities: &[f64], shots: usize) -> BTreeMap<usize, usize> {
        let mut cdf = Vec::with_capacity(probabilities.len());
        let mut running = 0.0f64;
        for &p in probabilities {
            running += p.max(0.0);
            cdf.push(running);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }

        let mut counts = BTreeMap::new();
        for _ in 0..shots {
            let u = self.next_unit_f64();
            let outcome = cdf.partition_point(|&cum| cum <= u).min(probabilities.len().saturating_sub(1));
            *counts.entry(outcome).or_insert(0) += 1;
        }
        counts
    }

    /// Advances Xoshiro256++ internal state and returns a 64-bit pseudo-random word.
    ///
    /// @return Next `u64` random word.
    fn next_u64(&mut self) -> u64 {
        let result = self.state[0]
            .wrapping_add(self.state[3])
            .rotate_left(23)
            .wrapping_add(self.state[0]);
        let t = self.state[1] << 17;
        self.state[2] ^= self.state[0];
        self.state[3] ^= self.state[1];
        self.state[1] ^= self.state[2];
        self.state[0] ^= self.state[3];
        self.state[2] ^= t;
        self.state[3] = self.state[3].rotate_left(45);
        result
    }

    /// SplitMix64 mixing step used solely to expand a 64-bit seed into 256 bits of state.
    ///
    /// @param state Mutable seed accumulator.
    /// @return Mixed 64-bit output.
    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
}

/// Structured evaluation outcome for a single `Readout` inside a simulated `Circuit`.
#[derive(Debug, Clone)]
pub struct ReadoutOutcome {
    name: String,
    kind: ReadoutKind,
    num_qubits: usize,
    probabilities: Vec<f64>,
    counts: BTreeMap<usize, usize>,
    most_likely_state: usize,
    most_likely_probability: f64,
    marked_success_probability: Option<f64>,
    estimated_phase: Option<f64>,
}

impl ReadoutOutcome {
    /// Returns the readout variable or label name.
    ///
    /// @return Name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the semantic readout kind.
    ///
    /// @return Reference to `ReadoutKind`.
    pub fn get_kind(&self) -> &ReadoutKind {
        &self.kind
    }

    /// Returns the number of measured qubits in this readout.
    ///
    /// @return Qubit width.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the exact Born-rule probability vector over computational basis states.
    ///
    /// @return Slice of probabilities indexed by integer basis state.
    pub fn get_probabilities(&self) -> &[f64] {
        &self.probabilities
    }

    /// Returns the sampled shot histogram keyed by basis state index.
    ///
    /// @return Reference to sorted `BTreeMap<usize, usize>`.
    pub fn get_counts(&self) -> &BTreeMap<usize, usize> {
        &self.counts
    }

    /// Returns the basis state index with the highest exact probability.
    ///
    /// @return Basis integer index.
    pub fn get_most_likely_state(&self) -> usize {
        self.most_likely_state
    }

    /// Returns the exact probability of the most likely basis state.
    ///
    /// @return Probability in `[0.0, 1.0]`.
    pub fn get_most_likely_probability(&self) -> f64 {
        self.most_likely_probability
    }

    /// Returns the combined exact probability of hitting any marked vertex/item, if applicable.
    ///
    /// @return `Some(prob)` for quantum walk and Grover readouts, `None` otherwise.
    pub fn get_marked_success_probability(&self) -> Option<f64> {
        self.marked_success_probability
    }

    /// Returns the most-likely decoded eigenphase $\hat{\phi} \in [0, 1)$ for QPE readouts.
    ///
    /// @return `Some(phase)` for `PhaseEstimation` readouts, `None` otherwise.
    pub fn get_estimated_phase(&self) -> Option<f64> {
        self.estimated_phase
    }

    /// Formats a readout outcome index as a bitstring or POVM outcome label (`E_k`).
    ///
    /// @param value Basis or POVM outcome index.
    /// @return Binary bitstring (e.g., `"0100"`) or POVM label (e.g., `"E_2"`).
    pub fn format_bitstring(&self, value: usize) -> String {
        if matches!(self.kind, ReadoutKind::Povm { .. }) {
            return format!("E_{}", value);
        }
        let mut s = String::with_capacity(self.num_qubits);
        for bit in (0..self.num_qubits).rev() {
            s.push(if ((value >> bit) & 1) != 0 { '1' } else { '0' });
        }
        s
    }
}

/// Complete simulation report for a compiled `Circuit` (pure statevector, dynamic, or noisy density matrix).
#[derive(Debug, Clone)]
pub struct SimulationReport {
    num_qubits: usize,
    gate_count: usize,
    depth: usize,
    shots: usize,
    seed: u64,
    norm_squared: f64,
    is_noisy: bool,
    is_dynamic: bool,
    purity: f64,
    von_neumann_entropy: Option<f64>,
    outcomes: Vec<ReadoutOutcome>,
}

impl SimulationReport {
    /// Returns total simulated qubits.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns total executed gates.
    ///
    /// @return Gate count.
    pub fn get_gate_count(&self) -> usize {
        self.gate_count
    }

    /// Returns circuit depth in gate layers.
    ///
    /// @return Circuit depth.
    pub fn get_depth(&self) -> usize {
        self.depth
    }

    /// Returns number of sampled measurement shots.
    ///
    /// @return Shot count.
    pub fn get_shots(&self) -> usize {
        self.shots
    }

    /// Returns RNG seed used for shot sampling.
    ///
    /// @return 64-bit seed.
    pub fn get_seed(&self) -> u64 {
        self.seed
    }

    /// Returns final statevector norm squared (or density-matrix trace for noisy circuits).
    ///
    /// @return Norm squared / trace (1.0 for valid CPTP/unitary evolution).
    pub fn get_norm_squared(&self) -> f64 {
        self.norm_squared
    }

    /// Returns `true` if the circuit was simulated on the density-matrix open-system backend.
    ///
    /// @return Whether open-system density-matrix simulation was used.
    pub fn is_noisy(&self) -> bool {
        self.is_noisy
    }

    /// Returns `true` if the circuit contains mid-circuit measurement, reset, or runtime classical feedback.
    ///
    /// @return Whether dynamic mid-circuit feedback was executed.
    pub fn is_dynamic(&self) -> bool {
        self.is_dynamic
    }

    /// Returns final quantum state purity $\operatorname{Tr}(\rho^2) \in [1/d, 1]$ ($1.0$ for pure states).
    ///
    /// @return Purity scalar.
    pub fn get_purity(&self) -> f64 {
        self.purity
    }

    /// Returns final von Neumann entropy $S(\rho)$ in bits ($0.0$ for pure states, `None` if dim > 64).
    ///
    /// @return Optional entropy in bits.
    pub fn get_von_neumann_entropy(&self) -> Option<f64> {
        self.von_neumann_entropy
    }

    /// Returns immutable slice of all evaluated readout outcomes.
    ///
    /// @return Slice of `ReadoutOutcome`.
    pub fn get_outcomes(&self) -> &[ReadoutOutcome] {
        &self.outcomes
    }

    /// Serializes this simulation report into a compact JSON string for CLI/TypeScript SDK interop.
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        let entropy_json = match self.von_neumann_entropy {
            Some(s) => format!("{:.10}", s),
            None => "null".to_string(),
        };
        let mut out = String::from("{");
        out.push_str(&format!(
            "\"numQubits\":{},\"gateCount\":{},\"depth\":{},\"shots\":{},\"seed\":{},\"normSquared\":{:.12},\"isNoisy\":{},\"isDynamic\":{},\"purity\":{:.12},\"vonNeumannEntropy\":{},\"outcomes\":[",
            self.num_qubits,
            self.gate_count,
            self.depth,
            self.shots,
            self.seed,
            self.norm_squared,
            self.is_noisy,
            self.is_dynamic,
            self.purity,
            entropy_json
        ));
        for (idx, outcome) in self.outcomes.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format_outcome_json(outcome));
        }
        out.push_str("]}");
        out
    }
}

/// Executes `circuit` on either the pure `Statevector` or noisy `DensityState` simulator and samples every `Readout`.
///
/// @param circuit Core Quantum IR `Circuit`.
/// @param shots Number of measurement shots per readout.
/// @param seed Deterministic RNG seed.
/// @return `Ok(SimulationReport)` or `Err(String)` on simulation failure.
pub fn run_simulation(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<SimulationReport, String> {
    if circuit.is_parametric() {
        return Err(
            "SimulationError: cannot simulate unbound parametric circuit; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                .to_string(),
        );
    }
    let mut sampler = Sampler::from_seed(seed);
    let mut outcomes = Vec::with_capacity(circuit.get_readouts().len());
    let is_dynamic = circuit.is_dynamic();
    let is_noisy = circuit.is_noisy();

    if is_dynamic && !is_noisy && circuit.get_num_qubits() > MAX_DENSITY_SIMULATION_QUBITS {
        let trajectory = Statevector::simulate_dynamic_shots(circuit, shots, seed)?;
        for (idx, readout) in circuit.get_readouts().iter().enumerate() {
            let probs = trajectory.get_readout_probabilities(idx);
            let counts = trajectory
                .get_readout_counts()
                .get(idx)
                .cloned()
                .unwrap_or_default();
            outcomes.push(build_readout_outcome_with_counts(readout, probs, counts));
        }
        return Ok(SimulationReport {
            num_qubits: circuit.get_num_qubits(),
            gate_count: circuit.get_gates().len(),
            depth: circuit.compute_depth(),
            shots,
            seed,
            norm_squared: 1.0,
            is_noisy: false,
            is_dynamic: true,
            purity: 1.0,
            von_neumann_entropy: None,
            outcomes,
        });
    }

    if is_noisy || is_dynamic {
        let rho = DensityState::simulate(circuit)?;
        for readout in circuit.get_readouts() {
            let probs = match readout.get_kind() {
                ReadoutKind::Povm {
                    dimension, effects, ..
                } => rho.get_povm_probabilities(readout.get_qubits(), *dimension, effects)?,
                _ => rho.get_marginal_probabilities(readout.get_qubits()),
            };
            outcomes.push(build_readout_outcome(readout, probs, shots, &mut sampler));
        }
        let entropy = if rho.get_dim() <= MAX_AUTO_ENTROPY_DIM {
            Some(rho.get_von_neumann_entropy()?)
        } else {
            None
        };
        return Ok(SimulationReport {
            num_qubits: circuit.get_num_qubits(),
            gate_count: circuit.get_gates().len(),
            depth: circuit.compute_depth(),
            shots,
            seed,
            norm_squared: rho.get_trace(),
            is_noisy,
            is_dynamic,
            purity: rho.get_purity(),
            von_neumann_entropy: entropy,
            outcomes,
        });
    }

    let state = Statevector::simulate(circuit)?;
    for readout in circuit.get_readouts() {
        let probs = match readout.get_kind() {
            ReadoutKind::Povm {
                dimension, effects, ..
            } => state.get_povm_probabilities(readout.get_qubits(), *dimension, effects)?,
            _ => state.get_marginal_probabilities(readout.get_qubits()),
        };
        outcomes.push(build_readout_outcome(readout, probs, shots, &mut sampler));
    }

    Ok(SimulationReport {
        num_qubits: circuit.get_num_qubits(),
        gate_count: circuit.get_gates().len(),
        depth: circuit.compute_depth(),
        shots,
        seed,
        norm_squared: state.get_norm_squared(),
        is_noisy: false,
        is_dynamic: false,
        purity: 1.0,
        von_neumann_entropy: Some(0.0),
        outcomes,
    })
}

/// Evaluates sampled counts and domain metrics from exact Born-rule probabilities for one `Readout`.
///
/// @param readout Measurement descriptor.
/// @param probabilities Exact Born-rule probability vector.
/// @param shots Shot count to sample.
/// @param sampler Seeded random sampler.
/// @return Populated `ReadoutOutcome`.
fn build_readout_outcome(
    readout: &Readout,
    probabilities: Vec<f64>,
    shots: usize,
    sampler: &mut Sampler,
) -> ReadoutOutcome {
    let counts = sampler.sample_counts(&probabilities, shots);
    build_readout_outcome_with_counts(readout, probabilities, counts)
}

/// Constructs a `ReadoutOutcome` from precomputed probability and shot-count histograms.
///
/// @param readout Measurement descriptor.
/// @param probabilities Exact or empirical outcome probabilities.
/// @param counts Observed shot histogram keyed by outcome index.
/// @return Populated `ReadoutOutcome`.
fn build_readout_outcome_with_counts(
    readout: &Readout,
    probabilities: Vec<f64>,
    counts: BTreeMap<usize, usize>,
) -> ReadoutOutcome {

    let (most_likely_state, most_likely_probability) = probabilities
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map(|(idx, &p)| (idx, p))
        .unwrap_or((0, 0.0));

    let marked_success_probability = match readout.get_kind() {
        ReadoutKind::GraphWalk {
            marked_vertices, ..
        } => Some(
            marked_vertices
                .iter()
                .filter_map(|&v| probabilities.get(v))
                .sum(),
        ),
        ReadoutKind::QuantumSearch { marked_indices, .. } => Some(
            marked_indices
                .iter()
                .filter_map(|&i| probabilities.get(i))
                .sum(),
        ),
        _ => None,
    };

    let estimated_phase = match readout.get_kind() {
        ReadoutKind::PhaseEstimation {
            precision_qubits, ..
        } => {
            let denom = (1usize << precision_qubits) as f64;
            Some((most_likely_state as f64) / denom)
        }
        _ => None,
    };

    ReadoutOutcome {
        name: readout.get_name().to_string(),
        kind: readout.get_kind().clone(),
        num_qubits: readout.get_qubits().len(),
        probabilities,
        counts,
        most_likely_state,
        most_likely_probability,
        marked_success_probability,
        estimated_phase,
    }
}

/// Formats a single `ReadoutOutcome` as a JSON object string.
///
/// @param outcome Readout outcome to serialize.
/// @return JSON object string.
fn format_outcome_json(outcome: &ReadoutOutcome) -> String {
    let kind_label = match outcome.get_kind() {
        ReadoutKind::Bitstring => "bitstring",
        ReadoutKind::GraphWalk { .. } => "graph_walk",
        ReadoutKind::QuantumSearch { .. } => "quantum_search",
        ReadoutKind::PhaseEstimation { .. } => "phase_estimation",
        ReadoutKind::Povm { .. } => "povm",
    };

    let probs: Vec<String> = outcome
        .get_probabilities()
        .iter()
        .map(|p| format!("{:.8}", p))
        .collect();

    let counts: Vec<String> = outcome
        .get_counts()
        .iter()
        .map(|(k, v)| format!("\"{}\":{}", k, v))
        .collect();

    let marked_json = match outcome.get_marked_success_probability() {
        Some(p) => format!("{:.8}", p),
        None => "null".to_string(),
    };

    let phase_json = match outcome.get_estimated_phase() {
        Some(phi) => format!("{:.8}", phi),
        None => "null".to_string(),
    };

    format!(
        "{{\"name\":\"{}\",\"kind\":\"{}\",\"numQubits\":{},\"mostLikelyState\":{},\"mostLikelyBitstring\":\"{}\",\"mostLikelyProbability\":{:.8},\"markedSuccessProbability\":{},\"estimatedPhase\":{},\"probabilities\":[{}],\"counts\":{{{}}}}}",
        escape_json(outcome.get_name()),
        kind_label,
        outcome.get_num_qubits(),
        outcome.get_most_likely_state(),
        outcome.format_bitstring(outcome.get_most_likely_state()),
        outcome.get_most_likely_probability(),
        marked_json,
        phase_json,
        probs.join(","),
        counts.join(",")
    )
}

/// Escapes special JSON characters in a string literal.
///
/// @param input Raw string slice.
/// @return Escaped string safe for double-quoted JSON fields.
fn escape_json(input: &str) -> String {
    let mut escaped = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '"' => escaped.push_str("\\\""),
            '\\' => escaped.push_str("\\\\"),
            '\n' => escaped.push_str("\\n"),
            '\t' => escaped.push_str("\\t"),
            other => escaped.push(other),
        }
    }
    escaped
}
