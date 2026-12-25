//! High-performance contiguous statevector simulator and differential verifier.
//!
//! Simulates any Core Quantum IR `Circuit` in $O(2^n)$ memory using cache-friendly
//! bit-stride loops over a flat `Vec<Complex>` buffer. Also provides a global-phase-invariant
//! fidelity verifier proving that compiler optimization passes preserve exact quantum semantics.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::complex, std::f64::consts::FRAC_1_SQRT_2

use crate::ir::circuit::{Amplitude, Circuit, Gate, Op, QubitId, ReadoutKind};
use crate::qit::matrix::Matrix;
use crate::simulator::complex::Complex;
use crate::simulator::density::{
    build_qubit_mask, evaluate_povm_on_reduced, scatter_big_endian, DensityState,
};
use crate::simulator::sampler::Sampler;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Default safety cap on simulated qubit count (22 qubits = 64 MiB contiguous RAM).
pub const MAX_SIMULATION_QUBITS: usize = 22;

/// Empirical summary produced by per-shot projective trajectory simulation of a dynamic circuit.
#[derive(Debug, Clone)]
pub struct DynamicTrajectorySummary {
    shots: usize,
    cbit_counts: BTreeMap<Vec<u8>, usize>,
    readout_counts: Vec<BTreeMap<usize, usize>>,
    readout_dims: Vec<usize>,
}

impl DynamicTrajectorySummary {
    /// Returns the total number of simulated trajectory shots.
    ///
    /// @return Shot count.
    pub fn get_shots(&self) -> usize {
        self.shots
    }

    /// Returns the empirical histogram over final classical bit assignments (`c[0..k]`).
    ///
    /// @return Reference to map from classical bit vector to observed shot count.
    pub fn get_cbit_counts(&self) -> &BTreeMap<Vec<u8>, usize> {
        &self.cbit_counts
    }

    /// Returns per-readout empirical outcome histograms aligned with `circuit.get_readouts()`.
    ///
    /// @return Slice of readout outcome count maps.
    pub fn get_readout_counts(&self) -> &[BTreeMap<usize, usize>] {
        &self.readout_counts
    }

    /// Computes empirical outcome probabilities for readout `index`.
    ///
    /// @param index Zero-based readout index matching `circuit.get_readouts()`.
    /// @return Vector of empirical probabilities summing to ~1.0.
    pub fn get_readout_probabilities(&self, index: usize) -> Vec<f64> {
        let dim = self.readout_dims.get(index).copied().unwrap_or(0);
        let mut probs = vec![0.0f64; dim];
        if self.shots == 0 {
            return probs;
        }
        let inv = 1.0 / (self.shots as f64);
        if let Some(counts) = self.readout_counts.get(index) {
            for (&outcome, &count) in counts {
                if let Some(slot) = probs.get_mut(outcome) {
                    *slot = (count as f64) * inv;
                }
            }
        }
        probs
    }
}

/// Contiguous $2^n$-dimensional quantum statevector $|\psi\rangle$.
#[derive(Debug, Clone)]
pub struct Statevector {
    num_qubits: usize,
    amplitudes: Vec<Complex>,
}

impl Statevector {
    /// Initializes an `num_qubits` statevector in the computational zero state $|0\dots 0\rangle$.
    ///
    /// @param num_qubits Number of qubits ($0 \le n \le \text{MAX\_SIMULATION\_QUBITS}$).
    /// @return `Ok(Statevector)` or `Err(String)` if `num_qubits` exceeds the memory safety cap.
    pub fn new(num_qubits: usize) -> Result<Self, String> {
        if num_qubits > MAX_SIMULATION_QUBITS {
            return Err(format!(
                "Circuit requires {} qubits, exceeding simulator safety cap of {} qubits ({} MiB)",
                num_qubits,
                MAX_SIMULATION_QUBITS,
                (1usize << MAX_SIMULATION_QUBITS) * 16 / (1024 * 1024)
            ));
        }
        let dim = 1usize << num_qubits;
        let mut amplitudes = vec![Complex::ZERO; dim];
        amplitudes[0] = Complex::ONE;
        Ok(Self {
            num_qubits,
            amplitudes,
        })
    }

    /// Constructs a `Statevector` directly from a precomputed amplitude buffer of length $2^n$.
    ///
    /// @param num_qubits Number of qubits $n$.
    /// @param amplitudes Complex amplitude vector of length $2^n$.
    /// @return `Ok(Statevector)` or `Err(String)` if dimensions mismatch or exceed the cap.
    pub fn from_amplitudes(num_qubits: usize, amplitudes: Vec<Complex>) -> Result<Self, String> {
        if num_qubits > MAX_SIMULATION_QUBITS {
            return Err(format!(
                "Statevector requires {} qubits, exceeding simulator safety cap of {} qubits",
                num_qubits, MAX_SIMULATION_QUBITS
            ));
        }
        let expected = 1usize << num_qubits;
        if amplitudes.len() != expected {
            return Err(format!(
                "Statevector expected {} amplitudes for {} qubits, got {}",
                expected,
                num_qubits,
                amplitudes.len()
            ));
        }
        Ok(Self {
            num_qubits,
            amplitudes,
        })
    }

    /// Simulates every gate of a static unitary `circuit` starting from $|0\dots 0\rangle$.
    ///
    /// @param circuit Core Quantum IR `Circuit` to execute.
    /// @return Final `Statevector` or `Err(String)` if dynamic/noisy or exceeding capacity limits.
    pub fn simulate(circuit: &Circuit) -> Result<Self, String> {
        if circuit.is_parametric() {
            return Err(
                "SimulationError: cannot simulate unbound parametric circuit; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                    .to_string(),
            );
        }
        if circuit.is_dynamic() {
            return Err(
                "Circuit contains dynamic mid-circuit operations; use Statevector::simulate_dynamic_shot(s) or DensityState::simulate"
                    .to_string(),
            );
        }
        let mut state = Self::new(circuit.get_num_qubits())?;
        for gate in circuit.get_gates() {
            state.apply_gate(gate)?;
        }
        Ok(state)
    }

    /// Simulates a single projective quantum trajectory of a dynamic `circuit` using `sampler`.
    ///
    /// @param circuit Core Quantum IR `Circuit` (static or dynamic).
    /// @param sampler Deterministic PRNG used for mid-circuit measurement collapses.
    /// @return `(final_statevector, final_cbits)` tuple or `Err(String)`.
    pub fn simulate_dynamic_shot(
        circuit: &Circuit,
        sampler: &mut Sampler,
    ) -> Result<(Self, Vec<u8>), String> {
        if circuit.is_parametric() {
            return Err(
                "SimulationError: cannot simulate unbound parametric circuit; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                    .to_string(),
            );
        }
        let mut state = Self::new(circuit.get_num_qubits())?;
        let mut cbits = vec![0u8; circuit.get_num_cbits()];
        state.execute_ops(circuit.get_ops(), &mut cbits, sampler)?;
        Ok((state, cbits))
    }

    /// Simulates `shots` independent projective trajectories of `circuit`, accumulating empirical
    /// classical-bit and terminal-readout histograms in $O(2^n)$ memory.
    ///
    /// @param circuit Core Quantum IR `Circuit` (unitary + mid-circuit feedback).
    /// @param shots Number of independent trajectory shots to execute.
    /// @param seed Deterministic RNG seed.
    /// @return `DynamicTrajectorySummary` or `Err(String)` on simulation failure.
    pub fn simulate_dynamic_shots(
        circuit: &Circuit,
        shots: usize,
        seed: u64,
    ) -> Result<DynamicTrajectorySummary, String> {
        let mut sampler = Sampler::from_seed(seed);
        let mut cbit_counts: BTreeMap<Vec<u8>, usize> = BTreeMap::new();
        let readouts = circuit.get_readouts();
        let mut readout_counts: Vec<BTreeMap<usize, usize>> =
            vec![BTreeMap::new(); readouts.len()];
        let readout_dims: Vec<usize> = readouts
            .iter()
            .map(|r| match r.get_kind() {
                ReadoutKind::Povm { effects, .. } => effects.len(),
                _ => 1usize << r.get_qubits().len(),
            })
            .collect();

        for _ in 0..shots {
            let (state, cbits) = Self::simulate_dynamic_shot(circuit, &mut sampler)?;
            *cbit_counts.entry(cbits).or_insert(0) += 1;

            for (idx, readout) in readouts.iter().enumerate() {
                let probs = match readout.get_kind() {
                    ReadoutKind::Povm {
                        dimension, effects, ..
                    } => state.get_povm_probabilities(readout.get_qubits(), *dimension, effects)?,
                    _ => state.get_marginal_probabilities(readout.get_qubits()),
                };
                let sampled = sampler.sample_counts(&probs, 1);
                if let Some((&outcome, _)) = sampled.iter().next() {
                    *readout_counts[idx].entry(outcome).or_insert(0) += 1;
                }
            }
        }

        Ok(DynamicTrajectorySummary {
            shots,
            cbit_counts,
            readout_counts,
            readout_dims,
        })
    }

    /// Performs a projective computational-basis measurement on `qubit`, collapsing and renormalizing `self`.
    ///
    /// @param qubit Target `QubitId` to measure.
    /// @param sampler Deterministic PRNG sampling according to the Born rule.
    /// @return Measured classical bit outcome (`0` or `1`).
    pub fn measure_qubit(&mut self, qubit: QubitId, sampler: &mut Sampler) -> u8 {
        let mask = 1usize << qubit.get_index();
        let mut p0 = 0.0f64;
        let mut p1 = 0.0f64;
        for (idx, amp) in self.amplitudes.iter().enumerate() {
            let prob = amp.norm_sq();
            if (idx & mask) != 0 {
                p1 += prob;
            } else {
                p0 += prob;
            }
        }

        let u = sampler.next_unit_f64();
        let outcome = if p1 <= 1e-15 {
            0u8
        } else if p0 <= 1e-15 {
            1u8
        } else if u < p1 / (p0 + p1) {
            1u8
        } else {
            0u8
        };

        let norm = if outcome == 1 { p1.sqrt() } else { p0.sqrt() };
        let inv_norm = if norm > 0.0 { 1.0 / norm } else { 0.0 };
        let want_set = outcome != 0;
        for (idx, amp) in self.amplitudes.iter_mut().enumerate() {
            if ((idx & mask) != 0) == want_set {
                *amp = Complex::new(amp.get_re() * inv_norm, amp.get_im() * inv_norm);
            } else {
                *amp = Complex::ZERO;
            }
        }
        outcome
    }

    /// Actively resets `qubit` to $|0\rangle$ by projective measurement followed by conditional $X$.
    ///
    /// @param qubit Target `QubitId` to reset.
    /// @param sampler Deterministic PRNG used for projective collapse.
    pub fn reset_qubit(&mut self, qubit: QubitId, sampler: &mut Sampler) {
        let outcome = self.measure_qubit(qubit, sampler);
        if outcome == 1 {
            self.apply_single_qubit(
                qubit,
                [Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
            );
        }
    }

    /// Executes a sequence of structured IR `Op` instructions on one trajectory statevector.
    ///
    /// @param ops Slice of `Op` instructions to execute.
    /// @param cbits Mutable classical bit register indexed by `CBitId`.
    /// @param sampler Deterministic PRNG for mid-circuit collapses.
    /// @return `Ok(())` or `Err(String)` on invalid gate execution.
    pub fn execute_ops(
        &mut self,
        ops: &[Op],
        cbits: &mut [u8],
        sampler: &mut Sampler,
    ) -> Result<(), String> {
        for op in ops {
            match op {
                Op::Gate(gate) => self.apply_gate(gate)?,
                Op::MeasureBit { qubit, target } => {
                    let bit = self.measure_qubit(*qubit, sampler);
                    if let Some(slot) = cbits.get_mut(target.get_index()) {
                        *slot = bit;
                    }
                }
                Op::Reset(qubit) => self.reset_qubit(*qubit, sampler),
                Op::IfBit {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    if condition.evaluate(cbits) {
                        self.execute_ops(then_ops, cbits, sampler)?;
                    } else {
                        self.execute_ops(else_ops, cbits, sampler)?;
                    }
                }
                Op::WhileBit {
                    condition,
                    max_iterations,
                    body,
                } => {
                    let mut iters = 0usize;
                    while condition.evaluate(cbits) && iters < *max_iterations {
                        self.execute_ops(body, cbits, sampler)?;
                        iters += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Returns the number of qubits represented by this statevector.
    ///
    /// @return Qubit count $n$.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns an immutable slice of the $2^n$ complex amplitudes.
    ///
    /// @return Slice of `Complex` amplitudes.
    pub fn get_amplitudes(&self) -> &[Complex] {
        &self.amplitudes
    }

    /// Computes the total squared Euclidean norm $\sum_i |\alpha_i|^2$ (should equal 1.0).
    ///
    /// @return State norm squared.
    pub fn get_norm_squared(&self) -> f64 {
        self.amplitudes.iter().map(|a| a.norm_sq()).sum()
    }

    /// Computes Born-rule marginal probabilities for a specific ordered subset of `qubits`.
    ///
    /// Bit `k` of the returned outcome index corresponds to `qubits[k]` (little-endian).
    ///
    /// @param qubits Ordered slice of qubits to read out.
    /// @return Vector of length $2^{|\text{qubits}|}$ summing to 1.0.
    pub fn get_marginal_probabilities(&self, qubits: &[QubitId]) -> Vec<f64> {
        let out_dim = 1usize << qubits.len();
        let mut probs = vec![0.0f64; out_dim];
        for (basis_idx, amp) in self.amplitudes.iter().enumerate() {
            let p = amp.norm_sq();
            if p == 0.0 {
                continue;
            }
            let mut outcome = 0usize;
            for (bit_pos, q) in qubits.iter().enumerate() {
                if ((basis_idx >> q.get_index()) & 1) != 0 {
                    outcome |= 1usize << bit_pos;
                }
            }
            probs[outcome] += p;
        }
        probs
    }

    /// Evaluates generalized POVM outcome probabilities $p_i = \operatorname{Tr}(\rho_{\text{sub}} M_i)$ on `qubits`.
    ///
    /// Computes only the $2^k \times 2^k$ reduced density matrix of `qubits` (in big-endian tensor order)
    /// without materializing the full $2^n \times 2^n$ density operator.
    ///
    /// @param qubits Ordered target subsystem qubits (`qubits[0]` = MSB).
    /// @param dimension Expected effect dimension $2^{|\text{qubits}|}$.
    /// @param effects Row-major POVM effect buffers.
    /// @return Vector of outcome probabilities summing to $1.0$, or `Err(String)`.
    pub fn get_povm_probabilities(
        &self,
        qubits: &[QubitId],
        dimension: usize,
        effects: &[Vec<Amplitude>],
    ) -> Result<Vec<f64>, String> {
        let sub_dim = 1usize << qubits.len();
        if dimension != sub_dim {
            return Err(format!(
                "POVM dimension mismatch: {} qubits require dimension {}, got {}",
                qubits.len(),
                sub_dim,
                dimension
            ));
        }
        let target_mask = build_qubit_mask(qubits);
        let dim = self.amplitudes.len();
        let mut reduced = Matrix::zeros(sub_dim, sub_dim);
        let mut slice = vec![Complex::ZERO; sub_dim];

        for base in 0..dim {
            if (base & target_mask) != 0 {
                continue;
            }
            for s in 0..sub_dim {
                slice[s] = self.amplitudes[scatter_big_endian(base, qubits, s)];
            }
            for r in 0..sub_dim {
                if slice[r] == Complex::ZERO {
                    continue;
                }
                for c in 0..sub_dim {
                    if slice[c] == Complex::ZERO {
                        continue;
                    }
                    let prev = reduced.get(r, c);
                    reduced.set(r, c, prev + slice[r] * slice[c].conj());
                }
            }
        }
        evaluate_povm_on_reduced(&reduced, dimension, effects)
    }

    /// Applies a single IR `Gate` in-place to the statevector.
    ///
    /// Side effect: mutates `self.amplitudes` in-place.
    ///
    /// @param gate Gate instruction to apply.
    /// @return `Ok(())` or `Err(String)` if a unitary block has mismatched dimensions.
    pub fn apply_gate(&mut self, gate: &Gate) -> Result<(), String> {
        match gate {
            Gate::H(q) => self.apply_single_qubit(
                *q,
                [
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(-FRAC_1_SQRT_2, 0.0),
                ],
            ),
            Gate::X(q) => self.apply_single_qubit(
                *q,
                [Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
            ),
            Gate::Y(q) => self.apply_single_qubit(
                *q,
                [
                    Complex::ZERO,
                    Complex::new(0.0, -1.0),
                    Complex::I,
                    Complex::ZERO,
                ],
            ),
            Gate::Z(q) => self.apply_single_qubit(
                *q,
                [
                    Complex::ONE,
                    Complex::ZERO,
                    Complex::ZERO,
                    Complex::new(-1.0, 0.0),
                ],
            ),
            Gate::S(q) => self.apply_phase_gate(*q, Complex::I),
            Gate::Sdg(q) => self.apply_phase_gate(*q, Complex::new(0.0, -1.0)),
            Gate::T(q) => self.apply_phase_gate(*q, Complex::from_phase(PI / 4.0)),
            Gate::Tdg(q) => self.apply_phase_gate(*q, Complex::from_phase(-PI / 4.0)),
            Gate::Phase(q, theta) => self.apply_phase_gate(*q, Complex::from_phase(*theta)),
            Gate::Rx(q, theta) => {
                let (s, c) = (theta / 2.0).sin_cos();
                self.apply_single_qubit(
                    *q,
                    [
                        Complex::new(c, 0.0),
                        Complex::new(0.0, -s),
                        Complex::new(0.0, -s),
                        Complex::new(c, 0.0),
                    ],
                );
            }
            Gate::Ry(q, theta) => {
                let (s, c) = (theta / 2.0).sin_cos();
                self.apply_single_qubit(
                    *q,
                    [
                        Complex::new(c, 0.0),
                        Complex::new(-s, 0.0),
                        Complex::new(s, 0.0),
                        Complex::new(c, 0.0),
                    ],
                );
            }
            Gate::Rz(q, theta) => {
                let e_neg = Complex::from_phase(-theta / 2.0);
                let e_pos = Complex::from_phase(theta / 2.0);
                self.apply_single_qubit(*q, [e_neg, Complex::ZERO, Complex::ZERO, e_pos]);
            }
            Gate::Cx { control, target } => self.apply_cx(*control, *target),
            Gate::Cz { control, target } => self.apply_cphase(*control, *target, PI),
            Gate::CPhase {
                control,
                target,
                angle,
            } => self.apply_cphase(*control, *target, *angle),
            Gate::RxParam(_, _)
            | Gate::RyParam(_, _)
            | Gate::RzParam(_, _)
            | Gate::PhaseParam(_, _)
            | Gate::CPhaseParam { .. } => {
                return Err(
                    "SimulationError: cannot execute unbound parametric gate on Statevector; bind symbolic parameters first"
                        .to_string(),
                );
            }
            Gate::Swap(a, b) => self.apply_swap(*a, *b),
            Gate::Ccx {
                control_a,
                control_b,
                target,
            } => self.apply_ccx(*control_a, *control_b, *target),
            Gate::StatePrep {
                qubits, amplitudes, ..
            } => self.apply_state_prep(qubits, amplitudes)?,
            Gate::UnitaryMatrix {
                qubits,
                dimension,
                entries,
                ..
            } => self.apply_unitary_matrix(qubits, *dimension, entries)?,
            Gate::Channel { label, .. } => {
                return Err(format!(
                    "Cannot execute non-unitary channel '{}' on pure Statevector; use DensityState",
                    label
                ));
            }
            Gate::DensityPrep { label, .. } => {
                return Err(format!(
                    "Cannot execute density-matrix preparation '{}' on pure Statevector; use DensityState",
                    label
                ));
            }
        }
        Ok(())
    }

    /// Applies an arbitrary $2 \times 2$ single-qubit unitary `[u00, u01, u10, u11]` using bit-striding.
    ///
    /// @param qubit Target `QubitId`.
    /// @param mat Row-major $2 \times 2$ unitary entries.
    fn apply_single_qubit(&mut self, qubit: QubitId, mat: [Complex; 4]) {
        let bit = 1usize << qubit.get_index();
        let stride = bit << 1;
        let dim = self.amplitudes.len();

        let mut base = 0usize;
        while base < dim {
            for offset in 0..bit {
                let i0 = base + offset;
                let i1 = i0 + bit;
                let a0 = self.amplitudes[i0];
                let a1 = self.amplitudes[i1];
                self.amplitudes[i0] = mat[0] * a0 + mat[1] * a1;
                self.amplitudes[i1] = mat[2] * a0 + mat[3] * a1;
            }
            base += stride;
        }
    }

    /// Applies a diagonal phase $\text{diag}(1, \text{phase})$ to `qubit` in one half-pass.
    ///
    /// @param qubit Target `QubitId`.
    /// @param phase Unit-magnitude complex phase multiplied onto $|1\rangle$ amplitudes.
    fn apply_phase_gate(&mut self, qubit: QubitId, phase: Complex) {
        let bit = 1usize << qubit.get_index();
        let stride = bit << 1;
        let dim = self.amplitudes.len();
        let mut base = 0usize;
        while base < dim {
            for offset in 0..bit {
                let i1 = base + offset + bit;
                self.amplitudes[i1] = self.amplitudes[i1] * phase;
            }
            base += stride;
        }
    }

    /// Applies Controlled-NOT (`CX`) swapping target amplitudes whenever `control` bit is 1.
    ///
    /// @param control Control `QubitId`.
    /// @param target Target `QubitId`.
    fn apply_cx(&mut self, control: QubitId, target: QubitId) {
        let ctrl_mask = 1usize << control.get_index();
        let tgt_mask = 1usize << target.get_index();
        let dim = self.amplitudes.len();
        for idx in 0..dim {
            if (idx & ctrl_mask) != 0 && (idx & tgt_mask) == 0 {
                self.amplitudes.swap(idx, idx | tgt_mask);
            }
        }
    }

    /// Applies Controlled-Phase $CP(\theta)$ multiplying $|11\rangle$ states by $e^{i\theta}$.
    ///
    /// @param control Control `QubitId`.
    /// @param target Target `QubitId`.
    /// @param angle Phase angle in radians.
    fn apply_cphase(&mut self, control: QubitId, target: QubitId, angle: f64) {
        let mask = (1usize << control.get_index()) | (1usize << target.get_index());
        let phase = Complex::from_phase(angle);
        for (idx, amp) in self.amplitudes.iter_mut().enumerate() {
            if (idx & mask) == mask {
                *amp = *amp * phase;
            }
        }
    }

    /// Applies a two-qubit SWAP gate exchanging bits `a` and `b`.
    ///
    /// @param a First `QubitId`.
    /// @param b Second `QubitId`.
    fn apply_swap(&mut self, a: QubitId, b: QubitId) {
        let mask_a = 1usize << a.get_index();
        let mask_b = 1usize << b.get_index();
        let dim = self.amplitudes.len();
        for idx in 0..dim {
            let bit_a = (idx & mask_a) != 0;
            let bit_b = (idx & mask_b) != 0;
            if bit_a && !bit_b {
                let partner = (idx ^ mask_a) | mask_b;
                self.amplitudes.swap(idx, partner);
            }
        }
    }

    /// Applies a Toffoli (`CCX`) gate flipping `target` when both controls are 1.
    ///
    /// @param control_a First control `QubitId`.
    /// @param control_b Second control `QubitId`.
    /// @param target Target `QubitId`.
    fn apply_ccx(&mut self, control_a: QubitId, control_b: QubitId, target: QubitId) {
        let ctrl_mask = (1usize << control_a.get_index()) | (1usize << control_b.get_index());
        let tgt_mask = 1usize << target.get_index();
        let dim = self.amplitudes.len();
        for idx in 0..dim {
            if (idx & ctrl_mask) == ctrl_mask && (idx & tgt_mask) == 0 {
                self.amplitudes.swap(idx, idx | tgt_mask);
            }
        }
    }

    /// Initializes the register `qubits` (assumed to start in $|0\dots 0\rangle$) into `prepared`.
    ///
    /// Preserves entanglement/amplitudes on all spectator qubits outside `qubits` via tensor product.
    ///
    /// @param qubits Target qubit register (`qubits[0]` is LSB of `prepared`).
    /// @param prepared Desired normalized amplitudes of length $2^{|\text{qubits}|}$.
    /// @return `Ok(())` or `Err(String)` if dimensions mismatch.
    fn apply_state_prep(&mut self, qubits: &[QubitId], prepared: &[Amplitude]) -> Result<(), String> {
        let sub_dim = 1usize << qubits.len();
        if prepared.len() != sub_dim {
            return Err(format!(
                "StatePrep expected {} amplitudes for {} qubits, got {}",
                sub_dim,
                qubits.len(),
                prepared.len()
            ));
        }

        let mut target_mask = 0usize;
        for q in qubits {
            target_mask |= 1usize << q.get_index();
        }

        let dim = self.amplitudes.len();
        let mut next = vec![Complex::ZERO; dim];
        for base in 0..dim {
            if (base & target_mask) != 0 {
                continue;
            }
            let spectator_amp = self.amplitudes[base];
            if spectator_amp == Complex::ZERO {
                continue;
            }
            for (sub_idx, prep_amp) in prepared.iter().enumerate() {
                let full_idx = scatter_sub_index(base, qubits, sub_idx);
                next[full_idx] =
                    spectator_amp * Complex::new(prep_amp.get_real(), prep_amp.get_imag());
            }
        }
        self.amplitudes = next;
        Ok(())
    }

    /// Applies an arbitrary $D \times D$ unitary matrix ($D = 2^k$) to `qubits`.
    ///
    /// Iterates cleanly over every spectator basis assignment outside `qubits` so
    /// high-level quantum walk blocks compose freely with other registers in the same program.
    ///
    /// @param qubits Ordered register of $k$ qubits (`qubits[0]` is LSB of matrix index).
    /// @param dimension Expected matrix dimension $D = 2^k$.
    /// @param entries Row-major $D \times D$ unitary entries.
    /// @return `Ok(())` or `Err(String)` on dimension mismatch.
    fn apply_unitary_matrix(
        &mut self,
        qubits: &[QubitId],
        dimension: usize,
        entries: &[Amplitude],
    ) -> Result<(), String> {
        let expected_dim = 1usize << qubits.len();
        if dimension != expected_dim || entries.len() != expected_dim * expected_dim {
            return Err(format!(
                "UnitaryMatrix dimension mismatch: {} qubits require {}x{} entries",
                qubits.len(),
                expected_dim,
                expected_dim
            ));
        }

        let mut target_mask = 0usize;
        for q in qubits {
            target_mask |= 1usize << q.get_index();
        }

        let dim = self.amplitudes.len();
        let mut input_slice = vec![Complex::ZERO; expected_dim];
        let mut output_slice = vec![Complex::ZERO; expected_dim];

        for base in 0..dim {
            if (base & target_mask) != 0 {
                continue;
            }
            for sub_idx in 0..expected_dim {
                let full_idx = scatter_sub_index(base, qubits, sub_idx);
                input_slice[sub_idx] = self.amplitudes[full_idx];
            }
            for row in 0..expected_dim {
                let mut acc = Complex::ZERO;
                let row_off = row * expected_dim;
                for col in 0..expected_dim {
                    let entry = entries[row_off + col];
                    acc += Complex::new(entry.get_real(), entry.get_imag()) * input_slice[col];
                }
                output_slice[row] = acc;
            }
            for sub_idx in 0..expected_dim {
                let full_idx = scatter_sub_index(base, qubits, sub_idx);
                self.amplitudes[full_idx] = output_slice[sub_idx];
            }
        }
        Ok(())
    }
}

/// Differential verification: checks that `unoptimized` and `optimized` circuits yield identical states.
///
/// Computes the global-phase-invariant quantum state fidelity $F = |\langle \psi_1 | \psi_2 \rangle|^2$.
/// Returns `Ok(fidelity)` when $|1 - F| \le \text{tolerance}$, otherwise returns an error diagnostic.
///
/// @param unoptimized Reference IR `Circuit` before optimization.
/// @param optimized Transformed IR `Circuit` after optimization.
/// @param tolerance Maximum allowed infidelity $|1 - F|$ (e.g., `1e-10`).
/// @return `Ok(fidelity)` if equivalent, or `Err(String)` if states diverge.
pub fn verify_circuit_equivalence(
    unoptimized: &Circuit,
    optimized: &Circuit,
    tolerance: f64,
) -> Result<f64, String> {
    if unoptimized.get_num_qubits() != optimized.get_num_qubits() {
        return Err(format!(
            "Qubit count mismatch: unoptimized has {}, optimized has {}",
            unoptimized.get_num_qubits(),
            optimized.get_num_qubits()
        ));
    }
    if unoptimized.is_dynamic() || optimized.is_dynamic() {
        let ens_a = DensityState::simulate_ensemble(unoptimized)?;
        let ens_b = DensityState::simulate_ensemble(optimized)?;
        let frob_tol = tolerance.sqrt().max(tolerance);
        let zero_state = DensityState::zeros(unoptimized.get_num_qubits())?;

        let all_keys: BTreeSet<&Vec<u8>> = ens_a.keys().chain(ens_b.keys()).collect();
        let mut max_branch_frob = 0.0f64;
        let mut rho_a = DensityState::zeros(unoptimized.get_num_qubits())?;
        let mut rho_b = DensityState::zeros(optimized.get_num_qubits())?;

        for key in all_keys {
            let sub_a = ens_a.get(key).unwrap_or(&zero_state);
            let sub_b = ens_b.get(key).unwrap_or(&zero_state);
            let dist = sub_a.frobenius_distance(sub_b)?;
            if dist > max_branch_frob {
                max_branch_frob = dist;
            }
            rho_a.accumulate(sub_a);
            rho_b.accumulate(sub_b);
        }

        let marginal_frob = rho_a.frobenius_distance(&rho_b)?;
        if max_branch_frob <= frob_tol && marginal_frob <= frob_tol {
            if rho_a.get_dim() <= 64 {
                let dm_a = rho_a.to_density_matrix()?;
                let dm_b = rho_b.to_density_matrix()?;
                let fid = dm_a.fidelity(&dm_b)?;
                return Ok(fid.clamp(0.0, 1.0));
            }
            return Ok((1.0 - marginal_frob).clamp(0.0, 1.0));
        }
        return Err(format!(
            "Dynamic circuit equivalence failed: max branch Frobenius = {:.12e}, marginal Frobenius = {:.12e} (tolerance = {:e})",
            max_branch_frob, marginal_frob, tolerance
        ));
    }
    if unoptimized.is_noisy() || optimized.is_noisy() {
        let rho_a = DensityState::simulate(unoptimized)?;
        let rho_b = DensityState::simulate(optimized)?;
        let frob = rho_a.frobenius_distance(&rho_b)?;
        if frob <= tolerance.sqrt().max(tolerance) {
            // Compute exact Uhlmann-Jozsa fidelity for small density matrices, else 1 - frob.
            if rho_a.get_dim() <= 64 {
                let dm_a = rho_a.to_density_matrix()?;
                let dm_b = rho_b.to_density_matrix()?;
                let fid = dm_a.fidelity(&dm_b)?;
                return Ok(fid.clamp(0.0, 1.0));
            }
            return Ok((1.0 - frob).clamp(0.0, 1.0));
        }
        return Err(format!(
            "Noisy circuit equivalence failed: Frobenius distance = {:.12e} (tolerance = {:e})",
            frob, tolerance
        ));
    }
    let state_a = Statevector::simulate(unoptimized)?;
    let state_b = Statevector::simulate(optimized)?;
    verify_statevector_equivalence(&state_a, &state_b, tolerance)
}

/// Checks whether two statevectors are equal up to an arbitrary global phase $e^{i\phi}$.
///
/// @param lhs First `Statevector`.
/// @param rhs Second `Statevector`.
/// @param tolerance Maximum allowed infidelity $|1 - |\langle \psi_1 | \psi_2 \rangle|^2|$.
/// @return `Ok(fidelity)` on match, or `Err(String)` detailing the infidelity.
pub fn verify_statevector_equivalence(
    lhs: &Statevector,
    rhs: &Statevector,
    tolerance: f64,
) -> Result<f64, String> {
    if lhs.get_amplitudes().len() != rhs.get_amplitudes().len() {
        return Err("Statevector dimensions do not match".to_string());
    }
    let mut inner = Complex::ZERO;
    for (&a, &b) in lhs.get_amplitudes().iter().zip(rhs.get_amplitudes().iter()) {
        inner += a.conj() * b;
    }
    let fidelity = inner.norm_sq();
    if (1.0 - fidelity).abs() <= tolerance {
        Ok(fidelity)
    } else {
        Err(format!(
            "Statevector equivalence failed: fidelity = {:.12} (tolerance = {:e})",
            fidelity, tolerance
        ))
    }
}

/// Scatters bits of `sub_idx` onto the bit positions specified by `qubits` over `base`.
///
/// @param base Spectator basis index with all bits in `qubits` cleared.
/// @param qubits Ordered target qubits (`qubits[k]` receives bit `k` of `sub_idx`).
/// @param sub_idx Sub-register computational basis index.
/// @return Full basis index in the composite Hilbert space.
#[inline]
fn scatter_sub_index(base: usize, qubits: &[QubitId], sub_idx: usize) -> usize {
    let mut full = base;
    for (bit_pos, q) in qubits.iter().enumerate() {
        if ((sub_idx >> bit_pos) & 1) != 0 {
            full |= 1usize << q.get_index();
        }
    }
    full
}
