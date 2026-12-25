//! Exact density-matrix simulator for open quantum systems and noisy circuits.
//!
//! Simulates any Core Quantum IR `Circuit` containing unitary gates, non-unitary
//! CPTP Kraus channels (`Gate::Channel`), mixed-state preparations
//! (`Gate::DensityPrep`), and generalized POVM measurements (`ReadoutKind::Povm`).
//!
//! Convention for multi-qubit open-system operators (`Channel`, `DensityPrep`, `Povm`):
//! subsystems follow standard Kronecker tensor order where `qubits[0]` is the
//! most-significant (leftmost) tensor factor and `qubits[k - 1]` is the rightmost,
//! so `(depol.tensor(damp)).apply(q0, q1)` agrees identically with applying
//! `depol` to `q0` and `damp` to `q1`.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, qit::matrix, qit::state, simulator::complex

use crate::ir::circuit::{Amplitude, Circuit, Gate, Op, QubitId};
use crate::qit::matrix::Matrix;
use crate::qit::state::DensityMatrix;
use crate::simulator::complex::Complex;
use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, PI};

/// Safety cap on qubit count for full $2^n \times 2^n$ density-matrix simulation (10 qubits = 16 MiB).
pub const MAX_DENSITY_SIMULATION_QUBITS: usize = 10;

/// Maximum Hilbert-space dimension for automatic Jacobi von Neumann entropy calculation in reports.
pub const MAX_AUTO_ENTROPY_DIM: usize = 64;

/// Exact density-operator simulator state $\rho \in \mathcal{L}(\mathbb{C}^{2^n})$.
#[derive(Debug, Clone)]
pub struct DensityState {
    num_qubits: usize,
    dim: usize,
    entries: Vec<Complex>,
}

impl DensityState {
    /// Initializes an `num_qubits` density state in $|0\dots 0\rangle\langle 0\dots 0|$.
    ///
    /// @param num_qubits Number of qubits ($0 \le n \le \text{MAX\_DENSITY\_SIMULATION\_QUBITS}$).
    /// @return `Ok(DensityState)` or `Err(String)` if `num_qubits` exceeds the safety cap.
    pub fn new(num_qubits: usize) -> Result<Self, String> {
        if num_qubits > MAX_DENSITY_SIMULATION_QUBITS {
            return Err(format!(
                "Noisy circuit requires {} qubits, exceeding density-matrix simulator cap of {} qubits",
                num_qubits, MAX_DENSITY_SIMULATION_QUBITS
            ));
        }
        let dim = 1usize << num_qubits;
        let mut entries = vec![Complex::ZERO; dim * dim];
        entries[0] = Complex::ONE;
        Ok(Self {
            num_qubits,
            dim,
            entries,
        })
    }

    /// Simulates every instruction of `circuit` (static, noisy, or dynamic) starting from $|0\dots 0\rangle\langle 0\dots 0|$.
    ///
    /// For dynamic circuits containing mid-circuit measurement, reset, or runtime classical feedback,
    /// executes the exact quantum instrument over classical-quantum ensembles and returns the marginal
    /// density operator $\rho = \sum_c \tilde{\rho}_c$.
    ///
    /// @param circuit Core Quantum IR `Circuit` (unitary, noisy, or dynamic).
    /// @return Final `DensityState` or `Err(String)` on dimension or capacity error.
    pub fn simulate(circuit: &Circuit) -> Result<Self, String> {
        if circuit.is_parametric() {
            return Err(
                "SimulationError: cannot simulate unbound parametric circuit; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                    .to_string(),
            );
        }
        if circuit.is_dynamic() {
            let ensemble = Self::simulate_ensemble(circuit)?;
            let mut total = Self::zeros(circuit.get_num_qubits())?;
            for (_, sub_state) in ensemble {
                total.accumulate(&sub_state);
            }
            return Ok(total);
        }
        let mut state = Self::new(circuit.get_num_qubits())?;
        for gate in circuit.get_gates() {
            state.apply_gate(gate)?;
        }
        Ok(state)
    }

    /// Executes `circuit` as an exact quantum instrument, returning the unnormalized density state
    /// $\tilde{\rho}_c$ conditioned on each reachable classical bit assignment $c$ (where $\operatorname{Tr}(\tilde{\rho}_c) = P(c)$).
    ///
    /// @param circuit Core Quantum IR `Circuit` to execute.
    /// @return Map from classical bit vector `c` to unnormalized `DensityState` $\tilde{\rho}_c$.
    pub fn simulate_ensemble(circuit: &Circuit) -> Result<BTreeMap<Vec<u8>, Self>, String> {
        if circuit.is_parametric() {
            return Err(
                "SimulationError: cannot simulate unbound parametric circuit; call Circuit::bind(...) or pass --bind \"v0,v1,...\" first"
                    .to_string(),
            );
        }
        let initial = Self::new(circuit.get_num_qubits())?;
        let mut ensemble = BTreeMap::new();
        ensemble.insert(vec![0u8; circuit.get_num_cbits()], initial);
        Self::execute_ops(&mut ensemble, circuit.get_ops())?;
        Ok(ensemble)
    }

    /// Executes structured `Op` instructions exactly on a classical-quantum ensemble `BTreeMap<Vec<u8>, DensityState>`.
    ///
    /// @param ensemble Mutable map from classical bit assignments to unnormalized sub-states.
    /// @param ops Ordered slice of IR operations to apply.
    /// @return `Ok(())` or `Err(String)` on invalid gate dimensions or capacity limits.
    pub fn execute_ops(
        ensemble: &mut BTreeMap<Vec<u8>, Self>,
        ops: &[Op],
    ) -> Result<(), String> {
        for op in ops {
            match op {
                Op::Gate(gate) => {
                    for rho in ensemble.values_mut() {
                        rho.apply_gate(gate)?;
                    }
                }
                Op::MeasureBit { qubit, target } => {
                    let mut next_ensemble: BTreeMap<Vec<u8>, Self> = BTreeMap::new();
                    let current = std::mem::take(ensemble);
                    for (cbits, rho) in current {
                        for outcome in [0u8, 1u8] {
                            let projected = rho.project_qubit_unnormalized(*qubit, outcome);
                            if projected.get_trace() > 1e-15 {
                                let mut next_cbits = cbits.clone();
                                if let Some(slot) = next_cbits.get_mut(target.get_index()) {
                                    *slot = outcome;
                                }
                                Self::merge_into_ensemble(&mut next_ensemble, next_cbits, projected);
                            }
                        }
                    }
                    *ensemble = next_ensemble;
                }
                Op::Reset(qubit) => {
                    for rho in ensemble.values_mut() {
                        rho.apply_reset(*qubit);
                    }
                }
                Op::IfBit {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    let mut then_ens: BTreeMap<Vec<u8>, Self> = BTreeMap::new();
                    let mut else_ens: BTreeMap<Vec<u8>, Self> = BTreeMap::new();
                    let current = std::mem::take(ensemble);
                    for (cbits, rho) in current {
                        if condition.evaluate(&cbits) {
                            Self::merge_into_ensemble(&mut then_ens, cbits, rho);
                        } else {
                            Self::merge_into_ensemble(&mut else_ens, cbits, rho);
                        }
                    }
                    if !then_ens.is_empty() {
                        Self::execute_ops(&mut then_ens, then_ops)?;
                    }
                    if !else_ens.is_empty() {
                        Self::execute_ops(&mut else_ens, else_ops)?;
                    }
                    for (cbits, rho) in then_ens {
                        Self::merge_into_ensemble(ensemble, cbits, rho);
                    }
                    for (cbits, rho) in else_ens {
                        Self::merge_into_ensemble(ensemble, cbits, rho);
                    }
                }
                Op::WhileBit {
                    condition,
                    max_iterations,
                    body,
                } => {
                    let mut finished: BTreeMap<Vec<u8>, Self> = BTreeMap::new();
                    let mut active = std::mem::take(ensemble);
                    for _ in 0..*max_iterations {
                        let mut running: BTreeMap<Vec<u8>, Self> = BTreeMap::new();
                        for (cbits, rho) in active {
                            if condition.evaluate(&cbits) {
                                Self::merge_into_ensemble(&mut running, cbits, rho);
                            } else {
                                Self::merge_into_ensemble(&mut finished, cbits, rho);
                            }
                        }
                        if running.is_empty() {
                            active = running;
                            break;
                        }
                        Self::execute_ops(&mut running, body)?;
                        active = running;
                    }
                    for (cbits, rho) in active {
                        Self::merge_into_ensemble(&mut finished, cbits, rho);
                    }
                    *ensemble = finished;
                }
            }
        }
        Ok(())
    }

    /// Initializes an all-zero unnormalized density operator buffer for ensemble accumulation.
    ///
    /// @param num_qubits Number of qubits ($0 \le n \le \text{MAX\_DENSITY\_SIMULATION\_QUBITS}$).
    /// @return Zero-filled `DensityState` or `Err(String)` if exceeding qubit cap.
    pub fn zeros(num_qubits: usize) -> Result<Self, String> {
        if num_qubits > MAX_DENSITY_SIMULATION_QUBITS {
            return Err(format!(
                "Circuit requires {} qubits, exceeding density-matrix simulator cap of {} qubits",
                num_qubits, MAX_DENSITY_SIMULATION_QUBITS
            ));
        }
        let dim = 1usize << num_qubits;
        Ok(Self {
            num_qubits,
            dim,
            entries: vec![Complex::ZERO; dim * dim],
        })
    }

    /// Adds another density operator `other` entrywise into `self` (used when coalescing branches).
    ///
    /// @param other Unnormalized density state of identical dimension.
    pub fn accumulate(&mut self, other: &Self) {
        for (dst, src) in self.entries.iter_mut().zip(other.entries.iter()) {
            *dst += *src;
        }
    }

    /// Projects `self` onto computational basis outcome `outcome` (`0` or `1`) of `qubit` without renormalizing:
    /// computes $P_m \rho P_m$ where $P_m = |m\rangle\langle m|$.
    ///
    /// @param qubit Measured `QubitId`.
    /// @param outcome Computational basis outcome (`0` or `1`).
    /// @return Unnormalized projected `DensityState` with trace equal to $P(\text{outcome})$.
    pub fn project_qubit_unnormalized(&self, qubit: QubitId, outcome: u8) -> Self {
        let mask = 1usize << qubit.get_index();
        let want_set = outcome != 0;
        let dim = self.dim;
        let mut out = vec![Complex::ZERO; dim * dim];
        for r in 0..dim {
            if ((r & mask) != 0) != want_set {
                continue;
            }
            let row_off = r * dim;
            for c in 0..dim {
                if ((c & mask) != 0) == want_set {
                    out[row_off + c] = self.entries[row_off + c];
                }
            }
        }
        Self {
            num_qubits: self.num_qubits,
            dim,
            entries: out,
        }
    }

    /// Applies the exact CPTP active-reset channel $\mathcal{R}_q(\rho) = |0\rangle\langle 0|\rho|0\rangle\langle 0| + |0\rangle\langle 1|\rho|1\rangle\langle 0|$ to `qubit`.
    ///
    /// @param qubit Target `QubitId` to reset to $|0\rangle$.
    pub fn apply_reset(&mut self, qubit: QubitId) {
        let mask = 1usize << qubit.get_index();
        let dim = self.dim;
        let mut next = vec![Complex::ZERO; dim * dim];
        for r0 in 0..dim {
            if (r0 & mask) != 0 {
                continue;
            }
            let r1 = r0 | mask;
            let dst_row = r0 * dim;
            let src_row0 = r0 * dim;
            let src_row1 = r1 * dim;
            for c0 in 0..dim {
                if (c0 & mask) != 0 {
                    continue;
                }
                let c1 = c0 | mask;
                next[dst_row + c0] =
                    self.entries[src_row0 + c0] + self.entries[src_row1 + c1];
            }
        }
        self.entries = next;
    }

    /// Merges an unnormalized sub-state into an ensemble map, coalescing matching classical histories.
    ///
    /// @param ensemble Destination ensemble map.
    /// @param cbits Classical bit assignment key.
    /// @param rho Unnormalized sub-state to insert or accumulate.
    fn merge_into_ensemble(
        ensemble: &mut BTreeMap<Vec<u8>, Self>,
        cbits: Vec<u8>,
        rho: Self,
    ) {
        if let Some(existing) = ensemble.get_mut(&cbits) {
            existing.accumulate(&rho);
        } else {
            ensemble.insert(cbits, rho);
        }
    }

    /// Returns the number of qubits represented by this density state.
    ///
    /// @return Qubit count $n$.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the Hilbert-space dimension $d = 2^n$.
    ///
    /// @return Dimension $d$.
    pub fn get_dim(&self) -> usize {
        self.dim
    }

    /// Returns the complex matrix element $\rho_{\text{row}, \text{col}}$ (little-endian qubit order).
    ///
    /// @param row Row basis index in `0..self.get_dim()`.
    /// @param col Column basis index in `0..self.get_dim()`.
    /// @return Complex density-operator entry.
    pub fn get_entry(&self, row: usize, col: usize) -> Complex {
        self.entries[row * self.dim + col]
    }

    /// Returns the real trace $\operatorname{Re}(\operatorname{Tr}(\rho))$ (equals $1.0$ for CPTP evolution).
    ///
    /// @return Real trace scalar.
    pub fn get_trace(&self) -> f64 {
        (0..self.dim)
            .map(|i| self.entries[i * self.dim + i].get_re())
            .sum()
    }

    /// Computes exact purity $\operatorname{Tr}(\rho^2) = \sum_{r,c} |\rho_{r,c}|^2$ in $O(d^2)$ time.
    ///
    /// @return Purity scalar in $[1/d, 1]$.
    pub fn get_purity(&self) -> f64 {
        self.entries.iter().map(|z| z.norm_sq()).sum()
    }

    /// Converts this simulator state into a validated QIT `DensityMatrix`.
    ///
    /// @return `Ok(DensityMatrix)` or `Err(String)` if numerical invariants are violated.
    pub fn to_density_matrix(&self) -> Result<DensityMatrix, String> {
        let mat = Matrix::from_entries(self.dim, self.dim, self.entries.clone())?;
        DensityMatrix::new(mat)
    }

    /// Computes the von Neumann entropy $S(\rho) = -\operatorname{Tr}(\rho \log_2 \rho)$ in bits.
    ///
    /// @return Exact von Neumann entropy in bits or `Err(String)`.
    pub fn get_von_neumann_entropy(&self) -> Result<f64, String> {
        self.to_density_matrix()?.von_neumann_entropy()
    }

    /// Computes Born-rule marginal computational-basis probabilities for `qubits` (little-endian).
    ///
    /// Bit `k` of the returned outcome index corresponds to `qubits[k]`, matching `Statevector`.
    ///
    /// @param qubits Ordered slice of qubits to read out.
    /// @return Probability vector of length $2^{|\text{qubits}|}$ summing to $1.0$.
    pub fn get_marginal_probabilities(&self, qubits: &[QubitId]) -> Vec<f64> {
        let out_dim = 1usize << qubits.len();
        let mut probs = vec![0.0f64; out_dim];
        for basis_idx in 0..self.dim {
            let p = self.entries[basis_idx * self.dim + basis_idx].get_re();
            if p == 0.0 {
                continue;
            }
            let mut outcome = 0usize;
            for (bit_pos, q) in qubits.iter().enumerate() {
                if ((basis_idx >> q.get_index()) & 1) != 0 {
                    outcome |= 1usize << bit_pos;
                }
            }
            probs[outcome] += p.max(0.0);
        }
        probs
    }

    /// Computes the reduced density matrix $\rho_{\text{sub}}$ over `qubits` in big-endian tensor order.
    ///
    /// Traces out all spectator qubits not present in `qubits`; `qubits[0]` is the MSB subsystem.
    ///
    /// @param qubits Ordered target subsystem qubits.
    /// @return $2^{|\text{qubits}|} \times 2^{|\text{qubits}|}$ reduced density `Matrix`.
    pub fn get_reduced_density_matrix(&self, qubits: &[QubitId]) -> Matrix {
        let sub_dim = 1usize << qubits.len();
        let target_mask = build_qubit_mask(qubits);
        let mut reduced = Matrix::zeros(sub_dim, sub_dim);

        for base in 0..self.dim {
            if (base & target_mask) != 0 {
                continue;
            }
            for sr in 0..sub_dim {
                let full_r = scatter_big_endian(base, qubits, sr);
                let row_off = full_r * self.dim;
                for sc in 0..sub_dim {
                    let full_c = scatter_big_endian(base, qubits, sc);
                    let prev = reduced.get(sr, sc);
                    reduced.set(sr, sc, prev + self.entries[row_off + full_c]);
                }
            }
        }
        reduced
    }

    /// Evaluates generalized POVM outcome probabilities $p_i = \operatorname{Tr}(\rho_{\text{sub}} M_i)$.
    ///
    /// @param qubits Target subsystem qubits in big-endian tensor order.
    /// @param dimension Expected effect dimension $d = 2^{|\text{qubits}|}$.
    /// @param effects Row-major effect matrices $\{M_i\}$.
    /// @return Vector of outcome probabilities summing to $1.0$, or `Err(String)` on shape mismatch.
    pub fn get_povm_probabilities(
        &self,
        qubits: &[QubitId],
        dimension: usize,
        effects: &[Vec<Amplitude>],
    ) -> Result<Vec<f64>, String> {
        let expected_dim = 1usize << qubits.len();
        if dimension != expected_dim {
            return Err(format!(
                "POVM dimension mismatch: {} qubits require dimension {}, got {}",
                qubits.len(),
                expected_dim,
                dimension
            ));
        }
        let reduced = self.get_reduced_density_matrix(qubits);
        evaluate_povm_on_reduced(&reduced, dimension, effects)
    }

    /// Computes Frobenius distance $\|\rho_1 - \rho_2\|_F$ against another density state.
    ///
    /// @param other Density state to compare against.
    /// @return Frobenius norm of the difference, or `Err(String)` on dimension mismatch.
    pub fn frobenius_distance(&self, other: &Self) -> Result<f64, String> {
        if self.dim != other.dim {
            return Err("DensityState dimensions do not match".to_string());
        }
        let sum_sq: f64 = self
            .entries
            .iter()
            .zip(other.entries.iter())
            .map(|(&a, &b)| (a - b).norm_sq())
            .sum();
        Ok(sum_sq.sqrt())
    }

    /// Applies a single IR `Gate` (unitary, Kraus channel, or density preparation) in-place.
    ///
    /// Side effect: mutates `self.entries` in-place.
    ///
    /// @param gate Gate or open-system instruction to apply.
    /// @return `Ok(())` or `Err(String)` on dimension mismatch.
    pub fn apply_gate(&mut self, gate: &Gate) -> Result<(), String> {
        match gate {
            Gate::H(q) => self.apply_single_qubit_unitary(
                *q,
                [
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(FRAC_1_SQRT_2, 0.0),
                    Complex::new(-FRAC_1_SQRT_2, 0.0),
                ],
            ),
            Gate::X(q) => self.apply_single_qubit_unitary(
                *q,
                [Complex::ZERO, Complex::ONE, Complex::ONE, Complex::ZERO],
            ),
            Gate::Y(q) => self.apply_single_qubit_unitary(
                *q,
                [
                    Complex::ZERO,
                    Complex::new(0.0, -1.0),
                    Complex::I,
                    Complex::ZERO,
                ],
            ),
            Gate::Z(q) => self.apply_single_qubit_unitary(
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
                self.apply_single_qubit_unitary(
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
                self.apply_single_qubit_unitary(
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
                self.apply_single_qubit_unitary(*q, [e_neg, Complex::ZERO, Complex::ZERO, e_pos]);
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
                    "SimulationError: cannot execute unbound parametric gate on DensityState; bind symbolic parameters first"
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
            Gate::Channel {
                qubits,
                dimension,
                kraus_operators,
                ..
            } => self.apply_channel(qubits, *dimension, kraus_operators)?,
            Gate::DensityPrep {
                qubits,
                dimension,
                entries,
                ..
            } => self.apply_density_prep(qubits, *dimension, entries)?,
        }
        Ok(())
    }

    /// Conjugates $\rho \mapsto U \rho U^\dagger$ for a $2 \times 2$ unitary on `qubit`.
    ///
    /// Applies $U$ along rows first, then $U^\dagger$ along columns via bit-striding.
    ///
    /// @param qubit Target `QubitId`.
    /// @param mat Row-major $2 \times 2$ unitary `[u00, u01, u10, u11]`.
    fn apply_single_qubit_unitary(&mut self, qubit: QubitId, mat: [Complex; 4]) {
        let bit = 1usize << qubit.get_index();
        let stride = bit << 1;
        let dim = self.dim;

        // Left multiplication: rho <- U * rho (transform pairs of rows).
        let mut base = 0usize;
        while base < dim {
            for offset in 0..bit {
                let r0 = base + offset;
                let r1 = r0 + bit;
                let off0 = r0 * dim;
                let off1 = r1 * dim;
                for c in 0..dim {
                    let a0 = self.entries[off0 + c];
                    let a1 = self.entries[off1 + c];
                    self.entries[off0 + c] = mat[0] * a0 + mat[1] * a1;
                    self.entries[off1 + c] = mat[2] * a0 + mat[3] * a1;
                }
            }
            base += stride;
        }

        // Right multiplication: rho <- rho * U^dagger (transform pairs of columns).
        let u00c = mat[0].conj();
        let u01c = mat[1].conj();
        let u10c = mat[2].conj();
        let u11c = mat[3].conj();
        for r in 0..dim {
            let row_off = r * dim;
            let mut cbase = 0usize;
            while cbase < dim {
                for offset in 0..bit {
                    let c0 = cbase + offset;
                    let c1 = c0 + bit;
                    let a0 = self.entries[row_off + c0];
                    let a1 = self.entries[row_off + c1];
                    self.entries[row_off + c0] = a0 * u00c + a1 * u01c;
                    self.entries[row_off + c1] = a0 * u10c + a1 * u11c;
                }
                cbase += stride;
            }
        }
    }

    /// Conjugates $\rho$ by diagonal phase $\operatorname{diag}(1, \text{phase})$ on `qubit`.
    ///
    /// @param qubit Target `QubitId`.
    /// @param phase Unit-magnitude complex phase.
    fn apply_phase_gate(&mut self, qubit: QubitId, phase: Complex) {
        let mask = 1usize << qubit.get_index();
        let phase_conj = phase.conj();
        let dim = self.dim;
        for r in 0..dim {
            let r_has = (r & mask) != 0;
            let row_off = r * dim;
            for c in 0..dim {
                let c_has = (c & mask) != 0;
                if r_has && !c_has {
                    self.entries[row_off + c] = self.entries[row_off + c] * phase;
                } else if !r_has && c_has {
                    self.entries[row_off + c] = self.entries[row_off + c] * phase_conj;
                }
            }
        }
    }

    /// Conjugates $\rho$ by a basis permutation unitary $P$ (`CX`, `SWAP`, `CCX`).
    ///
    /// @param perm Permutation mapping each computational basis index to its image.
    fn apply_basis_permutation(&mut self, perm: &[usize]) {
        let dim = self.dim;
        let mut next = vec![Complex::ZERO; dim * dim];
        for r in 0..dim {
            let nr = perm[r];
            let src_off = r * dim;
            let dst_off = nr * dim;
            for c in 0..dim {
                next[dst_off + perm[c]] = self.entries[src_off + c];
            }
        }
        self.entries = next;
    }

    /// Conjugates $\rho$ by `CX(control, target)`.
    ///
    /// @param control Control `QubitId`.
    /// @param target Target `QubitId`.
    fn apply_cx(&mut self, control: QubitId, target: QubitId) {
        let ctrl_mask = 1usize << control.get_index();
        let tgt_mask = 1usize << target.get_index();
        let perm: Vec<usize> = (0..self.dim)
            .map(|i| if (i & ctrl_mask) != 0 { i ^ tgt_mask } else { i })
            .collect();
        self.apply_basis_permutation(&perm);
    }

    /// Conjugates $\rho$ by `CPhase(control, target, angle)`.
    ///
    /// @param control Control `QubitId`.
    /// @param target Target `QubitId`.
    /// @param angle Phase angle in radians.
    fn apply_cphase(&mut self, control: QubitId, target: QubitId, angle: f64) {
        let mask = (1usize << control.get_index()) | (1usize << target.get_index());
        let phase = Complex::from_phase(angle);
        let phase_conj = phase.conj();
        let dim = self.dim;
        for r in 0..dim {
            let r_has = (r & mask) == mask;
            let row_off = r * dim;
            for c in 0..dim {
                let c_has = (c & mask) == mask;
                if r_has && !c_has {
                    self.entries[row_off + c] = self.entries[row_off + c] * phase;
                } else if !r_has && c_has {
                    self.entries[row_off + c] = self.entries[row_off + c] * phase_conj;
                }
            }
        }
    }

    /// Conjugates $\rho$ by `SWAP(a, b)`.
    ///
    /// @param a First `QubitId`.
    /// @param b Second `QubitId`.
    fn apply_swap(&mut self, a: QubitId, b: QubitId) {
        let mask_a = 1usize << a.get_index();
        let mask_b = 1usize << b.get_index();
        let perm: Vec<usize> = (0..self.dim)
            .map(|i| {
                let ba = (i & mask_a) != 0;
                let bb = (i & mask_b) != 0;
                if ba != bb {
                    i ^ mask_a ^ mask_b
                } else {
                    i
                }
            })
            .collect();
        self.apply_basis_permutation(&perm);
    }

    /// Conjugates $\rho$ by `CCX(control_a, control_b, target)`.
    ///
    /// @param control_a First control `QubitId`.
    /// @param control_b Second control `QubitId`.
    /// @param target Target `QubitId`.
    fn apply_ccx(&mut self, control_a: QubitId, control_b: QubitId, target: QubitId) {
        let ctrl_mask = (1usize << control_a.get_index()) | (1usize << control_b.get_index());
        let tgt_mask = 1usize << target.get_index();
        let perm: Vec<usize> = (0..self.dim)
            .map(|i| {
                if (i & ctrl_mask) == ctrl_mask {
                    i ^ tgt_mask
                } else {
                    i
                }
            })
            .collect();
        self.apply_basis_permutation(&perm);
    }

    /// Applies pure `StatePrep` to `qubits` (little-endian, matching `Statevector`).
    ///
    /// @param qubits Target register qubits.
    /// @param prepared Normalized state amplitudes.
    /// @return `Ok(())` or `Err(String)` on dimension mismatch.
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
        let target_mask = build_qubit_mask(qubits);
        let dim = self.dim;
        let mut next = vec![Complex::ZERO; dim * dim];

        for base_r in 0..dim {
            if (base_r & target_mask) != 0 {
                continue;
            }
            for base_c in 0..dim {
                if (base_c & target_mask) != 0 {
                    continue;
                }
                let spec_val = self.entries[base_r * dim + base_c];
                if spec_val == Complex::ZERO {
                    continue;
                }
                for (sr, amp_r) in prepared.iter().enumerate() {
                    let full_r = scatter_little_endian(base_r, qubits, sr);
                    let cr = Complex::new(amp_r.get_real(), amp_r.get_imag());
                    for (sc, amp_c) in prepared.iter().enumerate() {
                        let full_c = scatter_little_endian(base_c, qubits, sc);
                        let cc = Complex::new(amp_c.get_real(), amp_c.get_imag()).conj();
                        next[full_r * dim + full_c] = spec_val * cr * cc;
                    }
                }
            }
        }
        self.entries = next;
        Ok(())
    }

    /// Applies a dense multi-qubit `UnitaryMatrix` (little-endian, matching `Statevector`).
    ///
    /// @param qubits Target register qubits.
    /// @param dimension Matrix dimension $2^k$.
    /// @param entries Row-major $2^k \times 2^k$ unitary amplitudes.
    /// @return `Ok(())` or `Err(String)` on dimension mismatch.
    fn apply_unitary_matrix(
        &mut self,
        qubits: &[QubitId],
        dimension: usize,
        entries: &[Amplitude],
    ) -> Result<(), String> {
        let sub_dim = 1usize << qubits.len();
        if dimension != sub_dim || entries.len() != sub_dim * sub_dim {
            return Err(format!(
                "UnitaryMatrix dimension mismatch: {} qubits require {}x{} entries",
                qubits.len(),
                sub_dim,
                sub_dim
            ));
        }
        let op: Vec<Complex> = entries
            .iter()
            .map(|a| Complex::new(a.get_real(), a.get_imag()))
            .collect();
        self.apply_kraus_blocks(qubits, sub_dim, &[op], false);
        Ok(())
    }

    /// Applies a CPTP quantum channel $\Lambda(\rho) = \sum_m K_m \rho K_m^\dagger$ on `qubits` (big-endian).
    ///
    /// @param qubits Target qubits in Kronecker tensor order (`qubits[0]` = MSB).
    /// @param dimension Subsystem dimension $d = 2^{|\text{qubits}|}$.
    /// @param kraus_operators Kraus matrices $\{K_m\}$ in row-major `Amplitude` buffers.
    /// @return `Ok(())` or `Err(String)` on dimension mismatch.
    fn apply_channel(
        &mut self,
        qubits: &[QubitId],
        dimension: usize,
        kraus_operators: &[Vec<Amplitude>],
    ) -> Result<(), String> {
        let sub_dim = 1usize << qubits.len();
        if dimension != sub_dim {
            return Err(format!(
                "Channel dimension mismatch: {} qubits require dimension {}, got {}",
                qubits.len(),
                sub_dim,
                dimension
            ));
        }
        if kraus_operators.is_empty() {
            return Err("Channel requires at least one Kraus operator".to_string());
        }
        let mut ops = Vec::with_capacity(kraus_operators.len());
        for (idx, raw) in kraus_operators.iter().enumerate() {
            if raw.len() != sub_dim * sub_dim {
                return Err(format!(
                    "Channel Kraus operator {} expected {} entries, got {}",
                    idx,
                    sub_dim * sub_dim,
                    raw.len()
                ));
            }
            ops.push(
                raw.iter()
                    .map(|a| Complex::new(a.get_real(), a.get_imag()))
                    .collect(),
            );
        }
        self.apply_kraus_blocks(qubits, sub_dim, &ops, true);
        Ok(())
    }

    /// Resets `qubits` via partial trace and prepares mixed/pure density matrix `entries` (big-endian).
    ///
    /// @param qubits Target qubits in Kronecker tensor order (`qubits[0]` = MSB).
    /// @param dimension Subsystem dimension $2^{|\text{qubits}|}$.
    /// @param entries Row-major density matrix amplitudes.
    /// @return `Ok(())` or `Err(String)` on dimension mismatch.
    fn apply_density_prep(
        &mut self,
        qubits: &[QubitId],
        dimension: usize,
        entries: &[Amplitude],
    ) -> Result<(), String> {
        let sub_dim = 1usize << qubits.len();
        if dimension != sub_dim || entries.len() != sub_dim * sub_dim {
            return Err(format!(
                "DensityPrep dimension mismatch: {} qubits require {}x{} entries",
                qubits.len(),
                sub_dim,
                sub_dim
            ));
        }
        let target_mask = build_qubit_mask(qubits);
        let dim = self.dim;
        let mut next = vec![Complex::ZERO; dim * dim];

        for base_r in 0..dim {
            if (base_r & target_mask) != 0 {
                continue;
            }
            for base_c in 0..dim {
                if (base_c & target_mask) != 0 {
                    continue;
                }
                // Partial trace over the target subsystem for spectator block (base_r, base_c).
                let mut traced_spectator = Complex::ZERO;
                for s in 0..sub_dim {
                    let full_r = scatter_big_endian(base_r, qubits, s);
                    let full_c = scatter_big_endian(base_c, qubits, s);
                    traced_spectator += self.entries[full_r * dim + full_c];
                }
                if traced_spectator == Complex::ZERO {
                    continue;
                }
                for sr in 0..sub_dim {
                    let full_r = scatter_big_endian(base_r, qubits, sr);
                    let row_off = sr * sub_dim;
                    for sc in 0..sub_dim {
                        let full_c = scatter_big_endian(base_c, qubits, sc);
                        let e = entries[row_off + sc];
                        next[full_r * dim + full_c] =
                            traced_spectator * Complex::new(e.get_real(), e.get_imag());
                    }
                }
            }
        }
        self.entries = next;
        Ok(())
    }

    /// Core block-Kraus engine evaluating $\sum_m (K_m \otimes I) \rho (K_m^\dagger \otimes I)$.
    ///
    /// @param qubits Target subsystem qubits.
    /// @param sub_dim Subsystem dimension $2^{|\text{qubits}|}$.
    /// @param ops Kraus operators $\{K_m\}$ (row-major `sub_dim x sub_dim`).
    /// @param big_endian If `true`, `qubits[0]` is MSB; if `false`, `qubits[0]` is LSB.
    fn apply_kraus_blocks(
        &mut self,
        qubits: &[QubitId],
        sub_dim: usize,
        ops: &[Vec<Complex>],
        big_endian: bool,
    ) {
        let target_mask = build_qubit_mask(qubits);
        let dim = self.dim;
        let mut next = vec![Complex::ZERO; dim * dim];
        let mut block = vec![Complex::ZERO; sub_dim * sub_dim];
        let mut temp = vec![Complex::ZERO; sub_dim * sub_dim];
        let mut out_block = vec![Complex::ZERO; sub_dim * sub_dim];

        for base_r in 0..dim {
            if (base_r & target_mask) != 0 {
                continue;
            }
            for base_c in 0..dim {
                if (base_c & target_mask) != 0 {
                    continue;
                }
                let mut nonzero = false;
                for sr in 0..sub_dim {
                    let full_r = scatter_index(base_r, qubits, sr, big_endian);
                    let row_off = full_r * dim;
                    for sc in 0..sub_dim {
                        let full_c = scatter_index(base_c, qubits, sc, big_endian);
                        let val = self.entries[row_off + full_c];
                        block[sr * sub_dim + sc] = val;
                        if val != Complex::ZERO {
                            nonzero = true;
                        }
                    }
                }
                if !nonzero {
                    continue;
                }

                out_block.fill(Complex::ZERO);
                for k_op in ops {
                    // temp = K * block
                    for i in 0..sub_dim {
                        for j in 0..sub_dim {
                            let mut sum = Complex::ZERO;
                            for m in 0..sub_dim {
                                sum += k_op[i * sub_dim + m] * block[m * sub_dim + j];
                            }
                            temp[i * sub_dim + j] = sum;
                        }
                    }
                    // out_block += temp * K^dagger
                    for i in 0..sub_dim {
                        for j in 0..sub_dim {
                            let mut sum = Complex::ZERO;
                            for m in 0..sub_dim {
                                sum += temp[i * sub_dim + m] * k_op[j * sub_dim + m].conj();
                            }
                            out_block[i * sub_dim + j] += sum;
                        }
                    }
                }

                for sr in 0..sub_dim {
                    let full_r = scatter_index(base_r, qubits, sr, big_endian);
                    let row_off = full_r * dim;
                    for sc in 0..sub_dim {
                        let full_c = scatter_index(base_c, qubits, sc, big_endian);
                        next[row_off + full_c] = out_block[sr * sub_dim + sc];
                    }
                }
            }
        }
        self.entries = next;
    }
}

/// Evaluates $\operatorname{Tr}(\rho_{\text{sub}} M_i)$ for every POVM effect matrix $M_i$.
///
/// @param reduced Reduced density matrix $\rho_{\text{sub}}$ of shape `dimension x dimension`.
/// @param dimension Subsystem Hilbert-space dimension.
/// @param effects Row-major POVM effect buffers.
/// @return Vector of non-negative outcome probabilities summing to $1.0$.
pub fn evaluate_povm_on_reduced(
    reduced: &Matrix,
    dimension: usize,
    effects: &[Vec<Amplitude>],
) -> Result<Vec<f64>, String> {
    if reduced.get_rows() != dimension || reduced.get_cols() != dimension {
        return Err(format!(
            "Reduced density matrix shape {}x{} does not match POVM dimension {}",
            reduced.get_rows(),
            reduced.get_cols(),
            dimension
        ));
    }
    let mut probs = Vec::with_capacity(effects.len());
    for (idx, raw) in effects.iter().enumerate() {
        if raw.len() != dimension * dimension {
            return Err(format!(
                "POVM effect {} expected {} entries, got {}",
                idx,
                dimension * dimension,
                raw.len()
            ));
        }
        // Tr(rho * M) = sum_{r, c} rho_{r, c} * M_{c, r}
        let mut tr = Complex::ZERO;
        for r in 0..dimension {
            for c in 0..dimension {
                let m_cr = raw[c * dimension + r];
                tr += reduced.get(r, c) * Complex::new(m_cr.get_real(), m_cr.get_imag());
            }
        }
        probs.push(tr.get_re().max(0.0));
    }
    Ok(probs)
}

/// Computes a bitmask with bits set for every `QubitId` in `qubits`.
///
/// @param qubits Slice of target qubits.
/// @return Bitmask covering all listed qubits.
#[inline]
pub fn build_qubit_mask(qubits: &[QubitId]) -> usize {
    let mut mask = 0usize;
    for q in qubits {
        mask |= 1usize << q.get_index();
    }
    mask
}

/// Scatters bits of `sub_idx` onto `qubits` in big-endian tensor order (`qubits[0]` = MSB).
///
/// @param base Spectator basis index with all bits in `qubits` cleared.
/// @param qubits Ordered target subsystem qubits.
/// @param sub_idx Big-endian computational basis index in `0..2^k`.
/// @return Full basis index in the composite Hilbert space.
#[inline]
pub fn scatter_big_endian(base: usize, qubits: &[QubitId], sub_idx: usize) -> usize {
    let k = qubits.len();
    let mut full = base;
    for (pos, q) in qubits.iter().enumerate() {
        let shift = k - 1 - pos;
        if ((sub_idx >> shift) & 1) != 0 {
            full |= 1usize << q.get_index();
        }
    }
    full
}

/// Scatters bits of `sub_idx` onto `qubits` in little-endian order (`qubits[0]` = LSB).
///
/// @param base Spectator basis index with all bits in `qubits` cleared.
/// @param qubits Ordered target subsystem qubits.
/// @param sub_idx Little-endian computational basis index in `0..2^k`.
/// @return Full basis index in the composite Hilbert space.
#[inline]
fn scatter_little_endian(base: usize, qubits: &[QubitId], sub_idx: usize) -> usize {
    let mut full = base;
    for (pos, q) in qubits.iter().enumerate() {
        if ((sub_idx >> pos) & 1) != 0 {
            full |= 1usize << q.get_index();
        }
    }
    full
}

/// Dispatches big-endian or little-endian bit scattering onto `qubits`.
///
/// @param base Spectator basis index.
/// @param qubits Target subsystem qubits.
/// @param sub_idx Sub-register basis index.
/// @param big_endian `true` for big-endian tensor order, `false` for little-endian.
/// @return Full composite basis index.
#[inline]
fn scatter_index(base: usize, qubits: &[QubitId], sub_idx: usize, big_endian: bool) -> usize {
    if big_endian {
        scatter_big_endian(base, qubits, sub_idx)
    } else {
        scatter_little_endian(base, qubits, sub_idx)
    }
}
