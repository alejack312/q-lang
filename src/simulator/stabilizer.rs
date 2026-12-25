//! Aaronson–Gottesman (2004) CHP bit-packed stabilizer tableau simulator and Clifford verifier.
//!
//! Simulates arbitrary Clifford circuits (including mid-circuit projective measurement,
//! active reset, and runtime classical feedback) in $O(n^2)$ memory and $O(n^2 / 64)$
//! word-parallel bit operations per measurement, scaling smoothly past 1,000+ qubits.
//! Also provides exact polynomial-time Clifford equivalence checking via canonical
//! $\mathbb{F}_2$ Reduced Row Echelon Form (RREF) over the stabilizer group and full
//! $2n$-row Heisenberg Pauli conjugation.
//!
//! @author Ramiro Labs / q-lang contributors
//! @depends ir::circuit, simulator::sampler, std::collections::BTreeMap, std::f64::consts::PI

use crate::ir::circuit::{Circuit, Gate, Op, QubitId};
use crate::simulator::sampler::Sampler;
use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::PI;

/// Angular tolerance used when recognizing Clifford rotation multiples of $\pi/2$ and $\pi$.
const CLIFFORD_ANGLE_TOLERANCE: f64 = 1e-10;

/// Canonical Reduced Row Echelon Form (RREF) representation of an $n$-qubit stabilizer group.
///
/// Two $n$-qubit stabilizer states are equal up to global phase if and only if their
/// `CanonicalStabilizerBasis` values are identical bit-for-bit (including generator signs).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CanonicalStabilizerBasis {
    num_qubits: usize,
    words_per_row: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<u8>,
}

impl CanonicalStabilizerBasis {
    /// Returns the number of qubits represented by this canonical stabilizer basis.
    ///
    /// @return Qubit count $n$.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the packed X-matrix bitset rows ($n$ rows of `words_per_row` words).
    ///
    /// @return Slice of `u64` words.
    pub fn get_x_bits(&self) -> &[u64] {
        &self.x
    }

    /// Returns the packed Z-matrix bitset rows ($n$ rows of `words_per_row` words).
    ///
    /// @return Slice of `u64` words.
    pub fn get_z_bits(&self) -> &[u64] {
        &self.z
    }

    /// Returns the canonical generator sign bits (`0` for $+1$, `1` for $-1$).
    ///
    /// @return Slice of sign bits of length $n$.
    pub fn get_phases(&self) -> &[u8] {
        &self.r
    }
}

/// Bit-packed Aaronson–Gottesman CHP symplectic tableau for an $n$-qubit stabilizer state.
///
/// Stores $2n$ Pauli rows:
/// - Rows $0 \dots n-1$: destabilizer generators $R_0, \dots, R_{n-1}$.
/// - Rows $n \dots 2n-1$: stabilizer generators $R_n, \dots, R_{2n-1}$.
///
/// Each row $i$ encodes $(-1)^{r_i} \bigotimes_{j=0}^{n-1} \sigma(x_{ij}, z_{ij})$ where
/// $(0,0) \mapsto I$, $(1,0) \mapsto X$, $(0,1) \mapsto Z$, and $(1,1) \mapsto Y = iXZ$.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StabilizerTableau {
    num_qubits: usize,
    words_per_row: usize,
    x: Vec<u64>,
    z: Vec<u64>,
    r: Vec<u8>,
    x_count: Vec<u32>,
}

impl StabilizerTableau {
    /// Initializes an `num_qubits` tableau in the computational zero state $|0\dots 0\rangle$.
    ///
    /// Destabilizer $i$ is initialized to $+X_i$ and stabilizer $n+i$ to $+Z_i$.
    ///
    /// @param num_qubits Number of qubits $n$.
    /// @return Initialized `StabilizerTableau`.
    pub fn new(num_qubits: usize) -> Self {
        let words_per_row = num_qubits.div_ceil(64);
        let total_rows = 2 * num_qubits;
        let mut x = vec![0u64; total_rows * words_per_row];
        let mut z = vec![0u64; total_rows * words_per_row];
        let r = vec![0u8; total_rows];
        let mut x_count = vec![0u32; total_rows];

        for q in 0..num_qubits {
            let word = q >> 6;
            let mask = 1u64 << (q & 63);
            // Destabilizer q = +X_q
            x[q * words_per_row + word] |= mask;
            x_count[q] = 1;
            // Stabilizer n + q = +Z_q
            z[(num_qubits + q) * words_per_row + word] |= mask;
        }

        Self {
            num_qubits,
            words_per_row,
            x,
            z,
            r,
            x_count,
        }
    }

    /// Returns the number of qubits tracked by this tableau.
    ///
    /// @return Qubit count $n$.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Reads the $x_{row, qubit}$ bit (`0` or `1`).
    ///
    /// @param row Row index in `0..2n`.
    /// @param qubit Qubit index in `0..n`.
    /// @return Bit value `0` or `1`.
    #[inline]
    pub fn get_x_bit(&self, row: usize, qubit: usize) -> u8 {
        let w = self.x[row * self.words_per_row + (qubit >> 6)];
        ((w >> (qubit & 63)) & 1) as u8
    }

    /// Reads the $z_{row, qubit}$ bit (`0` or `1`).
    ///
    /// @param row Row index in `0..2n`.
    /// @param qubit Qubit index in `0..n`.
    /// @return Bit value `0` or `1`.
    #[inline]
    pub fn get_z_bit(&self, row: usize, qubit: usize) -> u8 {
        let w = self.z[row * self.words_per_row + (qubit >> 6)];
        ((w >> (qubit & 63)) & 1) as u8
    }

    /// Reads the sign bit $r_{row}$ (`0` for $+1$, `1` for $-1$).
    ///
    /// @param row Row index in `0..2n`.
    /// @return Phase sign bit `0` or `1`.
    #[inline]
    pub fn get_phase_bit(&self, row: usize) -> u8 {
        self.r[row]
    }

    /// Applies Hadamard gate $H$ to qubit `a`.
    ///
    /// Conjugates $X_a \leftrightarrow Z_a$ and $Y_a \mapsto -Y_a$.
    ///
    /// @param a Target qubit index in `0..n`.
    pub fn apply_h(&mut self, a: usize) {
        let word = a >> 6;
        let mask = 1u64 << (a & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let idx = row * stride + word;
            let xb = (self.x[idx] & mask) != 0;
            let zb = (self.z[idx] & mask) != 0;
            if xb && zb {
                self.r[row] ^= 1;
            }
            if xb != zb {
                self.x[idx] ^= mask;
                self.z[idx] ^= mask;
                if xb {
                    self.x_count[row] -= 1;
                } else {
                    self.x_count[row] += 1;
                }
            }
        }
    }

    /// Applies Phase gate $S = \text{diag}(1, i)$ to qubit `a`.
    ///
    /// Conjugates $X_a \mapsto Y_a$, $Z_a \mapsto Z_a$, and $Y_a \mapsto -X_a$.
    ///
    /// @param a Target qubit index in `0..n`.
    pub fn apply_s(&mut self, a: usize) {
        let word = a >> 6;
        let mask = 1u64 << (a & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let idx = row * stride + word;
            let xb = (self.x[idx] & mask) != 0;
            if xb {
                let zb = (self.z[idx] & mask) != 0;
                if zb {
                    self.r[row] ^= 1;
                }
                self.z[idx] ^= mask;
            }
        }
    }

    /// Applies inverse Phase gate $S^\dagger = \text{diag}(1, -i)$ to qubit `a`.
    ///
    /// Conjugates $X_a \mapsto -Y_a$, $Z_a \mapsto Z_a$, and $Y_a \mapsto +X_a$.
    ///
    /// @param a Target qubit index in `0..n`.
    pub fn apply_sdg(&mut self, a: usize) {
        let word = a >> 6;
        let mask = 1u64 << (a & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let idx = row * stride + word;
            let xb = (self.x[idx] & mask) != 0;
            if xb {
                let zb = (self.z[idx] & mask) != 0;
                if !zb {
                    self.r[row] ^= 1;
                }
                self.z[idx] ^= mask;
            }
        }
    }

    /// Applies Pauli-$X$ gate to qubit `a` ($Z_a \mapsto -Z_a, Y_a \mapsto -Y_a$).
    ///
    /// @param a Target qubit index in `0..n`.
    pub fn apply_x(&mut self, a: usize) {
        let word = a >> 6;
        let mask = 1u64 << (a & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            if (self.z[row * stride + word] & mask) != 0 {
                self.r[row] ^= 1;
            }
        }
    }

    /// Applies Pauli-$Y$ gate to qubit `a` ($X_a \mapsto -X_a, Z_a \mapsto -Z_a$).
    ///
    /// @param a Target qubit index in `0..n`.
    pub fn apply_y(&mut self, a: usize) {
        let word = a >> 6;
        let mask = 1u64 << (a & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let idx = row * stride + word;
            let xb = (self.x[idx] & mask) != 0;
            let zb = (self.z[idx] & mask) != 0;
            if xb ^ zb {
                self.r[row] ^= 1;
            }
        }
    }

    /// Applies Pauli-$Z$ gate to qubit `a` ($X_a \mapsto -X_a, Y_a \mapsto -Y_a$).
    ///
    /// @param a Target qubit index in `0..n`.
    pub fn apply_z(&mut self, a: usize) {
        let word = a >> 6;
        let mask = 1u64 << (a & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            if (self.x[row * stride + word] & mask) != 0 {
                self.r[row] ^= 1;
            }
        }
    }

    /// Applies Controlled-NOT gate $\text{CX}(\text{control}, \text{target})$.
    ///
    /// @param control Control qubit index in `0..n`.
    /// @param target Target qubit index in `0..n` (must differ from `control`).
    pub fn apply_cx(&mut self, control: usize, target: usize) {
        debug_assert_ne!(control, target, "CX control and target must be distinct");
        let wc = control >> 6;
        let mc = 1u64 << (control & 63);
        let wt = target >> 6;
        let mt = 1u64 << (target & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let base = row * stride;
            let xc = (self.x[base + wc] & mc) != 0;
            let zt = (self.z[base + wt] & mt) != 0;
            if xc && zt {
                let xt = (self.x[base + wt] & mt) != 0;
                let zc = (self.z[base + wc] & mc) != 0;
                if !(xt ^ zc) {
                    self.r[row] ^= 1;
                }
            }
            if xc {
                if (self.x[base + wt] & mt) != 0 {
                    self.x_count[row] -= 1;
                } else {
                    self.x_count[row] += 1;
                }
                self.x[base + wt] ^= mt;
            }
            if zt {
                self.z[base + wc] ^= mc;
            }
        }
    }

    /// Applies Controlled-$Z$ gate $\text{CZ}(a, b)$.
    ///
    /// @param a First qubit index in `0..n`.
    /// @param b Second qubit index in `0..n` (must differ from `a`).
    pub fn apply_cz(&mut self, a: usize, b: usize) {
        debug_assert_ne!(a, b, "CZ qubits must be distinct");
        let wa = a >> 6;
        let ma = 1u64 << (a & 63);
        let wb = b >> 6;
        let mb = 1u64 << (b & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let base = row * stride;
            let xa = (self.x[base + wa] & ma) != 0;
            let xb = (self.x[base + wb] & mb) != 0;
            if xa && xb {
                let za = (self.z[base + wa] & ma) != 0;
                let zb = (self.z[base + wb] & mb) != 0;
                if za ^ zb {
                    self.r[row] ^= 1;
                }
            }
            if xb {
                self.z[base + wa] ^= ma;
            }
            if xa {
                self.z[base + wb] ^= mb;
            }
        }
    }

    /// Applies two-qubit SWAP gate exchanging columns `a` and `b` across all rows.
    ///
    /// @param a First qubit index in `0..n`.
    /// @param b Second qubit index in `0..n`.
    pub fn apply_swap(&mut self, a: usize, b: usize) {
        if a == b {
            return;
        }
        let wa = a >> 6;
        let ma = 1u64 << (a & 63);
        let wb = b >> 6;
        let mb = 1u64 << (b & 63);
        let stride = self.words_per_row;
        let rows = 2 * self.num_qubits;

        for row in 0..rows {
            let base = row * stride;
            let xa = (self.x[base + wa] & ma) != 0;
            let xb = (self.x[base + wb] & mb) != 0;
            if xa != xb {
                self.x[base + wa] ^= ma;
                self.x[base + wb] ^= mb;
            }
            let za = (self.z[base + wa] & ma) != 0;
            let zb = (self.z[base + wb] & mb) != 0;
            if za != zb {
                self.z[base + wa] ^= ma;
                self.z[base + wb] ^= mb;
            }
        }
    }

    /// Applies an arbitrary IR `Gate` if it belongs to the Clifford group.
    ///
    /// Recognizes all standard Clifford gates (`H`, `X`, `Y`, `Z`, `S`, `Sdg`, `Cx`, `Cz`, `Swap`)
    /// as well as Clifford rotation multiples of $\pi/2$ for `Rx`, `Ry`, `Rz`, `Phase` and
    /// multiples of $\pi$ for `CPhase`.
    ///
    /// @param gate IR `Gate` instruction.
    /// @return `Ok(())` on success, or `Err(String)` for non-Clifford or out-of-bounds gates.
    pub fn apply_clifford_gate(&mut self, gate: &Gate) -> Result<(), String> {
        self.validate_gate_qubits(gate)?;
        match gate {
            Gate::H(q) => self.apply_h(q.get_index()),
            Gate::X(q) => self.apply_x(q.get_index()),
            Gate::Y(q) => self.apply_y(q.get_index()),
            Gate::Z(q) => self.apply_z(q.get_index()),
            Gate::S(q) => self.apply_s(q.get_index()),
            Gate::Sdg(q) => self.apply_sdg(q.get_index()),
            Gate::Cx { control, target } => {
                if control == target {
                    return Err(format!("CX gate has identical control and target {}", control));
                }
                self.apply_cx(control.get_index(), target.get_index());
            }
            Gate::Cz { control, target } => {
                if control == target {
                    return Err(format!("CZ gate has identical qubits {}", control));
                }
                self.apply_cz(control.get_index(), target.get_index());
            }
            Gate::Swap(a, b) => self.apply_swap(a.get_index(), b.get_index()),
            Gate::Rz(q, theta) | Gate::Phase(q, theta) => {
                let k = clifford_quarter_turns(*theta).ok_or_else(|| {
                    format!(
                        "Non-Clifford Z/Phase angle {:.6} rad on {} (must be a multiple of pi/2)",
                        theta, q
                    )
                })?;
                self.apply_rz_quarter_turns(q.get_index(), k);
            }
            Gate::Rx(q, theta) => {
                let k = clifford_quarter_turns(*theta).ok_or_else(|| {
                    format!(
                        "Non-Clifford Rx angle {:.6} rad on {} (must be a multiple of pi/2)",
                        theta, q
                    )
                })?;
                let idx = q.get_index();
                match k {
                    0 => {}
                    1 => {
                        self.apply_h(idx);
                        self.apply_s(idx);
                        self.apply_h(idx);
                    }
                    2 => self.apply_x(idx),
                    3 => {
                        self.apply_h(idx);
                        self.apply_sdg(idx);
                        self.apply_h(idx);
                    }
                    _ => unreachable!(),
                }
            }
            Gate::Ry(q, theta) => {
                let k = clifford_quarter_turns(*theta).ok_or_else(|| {
                    format!(
                        "Non-Clifford Ry angle {:.6} rad on {} (must be a multiple of pi/2)",
                        theta, q
                    )
                })?;
                let idx = q.get_index();
                match k {
                    0 => {}
                    1 => {
                        self.apply_sdg(idx);
                        self.apply_h(idx);
                        self.apply_s(idx);
                        self.apply_h(idx);
                        self.apply_s(idx);
                    }
                    2 => self.apply_y(idx),
                    3 => {
                        self.apply_sdg(idx);
                        self.apply_h(idx);
                        self.apply_sdg(idx);
                        self.apply_h(idx);
                        self.apply_s(idx);
                    }
                    _ => unreachable!(),
                }
            }
            Gate::CPhase {
                control,
                target,
                angle,
            } => {
                if control == target {
                    return Err(format!("CPhase gate has identical qubits {}", control));
                }
                let k = clifford_half_turns(*angle).ok_or_else(|| {
                    format!(
                        "Non-Clifford CPhase angle {:.6} rad (must be a multiple of pi)",
                        angle
                    )
                })?;
                if k == 1 {
                    self.apply_cz(control.get_index(), target.get_index());
                }
            }
            other => {
                return Err(format!(
                    "Gate {:?} is not supported by the Clifford stabilizer simulator",
                    other
                ));
            }
        }
        Ok(())
    }

    /// Probes whether computational-basis measurement of `qubit` is deterministic without mutating state.
    ///
    /// @param qubit Qubit index in `0..n`.
    /// @return `Some(0)` or `Some(1)` if deterministic, or `None` if 50/50 random.
    pub fn peek_z_expectation(&self, qubit: usize) -> Option<u8> {
        let word = qubit >> 6;
        let mask = 1u64 << (qubit & 63);
        let stride = self.words_per_row;
        let n = self.num_qubits;

        for row in n..(2 * n) {
            if (self.x[row * stride + word] & mask) != 0 {
                return None;
            }
        }
        Some(self.compute_deterministic_z_outcome(qubit))
    }

    /// Performs an exact projective computational-basis ($Z$) measurement on `qubit`.
    ///
    /// Distinguishes deterministic outcomes (via rowsum over destabilizers with $x_{i,a} = 1$)
    /// from genuinely random 50/50 outcomes sampled from `rng`, updating the tableau in-place
    /// per Aaronson–Gottesman (2004).
    ///
    /// @param qubit Target qubit index in `0..n`.
    /// @param rng Deterministic seeded `Sampler`.
    /// @return Measured classical bit `0` or `1`.
    pub fn measure_z(&mut self, qubit: usize, rng: &mut Sampler) -> u8 {
        let word = qubit >> 6;
        let mask = 1u64 << (qubit & 63);
        let stride = self.words_per_row;
        let n = self.num_qubits;

        // 1. Find smallest stabilizer row p in [n, 2n) with x_{p, qubit} == 1.
        let mut pivot = None;
        for row in n..(2 * n) {
            if (self.x[row * stride + word] & mask) != 0 {
                pivot = Some(row);
                break;
            }
        }

        if let Some(p) = pivot {
            // Random outcome (50/50): clear x_{i, qubit} on every other row i != p, i != p - n.
            let destab_p = p - n;
            for i in 0..(2 * n) {
                if i != p && i != destab_p && (self.x[i * stride + word] & mask) != 0 {
                    self.rowsum(i, p);
                }
            }

            // Copy stabilizer row p into destabilizer row (p - n).
            let src_start = p * stride;
            let dst_start = destab_p * stride;
            for w in 0..stride {
                self.x[dst_start + w] = self.x[src_start + w];
                self.z[dst_start + w] = self.z[src_start + w];
            }
            self.r[destab_p] = self.r[p];
            self.x_count[destab_p] = self.x_count[p];

            // Replace stabilizer row p with (-1)^outcome Z_qubit.
            for w in 0..stride {
                self.x[src_start + w] = 0;
                self.z[src_start + w] = 0;
            }
            self.z[src_start + word] = mask;
            let outcome = if rng.next_unit_f64() < 0.5 { 0u8 } else { 1u8 };
            self.r[p] = outcome;
            self.x_count[p] = 0;
            outcome
        } else {
            // Deterministic outcome: compute sign of +/- Z_qubit in the stabilizer group.
            self.compute_deterministic_z_outcome(qubit)
        }
    }

    /// Actively resets `qubit` to $|0\rangle$ by measuring $Z$ and applying $X$ if the outcome is `1`.
    ///
    /// @param qubit Target qubit index in `0..n`.
    /// @param rng Deterministic seeded `Sampler`.
    pub fn reset_z(&mut self, qubit: usize, rng: &mut Sampler) {
        if self.measure_z(qubit, rng) == 1 {
            self.apply_x(qubit);
        }
    }

    /// Executes a single full shot of a static or dynamic Clifford `circuit` and returns measured readouts.
    ///
    /// Each returned pair is `(readout_name, msb_first_bitstring)`. If the circuit declares no
    /// explicit `Readout`s, all `0..n` qubits are measured into a single `"all"` bitstring.
    ///
    /// @param circuit Core Quantum IR `Circuit` containing only Clifford gates and dynamic ops.
    /// @param rng Deterministic seeded `Sampler`.
    /// @return `Ok(Vec<(String, String)>)` of readout bitstrings, or `Err(String)` if non-Clifford.
    pub fn execute_circuit_shot(
        circuit: &Circuit,
        rng: &mut Sampler,
    ) -> Result<Vec<(String, String)>, String> {
        let mut tab = Self::new(circuit.get_num_qubits());
        let mut cbits = vec![0u8; circuit.get_num_cbits()];
        tab.execute_ops(circuit.get_ops(), &mut cbits, rng)?;

        let readouts = circuit.get_readouts();
        if readouts.is_empty() {
            let all_qubits: Vec<QubitId> =
                (0..circuit.get_num_qubits()).map(QubitId::new).collect();
            let bits = tab.measure_qubit_bitstring(&all_qubits, rng);
            return Ok(vec![("all".to_string(), bits)]);
        }

        let mut results = Vec::with_capacity(readouts.len());
        for readout in readouts {
            let bits = tab.measure_qubit_bitstring(readout.get_qubits(), rng);
            results.push((readout.get_name().to_string(), bits));
        }
        Ok(results)
    }

    /// Executes a sequence of structured IR `Op` instructions on this tableau.
    ///
    /// @param ops Slice of `Op` instructions.
    /// @param cbits Mutable classical bit register indexed by `CBitId`.
    /// @param rng Deterministic seeded `Sampler`.
    /// @return `Ok(())` or `Err(String)` if a non-Clifford gate is encountered.
    pub fn execute_ops(
        &mut self,
        ops: &[Op],
        cbits: &mut [u8],
        rng: &mut Sampler,
    ) -> Result<(), String> {
        for op in ops {
            match op {
                Op::Gate(gate) => self.apply_clifford_gate(gate)?,
                Op::MeasureBit { qubit, target } => {
                    let q = qubit.get_index();
                    if q >= self.num_qubits {
                        return Err(format!(
                            "MeasureBit qubit {} out of bounds for {}-qubit tableau",
                            q, self.num_qubits
                        ));
                    }
                    let bit = self.measure_z(q, rng);
                    if let Some(slot) = cbits.get_mut(target.get_index()) {
                        *slot = bit;
                    }
                }
                Op::Reset(qubit) => {
                    let q = qubit.get_index();
                    if q >= self.num_qubits {
                        return Err(format!(
                            "Reset qubit {} out of bounds for {}-qubit tableau",
                            q, self.num_qubits
                        ));
                    }
                    self.reset_z(q, rng);
                }
                Op::IfBit {
                    condition,
                    then_ops,
                    else_ops,
                } => {
                    if condition.evaluate(cbits) {
                        self.execute_ops(then_ops, cbits, rng)?;
                    } else {
                        self.execute_ops(else_ops, cbits, rng)?;
                    }
                }
                Op::WhileBit {
                    condition,
                    max_iterations,
                    body,
                } => {
                    let mut iters = 0usize;
                    while condition.evaluate(cbits) && iters < *max_iterations {
                        self.execute_ops(body, cbits, rng)?;
                        iters += 1;
                    }
                }
            }
        }
        Ok(())
    }

    /// Computes the unique canonical $\mathbb{F}_2$ Reduced Row Echelon Form (RREF) of the
    /// $n \times 2n$ stabilizer subgroup, tracking exact generator phase signs via `rowsum`.
    ///
    /// Runs in $O(n^3 / 64)$ bit-packed word operations.
    ///
    /// @return Canonical `CanonicalStabilizerBasis`.
    pub fn canonical_stabilizer_basis(&self) -> CanonicalStabilizerBasis {
        let n = self.num_qubits;
        let stride = self.words_per_row;
        let stab_offset = n * stride;

        let mut sx = self.x[stab_offset..].to_vec();
        let mut sz = self.z[stab_offset..].to_vec();
        let mut sr = self.r[n..].to_vec();

        let mut pivot_row = 0usize;
        for col in 0..(2 * n) {
            if pivot_row >= n {
                break;
            }
            let is_z_col = col >= n;
            let q = if is_z_col { col - n } else { col };
            let word = q >> 6;
            let mask = 1u64 << (q & 63);

            // Locate first row >= pivot_row having bit (row, col) == 1.
            let mut found = None;
            for row in pivot_row..n {
                let val = if is_z_col {
                    sz[row * stride + word] & mask
                } else {
                    sx[row * stride + word] & mask
                };
                if val != 0 {
                    found = Some(row);
                    break;
                }
            }

            let Some(p) = found else {
                continue;
            };

            if p != pivot_row {
                swap_packed_rows(&mut sx, &mut sz, &mut sr, stride, pivot_row, p);
            }

            // Eliminate column `col` from every other row above and below `pivot_row`.
            for row in 0..n {
                if row == pivot_row {
                    continue;
                }
                let val = if is_z_col {
                    sz[row * stride + word] & mask
                } else {
                    sx[row * stride + word] & mask
                };
                if val != 0 {
                    rowsum_packed(&mut sx, &mut sz, &mut sr, stride, row, pivot_row);
                }
            }

            pivot_row += 1;
        }

        CanonicalStabilizerBasis {
            num_qubits: n,
            words_per_row: stride,
            x: sx,
            z: sz,
            r: sr,
        }
    }

    /// Tests exact Clifford **state** equivalence (up to global phase) via canonical RREF.
    ///
    /// @param other Another `StabilizerTableau` to compare against.
    /// @return `true` iff both tableaux stabilize the exact same quantum state.
    pub fn is_equivalent_to(&self, other: &Self) -> bool {
        if self.num_qubits != other.num_qubits {
            return false;
        }
        self.canonical_stabilizer_basis() == other.canonical_stabilizer_basis()
    }

    /// Tests exact Clifford **unitary** equivalence (up to global phase) by comparing all
    /// $2n$ Heisenberg-conjugated Pauli images $U X_j U^\dagger$ and $U Z_j U^\dagger$.
    ///
    /// @param other Another `StabilizerTableau` produced by a unitary Clifford circuit.
    /// @return `true` iff both tableaux represent the exact same Clifford unitary up to global phase.
    pub fn is_unitary_equivalent_to(&self, other: &Self) -> bool {
        self.num_qubits == other.num_qubits
            && self.x == other.x
            && self.z == other.z
            && self.r == other.r
    }

    /// Applies $R_z(k \cdot \pi/2)$ modulo global phase to qubit `q`.
    ///
    /// @param q Target qubit index.
    /// @param quarter_turns Quarter-turn count in `0..4`.
    fn apply_rz_quarter_turns(&mut self, q: usize, quarter_turns: u8) {
        match quarter_turns & 3 {
            0 => {}
            1 => self.apply_s(q),
            2 => self.apply_z(q),
            3 => self.apply_sdg(q),
            _ => unreachable!(),
        }
    }

    /// Validates that every qubit referenced by `gate` lies in `0..self.num_qubits`.
    ///
    /// @param gate Gate to validate.
    /// @return `Ok(())` or `Err(String)` if out of bounds.
    fn validate_gate_qubits(&self, gate: &Gate) -> Result<(), String> {
        for q in gate.get_qubits() {
            if q.get_index() >= self.num_qubits {
                return Err(format!(
                    "Qubit {} out of bounds for {}-qubit StabilizerTableau",
                    q, self.num_qubits
                ));
            }
        }
        Ok(())
    }

    /// Computes the deterministic $Z$-measurement outcome on `qubit` via word-parallel rowsum.
    ///
    /// Uses an $O(n)$ diagonal fast path when every contributing stabilizer has zero $X$ bits
    /// (zero Pauli $i$-phase factors), falling back to full word-parallel `rowsum_into_buffer`
    /// when any contributing stabilizer has $X$ or $Y$ components.
    ///
    /// @param qubit Target qubit index in `0..n`.
    /// @return Deterministic bit `0` ($+Z_a$) or `1` ($-Z_a$).
    fn compute_deterministic_z_outcome(&self, qubit: usize) -> u8 {
        let word = qubit >> 6;
        let mask = 1u64 << (qubit & 63);
        let stride = self.words_per_row;
        let n = self.num_qubits;

        // O(n) fast path when all contributing stabilizers are Z-diagonal (x_count == 0).
        let mut xor_sign = 0u8;
        let mut all_z_only = true;
        for i in 0..n {
            if (self.x[i * stride + word] & mask) != 0 {
                let stab = i + n;
                if self.x_count[stab] != 0 {
                    all_z_only = false;
                    break;
                }
                xor_sign ^= self.r[stab];
            }
        }
        if all_z_only {
            return xor_sign;
        }

        let mut acc_x = vec![0u64; stride];
        let mut acc_z = vec![0u64; stride];
        let mut acc_r = 0u8;

        for i in 0..n {
            if (self.x[i * stride + word] & mask) != 0 {
                let stab = i + n;
                let stab_off = stab * stride;
                rowsum_into_buffer(
                    &mut acc_x,
                    &mut acc_z,
                    &mut acc_r,
                    &self.x[stab_off..stab_off + stride],
                    &self.z[stab_off..stab_off + stride],
                    self.r[stab],
                );
            }
        }
        acc_r
    }

    /// Multiplies row `i` into row `h` ($R_h \leftarrow R_i \cdot R_h$) using exact bitwise phase arithmetic.
    ///
    /// @param h Destination row index in `0..2n`.
    /// @param i Source commuting row index in `0..2n`.
    fn rowsum(&mut self, h: usize, i: usize) {
        let new_x_pop = rowsum_packed(
            &mut self.x,
            &mut self.z,
            &mut self.r,
            self.words_per_row,
            h,
            i,
        );
        self.x_count[h] = new_x_pop;
    }

    /// Measures an ordered qubit slice and returns an MSB-first bitstring (`qubits[k-1]..qubits[0]`).
    ///
    /// @param qubits Ordered qubits (`qubits[0]` = LSB, matching `ReadoutOutcome::format_bitstring`).
    /// @param rng Deterministic seeded `Sampler`.
    /// @return Binary string of `'0'` and `'1'` characters.
    fn measure_qubit_bitstring(&mut self, qubits: &[QubitId], rng: &mut Sampler) -> String {
        let mut measured = Vec::with_capacity(qubits.len());
        for q in qubits {
            measured.push(self.measure_z(q.get_index(), rng));
        }
        let mut out = String::with_capacity(qubits.len());
        for &bit in measured.iter().rev() {
            out.push(if bit != 0 { '1' } else { '0' });
        }
        out
    }
}

/// Readout histogram produced by multi-shot CHP stabilizer simulation (supports 1,000+ qubits).
#[derive(Debug, Clone)]
pub struct StabilizerReadoutSummary {
    name: String,
    num_qubits: usize,
    counts: BTreeMap<String, usize>,
    most_likely_bitstring: String,
    most_likely_probability: f64,
}

impl StabilizerReadoutSummary {
    /// Returns the readout name.
    ///
    /// @return Readout name slice.
    pub fn get_name(&self) -> &str {
        &self.name
    }

    /// Returns the number of qubits in this readout.
    ///
    /// @return Qubit width.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns observed bitstring counts keyed by MSB-first binary string.
    ///
    /// @return Reference to `BTreeMap<String, usize>`.
    pub fn get_counts(&self) -> &BTreeMap<String, usize> {
        &self.counts
    }

    /// Returns the most frequently sampled bitstring.
    ///
    /// @return Bitstring slice.
    pub fn get_most_likely_bitstring(&self) -> &str {
        &self.most_likely_bitstring
    }

    /// Returns the empirical frequency of the most frequently sampled bitstring.
    ///
    /// @return Empirical probability in `[0.0, 1.0]`.
    pub fn get_most_likely_probability(&self) -> f64 {
        self.most_likely_probability
    }
}

/// Complete report emitted by multi-shot CHP stabilizer simulation.
#[derive(Debug, Clone)]
pub struct StabilizerSimulationReport {
    num_qubits: usize,
    gate_count: usize,
    depth: usize,
    shots: usize,
    seed: u64,
    is_dynamic: bool,
    readouts: Vec<StabilizerReadoutSummary>,
}

impl StabilizerSimulationReport {
    /// Returns the number of simulated qubits.
    ///
    /// @return Qubit count.
    pub fn get_num_qubits(&self) -> usize {
        self.num_qubits
    }

    /// Returns the total gate count in the simulated circuit.
    ///
    /// @return Gate count.
    pub fn get_gate_count(&self) -> usize {
        self.gate_count
    }

    /// Returns the circuit depth in instruction layers.
    ///
    /// @return Circuit depth.
    pub fn get_depth(&self) -> usize {
        self.depth
    }

    /// Returns the number of sampled shots.
    ///
    /// @return Shot count.
    pub fn get_shots(&self) -> usize {
        self.shots
    }

    /// Returns the PRNG seed used.
    ///
    /// @return 64-bit seed.
    pub fn get_seed(&self) -> u64 {
        self.seed
    }

    /// Returns `true` if the circuit contained dynamic mid-circuit operations.
    ///
    /// @return Dynamic circuit flag.
    pub fn is_dynamic(&self) -> bool {
        self.is_dynamic
    }

    /// Returns all sampled readout histograms.
    ///
    /// @return Slice of `StabilizerReadoutSummary`.
    pub fn get_readouts(&self) -> &[StabilizerReadoutSummary] {
        &self.readouts
    }

    /// Serializes this stabilizer simulation report to compact JSON.
    ///
    /// @return Valid UTF-8 JSON object string.
    pub fn to_json(&self) -> String {
        let mut readouts_json = Vec::with_capacity(self.readouts.len());
        for ro in &self.readouts {
            let counts_json: Vec<String> = ro
                .counts
                .iter()
                .map(|(bits, cnt)| format!("\"{}\":{}", bits, cnt))
                .collect();
            readouts_json.push(format!(
                "{{\"name\":\"{}\",\"numQubits\":{},\"mostLikelyBitstring\":\"{}\",\"mostLikelyProbability\":{:.8},\"counts\":{{{}}}}}",
                escape_json_string(&ro.name),
                ro.num_qubits,
                ro.most_likely_bitstring,
                ro.most_likely_probability,
                counts_json.join(",")
            ));
        }
        format!(
            "{{\"backend\":\"chp_stabilizer\",\"numQubits\":{},\"gateCount\":{},\"depth\":{},\"shots\":{},\"seed\":{},\"isDynamic\":{},\"readouts\":[{}]}}",
            self.num_qubits,
            self.gate_count,
            self.depth,
            self.shots,
            self.seed,
            self.is_dynamic,
            readouts_json.join(",")
        )
    }
}

/// Returns `true` if a single IR `Gate` belongs to the Clifford group.
///
/// @param gate IR `Gate` to inspect.
/// @return `true` for Clifford gates and Clifford rotation multiples, `false` otherwise.
pub fn is_clifford_gate(gate: &Gate) -> bool {
    match gate {
        Gate::H(_)
        | Gate::X(_)
        | Gate::Y(_)
        | Gate::Z(_)
        | Gate::S(_)
        | Gate::Sdg(_)
        | Gate::Cx { .. }
        | Gate::Cz { .. }
        | Gate::Swap(_, _) => true,
        Gate::Rx(_, theta)
        | Gate::Ry(_, theta)
        | Gate::Rz(_, theta)
        | Gate::Phase(_, theta) => clifford_quarter_turns(*theta).is_some(),
        Gate::CPhase { angle, .. } => clifford_half_turns(*angle).is_some(),
        _ => false,
    }
}

/// Returns `true` if every operation in `circuit` (recursively across control flow) is Clifford-simulable.
///
/// Accepts Clifford `Gate`s, `MeasureBit`, `Reset`, `IfBit`, and `WhileBit`; rejects non-Clifford
/// rotations, `T`/`Tdg`, `Ccx`, opaque unitaries, and Kraus channels.
///
/// @param circuit Core Quantum IR `Circuit` to inspect.
/// @return `true` if `circuit` can be simulated exactly by `StabilizerTableau`.
pub fn is_clifford_circuit(circuit: &Circuit) -> bool {
    ops_are_clifford(circuit.get_ops())
}

/// Simulates `shots` independent shots of a Clifford `circuit` using the CHP tableau simulator.
///
/// @param circuit Core Quantum IR Clifford `Circuit` (static or dynamic, 1 to 1,000+ qubits).
/// @param shots Number of independent measurement shots to execute.
/// @param seed Deterministic PRNG seed.
/// @return `Ok(StabilizerSimulationReport)` or `Err(String)` if `circuit` is non-Clifford.
pub fn run_stabilizer_simulation(
    circuit: &Circuit,
    shots: usize,
    seed: u64,
) -> Result<StabilizerSimulationReport, String> {
    if !is_clifford_circuit(circuit) {
        return Err(
            "Circuit contains non-Clifford gates and cannot be executed on the CHP stabilizer simulator"
                .to_string(),
        );
    }

    let mut rng = Sampler::from_seed(seed);
    let readout_specs: Vec<(String, usize)> = if circuit.get_readouts().is_empty() {
        vec![("all".to_string(), circuit.get_num_qubits())]
    } else {
        circuit
            .get_readouts()
            .iter()
            .map(|r| (r.get_name().to_string(), r.get_qubits().len()))
            .collect()
    };

    let mut histograms: Vec<BTreeMap<String, usize>> = vec![BTreeMap::new(); readout_specs.len()];

    if !circuit.is_dynamic() {
        // Static Clifford circuit: simulate unitary tableau ONCE and clone per shot!
        let mut base = StabilizerTableau::new(circuit.get_num_qubits());
        for gate in circuit.get_gates() {
            base.apply_clifford_gate(gate)?;
        }
        let readouts_ir = circuit.get_readouts();
        let all_qubits: Vec<QubitId> = (0..circuit.get_num_qubits()).map(QubitId::new).collect();

        for _ in 0..shots {
            let mut shot_tab = base.clone();
            if readouts_ir.is_empty() {
                let bits = shot_tab.measure_qubit_bitstring(&all_qubits, &mut rng);
                *histograms[0].entry(bits).or_insert(0) += 1;
            } else {
                for (idx, ro) in readouts_ir.iter().enumerate() {
                    let bits = shot_tab.measure_qubit_bitstring(ro.get_qubits(), &mut rng);
                    *histograms[idx].entry(bits).or_insert(0) += 1;
                }
            }
        }
    } else {
        for _ in 0..shots {
            let shot_results = StabilizerTableau::execute_circuit_shot(circuit, &mut rng)?;
            for (idx, (_, bitstring)) in shot_results.into_iter().enumerate() {
                if let Some(hist) = histograms.get_mut(idx) {
                    *hist.entry(bitstring).or_insert(0) += 1;
                }
            }
        }
    }

    let inv_shots = if shots > 0 { 1.0 / (shots as f64) } else { 0.0 };
    let mut readouts = Vec::with_capacity(readout_specs.len());
    for ((name, width), counts) in readout_specs.into_iter().zip(histograms.into_iter()) {
        let (most_likely_bitstring, best_count) = counts
            .iter()
            .max_by(|(b1, c1), (b2, c2)| c1.cmp(c2).then_with(|| b2.cmp(b1)))
            .map(|(b, &c)| (b.clone(), c))
            .unwrap_or_else(|| ("0".repeat(width), 0));
        readouts.push(StabilizerReadoutSummary {
            name,
            num_qubits: width,
            counts,
            most_likely_bitstring,
            most_likely_probability: (best_count as f64) * inv_shots,
        });
    }

    Ok(StabilizerSimulationReport {
        num_qubits: circuit.get_num_qubits(),
        gate_count: circuit.get_gates().len(),
        depth: circuit.compute_depth(),
        shots,
        seed,
        is_dynamic: circuit.is_dynamic(),
        readouts,
    })
}

/// Proves exact equivalence of two static unitary Clifford circuits in polynomial time ($O(n^3/64)$).
///
/// - When `final_layout` is `None`: verifies exact Clifford **unitary** equivalence up to global
///   phase across all $2n$ Heisenberg-conjugated Pauli generators ($U X_j U^\dagger$ and $U Z_j U^\dagger$).
/// - When `final_layout` is `Some(layout)`: verifies exact Clifford **state** equivalence from
///   $|0\dots 0\rangle$ under the logical-to-physical mapping `layout[logical] = physical` (with idle
///   physical qubits remaining in $|0\rangle$) via canonical $\mathbb{F}_2$ RREF.
///
/// @param c1 Reference logical Clifford `Circuit`.
/// @param c2 Candidate (optimized or SABRE-routed) Clifford `Circuit`.
/// @param final_layout Optional logical-to-physical qubit permutation $\pi$.
/// @return `Ok(true)` if provably equivalent, `Ok(false)` if provably non-equivalent, or `Err(String)` if non-Clifford/dynamic.
pub fn verify_clifford_equivalence(
    c1: &Circuit,
    c2: &Circuit,
    final_layout: Option<&[usize]>,
) -> Result<bool, String> {
    if c1.is_dynamic() || c2.is_dynamic() {
        return Err(
            "verify_clifford_equivalence requires static unitary Clifford circuits".to_string(),
        );
    }
    if !is_clifford_circuit(c1) || !is_clifford_circuit(c2) {
        return Err("verify_clifford_equivalence requires Clifford-only circuits".to_string());
    }

    match final_layout {
        None => {
            if c1.get_num_qubits() != c2.get_num_qubits() {
                return Ok(false);
            }
            let mut t1 = StabilizerTableau::new(c1.get_num_qubits());
            for gate in c1.get_gates() {
                t1.apply_clifford_gate(gate)?;
            }
            let mut t2 = StabilizerTableau::new(c2.get_num_qubits());
            for gate in c2.get_gates() {
                t2.apply_clifford_gate(gate)?;
            }
            Ok(t1.is_unitary_equivalent_to(&t2))
        }
        Some(layout) => {
            let n_logical = c1.get_num_qubits();
            let n_phys = c2.get_num_qubits();
            if layout.len() != n_logical {
                return Err(format!(
                    "final_layout length {} does not match logical qubit count {}",
                    layout.len(),
                    n_logical
                ));
            }
            let mut seen = BTreeSet::new();
            for &p in layout {
                if p >= n_phys {
                    return Err(format!(
                        "final_layout physical qubit {} out of bounds for {}-qubit circuit",
                        p, n_phys
                    ));
                }
                if !seen.insert(p) {
                    return Err(format!("Duplicate physical qubit {} in final_layout", p));
                }
            }

            let mut t1 = StabilizerTableau::new(n_logical);
            for gate in c1.get_gates() {
                t1.apply_clifford_gate(gate)?;
            }
            let mut t2 = StabilizerTableau::new(n_phys);
            for gate in c2.get_gates() {
                t2.apply_clifford_gate(gate)?;
            }

            let t1_lifted = lift_tableau_to_physical(&t1, n_phys, layout);
            Ok(t1_lifted.is_equivalent_to(&t2))
        }
    }
}

/// Lifts an $n_L$-qubit stabilizer tableau onto $n_P$ physical qubits via `layout`,
/// stabilizing every untouched physical qubit $p \notin \text{layout}$ with $+Z_p$.
///
/// @param logical Logical $n_L$-qubit `StabilizerTableau`.
/// @param n_phys Total physical qubit count $n_P \ge n_L$.
/// @param layout Injective logical-to-physical map (`layout[l] = p`).
/// @return Lifted $n_P$-qubit `StabilizerTableau`.
fn lift_tableau_to_physical(
    logical: &StabilizerTableau,
    n_phys: usize,
    layout: &[usize],
) -> StabilizerTableau {
    let n_logical = logical.num_qubits;
    let words = n_phys.div_ceil(64);
    let mut x = vec![0u64; 2 * n_phys * words];
    let mut z = vec![0u64; 2 * n_phys * words];
    let mut r = vec![0u8; 2 * n_phys];

    let mut used = vec![false; n_phys];
    for &p in layout {
        used[p] = true;
    }

    // Copy logical stabilizers into rows [n_phys .. n_phys + n_logical)
    // and logical destabilizers into rows [0 .. n_logical).
    for row in 0..n_logical {
        r[row] = logical.r[row];
        r[n_phys + row] = logical.r[n_logical + row];
        for (lq, &pq) in layout.iter().enumerate() {
            let pw = pq >> 6;
            let pm = 1u64 << (pq & 63);
            if logical.get_x_bit(row, lq) != 0 {
                x[row * words + pw] |= pm;
            }
            if logical.get_z_bit(row, lq) != 0 {
                z[row * words + pw] |= pm;
            }
            if logical.get_x_bit(n_logical + row, lq) != 0 {
                x[(n_phys + row) * words + pw] |= pm;
            }
            if logical.get_z_bit(n_logical + row, lq) != 0 {
                z[(n_phys + row) * words + pw] |= pm;
            }
        }
    }

    // Idle physical qubits remain in |0>: destabilizer +X_p, stabilizer +Z_p.
    let mut next_row = n_logical;
    for (pq, &is_used) in used.iter().enumerate() {
        if !is_used {
            let pw = pq >> 6;
            let pm = 1u64 << (pq & 63);
            x[next_row * words + pw] |= pm;
            z[(n_phys + next_row) * words + pw] |= pm;
            next_row += 1;
        }
    }

    let mut x_count = vec![0u32; 2 * n_phys];
    for row in 0..(2 * n_phys) {
        let off = row * words;
        let mut cnt = 0u32;
        for w in 0..words {
            cnt += x[off + w].count_ones();
        }
        x_count[row] = cnt;
    }

    StabilizerTableau {
        num_qubits: n_phys,
        words_per_row: words,
        x,
        z,
        r,
        x_count,
    }
}

/// Checks recursively whether every `Op` in `ops` is Clifford-simulable.
///
/// @param ops Slice of IR operations.
/// @return `true` iff all gates inside `ops` are Clifford.
fn ops_are_clifford(ops: &[Op]) -> bool {
    for op in ops {
        match op {
            Op::Gate(g) => {
                if !is_clifford_gate(g) {
                    return false;
                }
            }
            Op::MeasureBit { .. } | Op::Reset(_) => {}
            Op::IfBit {
                then_ops, else_ops, ..
            } => {
                if !ops_are_clifford(then_ops) || !ops_are_clifford(else_ops) {
                    return false;
                }
            }
            Op::WhileBit { body, .. } => {
                if !ops_are_clifford(body) {
                    return false;
                }
            }
        }
    }
    true
}

/// Tests whether `angle` is an integer multiple of $\pi/2$ and returns its residue modulo 4.
///
/// @param angle Rotation angle in radians.
/// @return `Some(k)` with $k \in \{0, 1, 2, 3\}$ if $\theta \equiv k \frac{\pi}{2} \pmod{2\pi}$, else `None`.
fn clifford_quarter_turns(angle: f64) -> Option<u8> {
    if !angle.is_finite() {
        return None;
    }
    let quarter = angle / (PI * 0.5);
    let rounded = quarter.round();
    if (quarter - rounded).abs() * (PI * 0.5) <= CLIFFORD_ANGLE_TOLERANCE {
        Some((rounded as i64).rem_euclid(4) as u8)
    } else {
        None
    }
}

/// Tests whether `angle` is an integer multiple of $\pi$ and returns its residue modulo 2.
///
/// @param angle Controlled-phase angle in radians.
/// @return `Some(0)` or `Some(1)` if $\theta \equiv k\pi \pmod{2\pi}$, else `None`.
fn clifford_half_turns(angle: f64) -> Option<u8> {
    if !angle.is_finite() {
        return None;
    }
    let half = angle / PI;
    let rounded = half.round();
    if (half - rounded).abs() * PI <= CLIFFORD_ANGLE_TOLERANCE {
        Some((rounded as i64).rem_euclid(2) as u8)
    } else {
        None
    }
}

/// Word-parallel Pauli row multiplication $R_h \leftarrow R_i \cdot R_h$ in a flat packed table.
///
/// @param x Packed X bitset buffer.
/// @param z Packed Z bitset buffer.
/// @param r Phase sign buffer (`0` = $+1$, `1` = $-1$).
/// @param stride Number of `u64` words per row.
/// @param h Destination row index.
/// @param i Source commuting row index.
/// @return Popcount of set X bits in updated row `h`.
fn rowsum_packed(
    x: &mut [u64],
    z: &mut [u64],
    r: &mut [u8],
    stride: usize,
    h: usize,
    i: usize,
) -> u32 {
    debug_assert_ne!(h, i, "rowsum destination and source must be distinct");
    let h_off = h * stride;
    let i_off = i * stride;
    let mut pos_i = 0i64;
    let mut neg_i = 0i64;
    let mut new_x_pop = 0u32;

    for w in 0..stride {
        let x1 = x[i_off + w];
        let z1 = z[i_off + w];
        let x2 = x[h_off + w];
        let z2 = z[h_off + w];

        // Pauli product exponent g(x1,z1,x2,z2) in {-1, 0, +1}:
        // +1 for YZ=iX (1,1,0,1), XY=iZ (1,0,1,1), ZX=iY (0,1,1,0)
        // -1 for YX=-iZ (1,1,1,0), XZ=-iY (1,0,0,1), ZY=-iX (0,1,1,1)
        let p_mask = (x1 & z1 & !x2 & z2) | (x1 & !z1 & x2 & z2) | (!x1 & z1 & x2 & !z2);
        let n_mask = (x1 & z1 & x2 & !z2) | (x1 & !z1 & !x2 & z2) | (!x1 & z1 & x2 & z2);

        pos_i += p_mask.count_ones() as i64;
        neg_i += n_mask.count_ones() as i64;

        let new_x = x1 ^ x2;
        x[h_off + w] = new_x;
        z[h_off + w] = z1 ^ z2;
        new_x_pop += new_x.count_ones();
    }

    let total_i = (2 * (r[h] as i64) + 2 * (r[i] as i64) + pos_i - neg_i).rem_euclid(4);
    r[h] = if total_i == 2 { 1 } else { 0 };
    new_x_pop
}

/// Multiplies a commuting packed row `(src_x, src_z, src_r)` into an accumulator row `(acc_x, acc_z, acc_r)`.
///
/// @param acc_x Mutable accumulator X words.
/// @param acc_z Mutable accumulator Z words.
/// @param acc_r Mutable accumulator sign bit.
/// @param src_x Source X words.
/// @param src_z Source Z words.
/// @param src_r Source sign bit.
fn rowsum_into_buffer(
    acc_x: &mut [u64],
    acc_z: &mut [u64],
    acc_r: &mut u8,
    src_x: &[u64],
    src_z: &[u64],
    src_r: u8,
) {
    let mut pos_i = 0i64;
    let mut neg_i = 0i64;

    for w in 0..acc_x.len() {
        let x1 = src_x[w];
        let z1 = src_z[w];
        let x2 = acc_x[w];
        let z2 = acc_z[w];

        let p_mask = (x1 & z1 & !x2 & z2) | (x1 & !z1 & x2 & z2) | (!x1 & z1 & x2 & !z2);
        let n_mask = (x1 & z1 & x2 & !z2) | (x1 & !z1 & !x2 & z2) | (!x1 & z1 & x2 & z2);

        pos_i += p_mask.count_ones() as i64;
        neg_i += n_mask.count_ones() as i64;

        acc_x[w] = x1 ^ x2;
        acc_z[w] = z1 ^ z2;
    }

    let total_i = (2 * (*acc_r as i64) + 2 * (src_r as i64) + pos_i - neg_i).rem_euclid(4);
    *acc_r = if total_i == 2 { 1 } else { 0 };
}

/// Swaps two rows `a` and `b` in a packed `(x, z, r)` tableau buffer.
///
/// @param x Packed X bitset buffer.
/// @param z Packed Z bitset buffer.
/// @param r Phase sign buffer.
/// @param stride Number of `u64` words per row.
/// @param a First row index.
/// @param b Second row index.
fn swap_packed_rows(x: &mut [u64], z: &mut [u64], r: &mut [u8], stride: usize, a: usize, b: usize) {
    let a_off = a * stride;
    let b_off = b * stride;
    for w in 0..stride {
        x.swap(a_off + w, b_off + w);
        z.swap(a_off + w, b_off + w);
    }
    r.swap(a, b);
}

/// Escapes special JSON characters in a string literal.
///
/// @param raw Unescaped string slice.
/// @return JSON-safe string.
fn escape_json_string(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for ch in raw.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => {}
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}
